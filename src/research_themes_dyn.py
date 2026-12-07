"""検証：テーマの「入れ替え」と「新しいテーマ」を値動きから見つけられるか（日本株）。

背景：テーマETFの構成銘柄は年1〜2回しか入れ替わらず、市場のテーマの変化より遅れる。
そこで値動き（指数の動きを除いた残りのリターン＝残差）の相関で、次の2つを試す。

V1 テーマの追加・削除の候補：
   各テーマの指数（構成銘柄の残差リターンの平均。構成銘柄自身は除く）と、各銘柄の残差リターンの
   相関（60営業日）を測る。過去60日の相関（A）が、その後60日の相関（B）をどれだけ当てるか。
   - 構成銘柄と構成外の銘柄が相関Aでどれだけ分けられるか（AUC）
   - 構成外で相関Aが高い銘柄は、その後も構成銘柄並みに一緒に動くか（＝追加候補として使えるか）
   - 構成銘柄で相関Aが低い銘柄は、その後も離れたままか（＝削除候補として使えるか）
V2 新しいテーマ（まだ名前のない動き）：
   毎月末、1か月の上げが上位10%・売買代金が増えている（20日÷120日≥1.5）・売買代金1億円以上の銘柄から、
   残差相関が高い同士をつないでかたまり（4銘柄以上）を作る。かたまりは
   - その後も一緒に動くか（次の60日の残差相関）
   - その後の1か月・3か月に市場より上がるか（かたまりに入らなかった同じ条件の銘柄と比べる）
   相関のしきい値 0.4・0.5・0.6 を比べる。2020–26 を中心に、2015–19 も並べる。
テーマの構成銘柄は「今の」ものなので V1 は後知恵を含む（分ける力の目安として読む）。V2 はテーマの表を使わない。
出力：research/themes_dyn_summary.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cloud as RC  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
W = 60


def resid(Rw: np.ndarray, mw: np.ndarray) -> np.ndarray:
    m = mw - mw.mean()
    beta = np.nansum((Rw - np.nanmean(Rw, 0)) * m[:, None], 0) / (m @ m)
    return Rw - beta[None, :] * mw[:, None]


def corr_cols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    Xc = X - np.nanmean(X, 0)
    yc = y - y.mean()
    num = np.nansum(Xc * yc[:, None], 0)
    den = np.sqrt(np.nansum(Xc ** 2, 0) * (yc @ yc))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def auc(score, label):
    s = pd.Series(score).rank().to_numpy()
    p = label.sum()
    n = len(label) - p
    return (s[label].sum() - p * (p + 1) / 2) / (p * n) if p and n else np.nan


def components(adj: np.ndarray) -> list[list[int]]:
    n = len(adj)
    seen, out = np.zeros(n, bool), []
    for i in range(n):
        if seen[i]:
            continue
        st, comp = [i], []
        seen[i] = True
        while st:
            k = st.pop()
            comp.append(k)
            for j in np.where(adj[k] & ~seen)[0]:
                seen[j] = True
                st.append(j)
        out.append(comp)
    return out


def main():
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    tick = [f"{c}.T" for c in uni["code"]]
    prices = RC.dl(tick)
    print("downloaded", len(prices), flush=True)
    s0 = pd.Timestamp("2014-01-01")
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    C = C[C.index >= s0].astype("float64")
    V = pd.DataFrame({t: p["volume"] for t, p in prices.items()}).reindex(C.index).astype("float64")
    del prices
    R = C.pct_change(fill_method=None).clip(-0.5, 0.5)
    TV = C * V
    tv20 = TV.rolling(20, min_periods=15).mean()
    tv120 = TV.rolling(120, min_periods=80).mean()
    liq = tv20 >= 1e8
    mkt = R.where(liq).median(axis=1)
    cols = list(C.columns)
    ci = {c: i for i, c in enumerate(cols)}
    Rv, mv = R.to_numpy(), mkt.to_numpy()
    idx = C.index
    js = json.load(open(os.path.join(ROOT, "data", "themes_jp.json"), encoding="utf-8"))
    themes = {}
    for th in js["themes"]:
        if th.get("kind") != "ETF":
            continue
        mem = [ci[f"{m['code']}.T"] for m in th["members"] if f"{m['code']}.T" in ci]
        if len(mem) >= 8:
            themes[th["name"]] = mem
    print("themes", len(themes), flush=True)
    me = pd.Series(idx, index=idx).groupby(idx.to_period("M")).max()
    L = ["# テーマの入れ替え・新しいテーマを値動きで見つけられるか（自動生成）", "",
         f"日本株 {len(cols)} 銘柄。残差＝日々のリターンから市場（売買代金1億円以上の銘柄の中央値）に連動する分を除いたもの。相関は60営業日。", ""]

    # ───── V1 ─────
    rows = []
    for t in me[(me >= "2015-03-01") & (me <= "2026-08-31")].iloc[::3]:
        p = idx.get_loc(t)
        if p - W < 1 or p + W >= len(idx):
            continue
        A = slice(p - W + 1, p + 1)
        B = slice(p + 1, p + W + 1)
        lq = liq.iloc[p].to_numpy()
        okA = (np.isfinite(Rv[A]).sum(0) >= W * 0.9) & (np.isfinite(Rv[B]).sum(0) >= W * 0.9) & lq
        ra, rb = resid(Rv[A], mv[A]), resid(Rv[B], mv[B])
        for nm, mem in themes.items():
            mem = [k for k in mem if okA[k]]
            if len(mem) < 6:
                continue
            sa, sb = np.nansum(ra[:, mem], 1), np.nansum(rb[:, mem], 1)
            n = len(mem)
            ia, ib = sa / n, sb / n
            ca, cb = corr_cols(ra, ia), corr_cols(rb, ib)
            for k in mem:  # 構成銘柄は自分を除いた指数で
                ca[k] = corr_cols(ra[:, [k]], (sa - np.nan_to_num(ra[:, k])) / (n - 1))[0]
                cb[k] = corr_cols(rb[:, [k]], (sb - np.nan_to_num(rb[:, k])) / (n - 1))[0]
            ms = np.zeros(len(cols), bool)
            ms[mem] = True
            sel = okA & np.isfinite(ca) & np.isfinite(cb)
            for k in np.where(sel)[0]:
                rows.append((t.year, nm, bool(ms[k]), float(ca[k]), float(cb[k])))
        print("V1", t.date(), len(rows), flush=True)
    d = pd.DataFrame(rows, columns=["y", "theme", "mem", "ca", "cb"])
    L += ["## V1 テーマの追加・削除の候補を相関で見つけられるか", ""]
    for nm_, a, z in (("2015–19", 2015, 2020), ("2020–26", 2020, 2027)):
        x = d[(d.y >= a) & (d.y < z)]
        L.append(f"**{nm_}**：組み合わせ {len(x)}、構成銘柄 {int(x.mem.sum())}。相関Aで構成銘柄を分ける力 AUC {auc(x.ca.to_numpy(), x.mem.to_numpy()):.3f}、"
                 f"相関AとBの相関 {x[['ca', 'cb']].corr().iloc[0, 1]:.2f}")
        L.append("")
        L += ["| 相関A（過去60日） | 構成外：数／その後の相関B | 構成銘柄：数／その後の相関B |", "|---|---|---|"]
        for lo, hi in ((-1, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 1.01)):
            o = x[(x.ca >= lo) & (x.ca < hi)]
            a1, a2 = o[~o.mem], o[o.mem]
            L.append(f"| {lo:+.1f}〜{hi:.1f} | {len(a1)}／{a1.cb.mean():.2f} | {len(a2)}／{a2.cb.mean():.2f} |")
        L.append("")
    open(os.path.join(OUT, "themes_dyn_summary.md"), "w").write("\n".join(L))

    # ───── V2 ─────
    r21 = C / C.shift(21) - 1
    f21 = C.shift(-21) / C - 1
    f63 = C.shift(-63) / C - 1
    flow = tv20 / tv120
    res = {th: [] for th in (0.4, 0.5, 0.6)}
    tmem = set(k for m in themes.values() for k in m)
    for t in me[(me >= "2015-01-01") & (me <= "2026-08-31")]:
        p = idx.get_loc(t)
        if p - W < 1:
            continue
        lq = liq.iloc[p]
        rk = r21.iloc[p].where(lq).rank(pct=True)
        S = np.where(((rk >= 0.9) & (flow.iloc[p] >= 1.5) & lq).to_numpy())[0]
        if len(S) < 8:
            continue
        A = slice(p - W + 1, p + 1)
        ra = resid(Rv[A][:, S], mv[A])
        good = np.isfinite(ra).sum(0) >= W * 0.8
        S, ra = S[good], ra[:, good]
        if len(S) < 8:
            continue
        cm = pd.DataFrame(ra).corr(min_periods=int(W * 0.8)).to_numpy()
        mk21 = np.nanmedian(f21.iloc[p].where(lq))
        mk63 = np.nanmedian(f63.iloc[p].where(lq))
        g21, g63 = f21.iloc[p].to_numpy(), f63.iloc[p].to_numpy()
        fut = None
        if p + W < len(idx):
            rb = resid(Rv[p + 1:p + W + 1][:, S], mv[p + 1:p + W + 1])
            fut = pd.DataFrame(rb).corr(min_periods=int(W * 0.8)).to_numpy()
        for th in res:
            adj = np.nan_to_num(cm) >= th
            np.fill_diagonal(adj, False)
            comps = [c for c in components(adj) if len(c) >= 4]
            inc = set(k for c in comps for k in c)
            out = [k for k in range(len(S)) if k not in inc]
            for c in comps:
                ks = S[c]
                fi = np.nanmean(fut[np.ix_(c, c)][~np.eye(len(c), dtype=bool)]) if fut is not None else np.nan
                fo = np.nanmean(fut[np.ix_(out, out)][~np.eye(len(out), dtype=bool)]) if fut is not None and len(out) > 2 else np.nan
                res[th].append({"y": t.year, "n": len(c), "x21": np.nanmedian(g21[ks]) - mk21, "x63": np.nanmedian(g63[ks]) - mk63,
                                "o21": np.nanmedian(g21[S[out]]) - mk21 if out else np.nan,
                                "o63": np.nanmedian(g63[S[out]]) - mk63 if out else np.nan,
                                "fin": fi, "fout": fo, "inth": np.mean([k in tmem for k in ks]),
                                "names": ",".join(cols[k].replace(".T", "") for k in ks[:8]), "t": str(t.date())})
        print("V2", t.date(), {k: len(v) for k, v in res.items()}, flush=True)
    L += ["## V2 新しいテーマ（まだ名前のない動き）を値動きで見つけられるか", "",
          "かたまり＝1か月の上げ上位10%・売買代金増（20日÷120日≥1.5）・1億円以上の銘柄のうち、残差相関がしきい値以上の同士をつないだ4銘柄以上のまとまり。"
          "超過＝その後の騰落率の中央値 − 市場（1億円以上の銘柄の中央値）。比較＝同じ条件でかたまりに入らなかった銘柄。", "",
          "| しきい値 | 期間 | かたまりの数 | 平均銘柄数 | 1か月超過（かたまり／比較） | 3か月超過（かたまり／比較） | 3か月超過がプラスの割合 | 次の60日の相関（かたまり内／比較） | 今のテーマETFに入っている割合 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for th, v in res.items():
        x = pd.DataFrame(v)
        if x.empty:
            continue
        for nm_, a, z in (("2015–19", 2015, 2020), ("2020–26", 2020, 2027)):
            o = x[(x.y >= a) & (x.y < z)]
            if o.empty:
                continue
            L.append(f"| {th} | {nm_} | {len(o)} | {o.n.mean():.1f} | {o.x21.mean() * 100:+.1f}%／{o.o21.mean() * 100:+.1f}% | "
                     f"{o.x63.mean() * 100:+.1f}%／{o.o63.mean() * 100:+.1f}% | {(o.x63 > 0).mean() * 100:.0f}% | "
                     f"{o.fin.mean():.2f}／{o.fout.mean():.2f} | {o.inth.mean() * 100:.0f}% |")
    L += ["", "### しきい値0.5で見つかったかたまり（2025年以降、新しい順に30）", "", "| 月末 | 銘柄数 | 3か月超過 | 銘柄（最大8） |", "|---|---|---|---|"]
    x = pd.DataFrame(res[0.5])
    if not x.empty:
        for _, r in x[x.t >= "2025-01-01"].sort_values("t", ascending=False).head(30).iterrows():
            L.append(f"| {r.t} | {r.n} | {r.x63 * 100:+.1f}% | {r.names} |")
    open(os.path.join(OUT, "themes_dyn_summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
