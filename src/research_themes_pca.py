"""検証：テーマの「追加候補」「連動弱」を出すとき、市場全体の動き以外の共通の動き（主成分）も除くべきか（日本株）。

きっかけ：v72 の本番（2026-12-07）で、市場の動き（中央値）だけを除いた残差の相関で追加候補を出すと、
フジミインコーポレーテッドなど同じ銘柄が「半導体・電力設備・防衛・金属・クリーンテック」の候補に並び、
国策テーマでは薬品・建設など30銘柄以上が「連動弱」になった。グロース株とディフェンシブ株が逆に動く
大きな共通の動きが残差に残っているためと考えられる。

比べる除き方：
  m  … 市場（売買代金1億円以上の銘柄の中央値）だけ（v72 の本番）
  k1, k3, k5, k8 … 売買代金1億円以上の銘柄の60日のリターンから主成分を k 個とり、その動きを全部の銘柄から除く
測るもの（四半期末ごと、過去60日＝A・その後60日＝B）：
  - 構成銘柄と構成外を相関Aで分ける力（AUC）
  - 追加候補（構成外で相関A≥しきい値の上位5）：その後の相関B、構成銘柄の相関Bの中央値を超えた割合、
    1つの銘柄が同じ日にいくつのテーマの候補になったか（重複。多いほど「テーマに関係ない共通の動き」を拾っている）
  - 連動弱（構成銘柄で相関A<しきい値）：構成銘柄のうち何%に付くか、付いた銘柄・付かない銘柄のその後の相関B
2015–19 と 2020–26 を分けて出す。構成銘柄は今のものなので後知恵を含む。
出力：research/themes_pca_summary.md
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
KS = ["m", 1, 3]


def resid_m(Rw, mw):
    m = mw - mw.mean()
    beta = np.nansum((Rw - np.nanmean(Rw, 0)) * m[:, None], 0) / (m @ m)
    return Rw - beta[None, :] * mw[:, None]


def resid_pca(Rw, liqcols, k):
    X = np.nan_to_num(Rw - np.nanmean(Rw, 0))
    L = X[:, liqcols]
    sd = L.std(0)
    sd[sd == 0] = 1
    U, S, _ = np.linalg.svd(L / sd, full_matrices=False)
    F = U[:, :k]
    return X - F @ (F.T @ X)


def corr_cols(X, y):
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


def theme_corr(r, mem):
    s = np.nansum(r[:, mem], 1)
    n = len(mem)
    c = corr_cols(r, s / n)
    for k in mem:
        c[k] = corr_cols(r[:, [k]], (s - np.nan_to_num(r[:, k])) / (n - 1))[0]
    return c


def main():
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    nm = dict(zip(uni["code"] + ".T", uni["name"] if "name" in uni else uni["code"]))
    tick = [f"{c}.T" for c in uni["code"]]
    prices = RC.dl(tick)
    print("downloaded", len(prices), flush=True)
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    C = C[C.index >= "2014-01-01"].astype("float64")
    V = pd.DataFrame({t: p["volume"] for t, p in prices.items()}).reindex(C.index).astype("float64")
    del prices
    R = C.pct_change(fill_method=None).clip(-0.5, 0.5)
    tv20 = (C * V).rolling(20, min_periods=15).mean()
    liq = tv20 >= 1e8
    mkt = R.where(liq).median(axis=1).to_numpy()
    cols = list(C.columns)
    ci = {c: i for i, c in enumerate(cols)}
    Rv = R.to_numpy()
    idx = C.index
    js = json.load(open(os.path.join(ROOT, "data", "themes_jp.json"), encoding="utf-8"))
    themes = {}
    for th in js["themes"]:
        mem = [ci[f"{m['code']}.T"] for m in th["members"] if f"{m['code']}.T" in ci]
        if len(mem) >= 5:
            themes[th["name"]] = mem
    print("themes", len(themes), flush=True)
    me = pd.Series(idx, index=idx).groupby(idx.to_period("M")).max()

    def res_of(sl, okcols, lqcols, k):
        Rw = Rv[sl][:, okcols]
        if k == "m":
            return resid_m(np.nan_to_num(Rw), mkt[sl])
        lpos = np.where(np.isin(okcols, lqcols))[0]
        return resid_pca(Rw, lpos, k)

    rows, cands, weaks = [], [], []
    for t in me[(me >= "2015-03-01") & (me <= "2026-08-31")].iloc[::3]:
        p = idx.get_loc(t)
        if p - W < 1 or p + W >= len(idx):
            continue
        A, B = slice(p - W + 1, p + 1), slice(p + 1, p + W + 1)
        lq = liq.iloc[p].to_numpy()
        ok = np.where((np.isfinite(Rv[A]).sum(0) >= W * 0.9) & (np.isfinite(Rv[B]).sum(0) >= W * 0.9) & lq)[0]
        pos = {g: i for i, g in enumerate(ok)}
        for k in KS:
            ra, rb = res_of(A, ok, ok, k), res_of(B, ok, ok, k)
            dup, best, cur05 = {}, {}, []
            for nm_, mem0 in themes.items():
                mem = [pos[g] for g in mem0 if g in pos]
                if len(mem) < 5:
                    continue
                ca, cb = theme_corr(ra, mem), theme_corr(rb, mem)
                ms = np.zeros(len(ok), bool)
                ms[mem] = True
                fin = np.isfinite(ca) & np.isfinite(cb)
                rows.append((t.year, k, auc(ca[fin], ms[fin])))
                mmed = np.nanmedian(cb[mem])
                for thr in (0.3, 0.4, 0.5):
                    o = np.where(~ms & fin & (ca >= thr))[0]
                    o = o[np.argsort(-ca[o])][:5]
                    for j in o:
                        cands.append((t.year, k, thr, nm_, j, float(cb[j]), float(cb[j] >= mmed)))
                        if thr == 0.5:
                            cur05.append((nm_, j, float(cb[j]), float(cb[j] >= mmed)))
                            dup[j] = dup.get(j, 0) + 1
                            if ca[j] > best.get(j, (-9, ""))[0]:
                                best[j] = (float(ca[j]), nm_)
                for wt in (0.0, 0.1):
                    for j in mem:
                        if np.isfinite(ca[j]) and np.isfinite(cb[j]):
                            weaks.append((t.year, k, wt, bool(ca[j] < wt), float(cb[j])))
            for j, n in dup.items():
                cands.append((t.year, k, "dup", "", j, float(n), np.nan))
            # いちばん相関が高いテーマだけに候補を出した場合（1銘柄＝1テーマ）
            for th_, j, cbv, hit in cur05:
                if best[j][1] == th_:
                    cands.append((t.year, k, "best", th_, j, cbv, hit))
        print("t", t.date(), len(rows), flush=True)

    d = pd.DataFrame(rows, columns=["y", "k", "auc"])
    c = pd.DataFrame(cands, columns=["y", "k", "thr", "th", "j", "cb", "hit"])
    w = pd.DataFrame(weaks, columns=["y", "k", "wt", "flag", "cb"])
    per = (("2015–19", 2015, 2020), ("2020–26", 2020, 2027))
    L = ["# テーマの追加候補・連動弱：市場だけ除くか、共通の動き（主成分）も除くか（自動生成）", "",
         "m＝市場（中央値）だけ除く（v72の本番）。k＝売買代金1億円以上の銘柄の60日リターンの主成分をk個除く。四半期末ごと、相関は60営業日。", ""]
    L += ["## 構成銘柄を見分ける力（AUC、テーマごとの平均）", "", "| 除き方 | " + " | ".join(x[0] for x in per) + " |", "|---|---|---|"]
    for k in KS:
        L.append(f"| {k} | " + " | ".join(f"{d[(d.k == k) & (d.y >= a) & (d.y < z)].auc.mean():.3f}" for _, a, z in per) + " |")
    L += ["", "## 追加候補（構成外で相関A≥しきい値、テーマごとに上位5）", "",
          "相関B＝その後60日の相関。当たり＝相関Bが構成銘柄の中央値以上。重複＝しきい値0.5の候補1銘柄が同じ日にいくつのテーマの候補になったか（平均）。", "",
          "| 除き方 | しきい値 | 期間 | 候補の数 | その後の相関B | 当たり | 重複 |", "|---|---|---|---|---|---|---|"]
    for k in KS:
        for thr in (0.3, 0.4, 0.5):
            for pn, a, z in per:
                o = c[(c.k == k) & (c.thr == thr) & (c.y >= a) & (c.y < z)]
                dd = c[(c.k == k) & (c.thr == "dup") & (c.y >= a) & (c.y < z)]
                L.append(f"| {k} | {thr} | {pn} | {len(o)} | {o.cb.mean():.2f} | {o.hit.mean() * 100:.0f}% | "
                         f"{dd.cb.mean() if thr == 0.5 and len(dd) else float('nan'):.2f} |")
    L += ["", "## 連動弱（構成銘柄で相関A<しきい値）", "", "| 除き方 | しきい値 | 期間 | 付いた割合 | 付いた銘柄のその後の相関B | 付かない銘柄のその後の相関B |",
          "|---|---|---|---|---|---|"]
    L += ["", "## 追加候補を「いちばん相関が高いテーマ」だけに出した場合（しきい値0.5、1銘柄＝1テーマ）", "",
          "| 除き方 | 期間 | 候補の数 | その後の相関B | 当たり |", "|---|---|---|---|---|"]
    for k in KS:
        for pn, a, z in per:
            o = c[(c.k == k) & (c.thr == "best") & (c.y >= a) & (c.y < z)]
            L.append(f"| {k} | {pn} | {len(o)} | {o.cb.mean():.2f} | {o.hit.mean() * 100:.0f}% |")
    for k in KS:
        for wt in (0.0, 0.1):
            for pn, a, z in per:
                o = w[(w.k == k) & (w.wt == wt) & (w.y >= a) & (w.y < z)]
                L.append(f"| {k} | {wt} | {pn} | {o.flag.mean() * 100:.0f}% | {o[o.flag].cb.mean():.2f} | {o[~o.flag].cb.mean():.2f} |")

    # 直近（2026年の最新日）の候補を名前で見る（目で確かめる用）
    p = len(idx) - 1
    A = slice(p - W + 1, p + 1)
    ok = np.where((np.isfinite(Rv[A]).sum(0) >= W * 0.9) & liq.iloc[p].to_numpy())[0]
    pos = {g: i for i, g in enumerate(ok)}
    L += ["", f"## 直近（{idx[p].date()}）の追加候補と連動弱（目で確かめる用）", ""]
    for k in KS:
        ra = res_of(A, ok, ok, k)
        allc = {}
        for nm_, mem0 in themes.items():
            mem = [pos[g] for g in mem0 if g in pos]
            if len(mem) >= 5:
                allc[nm_] = theme_corr(ra, mem)
        bestth = {}
        for nm_, ca in allc.items():
            ms = np.zeros(len(ok), bool)
            ms[[pos[g] for g in themes[nm_] if g in pos]] = True
            for j in np.where(~ms & np.isfinite(ca) & (ca >= 0.5))[0]:
                if ca[j] > bestth.get(j, (-9, ""))[0]:
                    bestth[j] = (ca[j], nm_)
        L += [f"### 除き方 {k}（1銘柄＝1テーマにした候補）", "", "| テーマ | 候補 |", "|---|---|"]
        for nm_ in allc:
            js_ = sorted([j for j, v in bestth.items() if v[1] == nm_], key=lambda j: -bestth[j][0])[:5]
            L.append(f"| {nm_} | " + "、".join(f"{nm.get(cols[ok[j]], cols[ok[j]])}({bestth[j][0]:.2f})" for j in js_) + " |")
        L.append("")
        L += [f"### 除き方 {k}", "", "| テーマ | 追加候補（相関≥0.5、上位5） | 連動弱（相関<0.0）の数／構成 |", "|---|---|---|"]
        for nm_, mem0 in themes.items():
            mem = [pos[g] for g in mem0 if g in pos]
            if len(mem) < 5:
                continue
            ca = theme_corr(ra, mem)
            ms = np.zeros(len(ok), bool)
            ms[mem] = True
            o = np.where(~ms & np.isfinite(ca) & (ca >= 0.5))[0]
            o = o[np.argsort(-ca[o])][:5]
            nw = f"{int(np.sum(ca[mem] < 0.0))}（<0.1は{int(np.sum(ca[mem] < 0.1))}）"
            L.append(f"| {nm_} | " + "、".join(f"{nm.get(cols[ok[j]], cols[ok[j]])}({ca[j]:.2f})" for j in o) + f" | {nw}／{len(mem)} |")
        L.append("")
    open(os.path.join(OUT, "themes_pca_summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
