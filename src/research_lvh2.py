"""大量保有報告書（EDINET）が、A1 の合図と、ふだんの買いの成績を上げるかの検証。

データは 2021-12-17 から（EDINET が出しているのは直近5年分だけで、それより前は無い）。
アクティビスト＝保有目的に「重要提案行為」を行う（行うことがある）と書いた報告書。「行う予定はない」だけのものは除く。
  名前の一覧は使わない（今の知識で作ると、当時は分からなかったことが混ざる）。「名前も」の行だけ、参考に前の決め方を並べる
使う報告書：合図の日までに出たもの（提出は17:15まで。買うのは翌日の寄り）
主な仮説（検証の前に決めた。日数はどれも60営業日以内）
  A アクティビストの新規・買い増し＝良い　B アクティビストの減少＝悪い　C だれかの新規・買い増し＝良い　D だれかの減少＝悪い　E アクティビストが今5%以上持っている＝良い
参考：A の20日・120日、A で「名前も」、A かつ B でない
採用の基準（A1 の合図）：全期間で |差÷標準誤差|≥2.5、2022・2023–24・2025–26 の向きが全部同じ、
  いまサイトに出しているサインを同時に入れても |上乗せ÷標準誤差|≥2、合図の1%以上に当てはまる
ふだんの買い：売買代金1億円以上の全銘柄。同じ月に、直前60日の騰落（5区分）・ふだんの値動き（3区分）・売買代金（3区分）が同じで、印の無い銘柄との差
注意：約5年だけ。買収・MBO で上場廃止になった銘柄は株価が取れず入っていない（アクティビストの良い結果を小さく見せる向き）。割安さはそろえていない
出力：research/lvh2_eval.md
"""
from __future__ import annotations

import json
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_lvh as L1  # noqa: E402
import research_signs as SG  # noqa: E402
import research_volume as RV  # noqa: E402

ROOT, OUT = SG.ROOT, SG.OUT
PER = [("2022", 2022, 2023), ("2023–24", 2023, 2025), ("2025–26", 2025, 2027), ("全期間", 2022, 2027)]
NEG = re.compile(r"重要提案行為等?[^。]{0,60}?(予定(は|も)?(ない|無い|ありません|なく|ございません|しておりません)|予定しておりません|行わない|目的とするものではありません|行っておらず)")


def activist(v):
    p = re.sub(r"\s", "", unicodedata.normalize("NFKC", str(v.get("purpose") or "")))
    return "重要提案" in p and not NEG.search(p)


def flags(idx, cols):
    """日×銘柄の「直近 n 営業日に報告があったか」。報告の日が休みなら次の営業日に入れる"""
    D = [v for v in json.load(open(os.path.join(ROOT, "data", "lvh_jp.json"), encoding="utf-8"))["docs"].values() if v.get("t") == "350" and "r" in v]
    ci = {c: i for i, c in enumerate(cols)}
    Z = lambda: np.zeros((len(idx), len(cols)), bool)  # noqa: E731
    ev = {k: Z() for k in ("aup", "adn", "up", "dn", "nup")}
    hold = {}
    n = dict.fromkeys(ev, 0)
    for v in sorted(D, key=lambda v: v["d"]):
        j = ci.get(f"{v['c']}.T")
        p = idx.searchsorted(pd.Timestamp(v["d"]))
        if j is None or p >= len(idx):
            continue
        r, q = float(v["r"] or 0), float(v.get("p") or 0)
        k = "up" if r > q else "dn" if r < q else None
        a = activist(v)
        hold.setdefault((j, v.get("fe") or v["f"]), []).append((p, a and r >= 5))
        if not k:
            continue
        for key, ok in ((k, True), ("a" + k, a), ("nup", k == "up" and (a or L1.is_act(v)))):
            if ok:
                ev[key][p, j] = True
                n[key] += 1
    now = np.zeros((len(idx), len(cols)), "int16")
    for (j, _), xs in hold.items():
        for i, (p, on) in enumerate(xs):
            e = xs[i + 1][0] if i + 1 < len(xs) else len(idx)
            if on:
                now[p:e, j] += 1
    rec = lambda m, k: pd.DataFrame(m.astype("int8")).rolling(k, min_periods=1).sum().to_numpy() >= 1  # noqa: E731
    F = {"A アクティビストの新規・買い増し（60日）": rec(ev["aup"], 60), "B アクティビストの減少（60日）": rec(ev["adn"], 60), "C だれかの新規・買い増し（60日）": rec(ev["up"], 60),
         "D だれかの減少（60日）": rec(ev["dn"], 60), "E アクティビストが今5%以上": now >= 1}
    F |= {"参考：A 20日": rec(ev["aup"], 20), "参考：A 120日": rec(ev["aup"], 120), "参考：A 名前も（60日）": rec(ev["nup"], 60),
          "参考：A かつ B でない": F["A アクティビストの新規・買い増し（60日）"] & ~F["B アクティビストの減少（60日）"], "参考：C アクティビスト以外": F["C だれかの新規・買い増し（60日）"] & ~F["A アクティビストの新規・買い増し（60日）"]}
    return F, ev, n


def verdict(per, al, adj=None, need=2.5):
    if not al or not al[1] or not all(per):
        return "回数が足りない"
    if abs(al[0]) < need * al[1]:
        return "はっきりしない"
    if len({np.sign(p[0]) for p in per} | {np.sign(al[0])}) > 1:
        return "期間で向きが変わる"
    if adj is not None and (not adj or np.sign(adj["m"]) != np.sign(al[0]) or abs(adj["m"]) < 2 * adj["se"]):
        return "ほかのサインと重なる"
    return "**" + ("良い" if al[0] > 0 else "悪い") + "**"


def a1(F, C, df):
    idx = C.index
    pos = idx.searchsorted(pd.to_datetime(df["date"]), side="right") - 1
    ci = {c: i for i, c in enumerate(C.columns)}
    j = np.array([ci.get(t, -1) for t in df["tic"]])
    ma = {n: C.rolling(n, min_periods=int(n * .75)).mean().to_numpy() for n in (25, 50, 200)}
    c, hi = C.to_numpy(), C.rolling(252, min_periods=120).max().to_numpy()
    g = j >= 0
    at = lambda M: np.where(g, M[np.maximum(pos, 0), np.maximum(j, 0)], np.nan)  # noqa: E731
    cl, m25, m50, m200 = at(c), at(ma[25]), at(ma[50]), at(ma[200])
    df["d25"], df["r20"], df["h52"] = (cl / m25 - 1) * 100, (cl / np.where(g, c[np.maximum(pos - 20, 0), np.maximum(j, 0)], np.nan) - 1) * 100, cl / at(hi)
    df["tmpl"], df["u200"] = ((cl > m50) & (m50 > m200)).astype(float), (cl > m200).astype(float)
    df["att"] = np.nan
    ok = pd.Series(g & np.isfinite(cl), index=df.index) & df["yd"].notna()
    y, yr, mon = df["yd"].astype(float) * 100, df["date"].str[:4].astype(int), df["mon"]
    use = [q["k"] for q in json.load(open(os.path.join(ROOT, "docs", "data", "sign_rules.json")))["rules"] if q["sign"] and q["k"] != "attf"]
    fn = {k: f for k, _, _, f in SG.CANDS}
    base = pd.DataFrame({k: fn[k](df).fillna(False).astype(int) for k in use})
    ret = df["ret"] * 100
    L = [f"## A1 の合図（日本株、{df.loc[ok, 'date'].min()}〜{df.loc[ok, 'date'].max()}、{int(ok.sum()):,}回）", "",
         "差＝同じ月の合図の平均との差の「あり − なし」（%、決済までの1回の損益、±標準誤差、カッコは回数）", "",
         "| 印 | 割合 | " + " | ".join(p[0] for p in PER) + " | 今のサインを差し引いた上乗せ | 勝率 あり／なし | 平均 あり／なし | 判定 |", "|---|---|" + "---|" * (len(PER) + 4)]
    for k, M in F.items():
        m = pd.Series(np.where(g, M[np.maximum(pos, 0), np.maximum(j, 0)], False), index=df.index).astype(bool)
        cs = [SG.cdiff(y[s], m[s], mon) for s in (ok & (yr >= a) & (yr < z) for _, a, z in PER)]
        X = base[ok].copy()
        X.insert(0, "x", m[ok].astype(int))
        ad = SG.adj_effect(y[ok], X, "x", mon[ok])
        t = [None if not c else (c["m"], c["se"]) for c in cs]
        s1, s0 = ret[ok & m], ret[ok & ~m]
        L.append(f"| {k} | {m[ok].mean() * 100:.1f}% | " + " | ".join(SG.fmt(c) for c in cs) + f" | {SG.fmt(ad)} | {(s1 > 0).mean() * 100:.1f}%／{(s0 > 0).mean() * 100:.1f}% | {s1.mean():+.2f}%／{s0.mean():+.2f}% | {verdict(t[:-1], t[-1], ad)} |")
    return L + ["", "差し引いたサイン：" + "、".join(use), ""]


def panel(F, C, O, V):
    P = C.shift(1)
    tv = (C * V).rolling(20, min_periods=14).mean()
    sd = (C / P - 1).rolling(60, min_periods=40).std()
    r60 = C / C.shift(60) - 1
    yr = C.index.year.to_numpy()
    ok = np.array((tv >= 1e8) & sd.notna() & r60.notna() & V.notna() & (yr >= 2022)[:, None])
    q = lambda x, n: np.minimum((x.where(ok).rank(axis=1, pct=True) * n).fillna(0).to_numpy(), n - .001).astype("int64")[ok]  # noqa: E731
    mon = (yr - 2022) * 12 + C.index.month.to_numpy() - 1
    di, _ = np.nonzero(ok)
    cell = ((mon[di] * 5 + q(r60, 5)) * 3 + q(sd, 3)) * 3 + q(tv, 3)
    nc, yy, mm = int(cell.max()) + 1, yr[di], mon[di]
    ent, L = O.shift(-1).where(lambda x: x > 0), []
    for h in (20, 60, 120):
        f = ((C.shift(-h) / ent - 1).clip(-.9, 3) * 100).to_numpy("float64")[ok]
        v = np.isfinite(f)
        nd = np.maximum(np.bincount(di[v], minlength=len(C)), 1)
        dm = lambda u: np.where(v, u - (np.bincount(di[v], weights=u[v], minlength=len(C)) / nd)[di], 0)  # noqa: E731
        y, w = dm(f), dm((f > 0) * 100.0)
        N = np.bincount(cell[v], minlength=nc)
        L += [f"### {h}営業日後", "", "| 印 | 割合 | " + " | ".join(p[0] for p in PER) + " | 勝率の差 全期間 | 全銘柄との差 全期間 | 判定 |", "|---|---|" + "---|" * (len(PER) + 3)]
        for k, M in F.items():
            s = M[ok] & v
            ns = N - np.bincount(cell[s], minlength=nc)
            g = s & (ns[cell] >= 5)
            ex = lambda u: u - ((np.bincount(cell[v], weights=u[v], minlength=nc) - np.bincount(cell[s], weights=u[s], minlength=nc)) / np.maximum(ns, 1))[cell]  # noqa: E731
            d, e = ex(y), ex(w)
            b = [RV.stat(d[g & (yy >= a) & (yy < z)], mm[g & (yy >= a) & (yy < z)]) for _, a, z in PER]
            L.append(f"| {k} | {s.sum() / v.sum() * 100:.1f}% | " + " | ".join(RV.fm(x) for x in b) + f" | {RV.fm(RV.stat(e[g], mm[g]))} | {RV.fm(RV.stat(y[s], mm[s]))} | {verdict(b[:-1], b[-1], need=3)} |")
        L.append("")
    return L


def main():
    import research_rank2 as R2
    from research_margin4 import dl_all
    df = R2.RK.prep(json.load(open(os.path.join(OUT, "rank_trades.json")))["jp"])
    df = df[df["date"] >= "2022-01-01"].reset_index(drop=True)
    u = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    C, O, _, _, V = RV.frames(dl_all(sorted({f"{c}.T" for c in u["code"].dropna()} | set(df["tic"]))))
    keep = C.index >= "2020-06-01"
    C, O, V = C[keep].astype("float64"), O[keep].astype("float64"), V[keep].astype("float64")
    F, _, n = flags(C.index, list(C.columns))
    L = ["# 大量保有報告書は A1 の成績を上げるか（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), "",
         f"使った報告：アクティビストの新規・買い増し {n['aup']:,}件、減少 {n['adn']:,}件／全体の新規・買い増し {n['up']:,}件、減少 {n['dn']:,}件", ""]
    L += a1(F, C, df) + ["## ふだんの買い（翌日の寄りで買う。似た銘柄との差、％±標準誤差）", ""] + panel(F, C, O, V)
    open(os.path.join(OUT, "lvh2_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
