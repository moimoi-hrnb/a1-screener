"""v154 検証：業種マップ（横＝強さ、縦＝資金の向き）の4象限に意味があるか。

横：業種の3か月の騰落率（中央値）の、業種どうしの順位 0〜100（サイトの業種の強さと同じ）
縦の候補（どれも市場全体との差なので、全体の売買代金が細る時期でも 0 が真ん中になる）：
  share ＝業種の売買代金の市場シェアの変化（20日平均のシェア ÷ 120日平均のシェア − 1、％）
  net   ＝20日間の（上げた銘柄・日の売買代金 − 下げた銘柄・日の売買代金）÷ 合計、の市場との差（ポイント）
  turn  ＝強さの順位の変化（1か月の順位 − 3か月の順位、ポイント）
確かめ方：
  (1) 業種そのもの：毎週、翌日から20日・60日の業種の騰落率（中央値）− 全業種の平均。t は週を1点、重なりを Newey-West で補正
  (2) A1 の合図：同じ月の合図の平均との差（％）の、その象限 − それ以外。標準誤差は同じ月をひとかたまり
期間：2008–14／2015–19／2020–22／2023–26 と全期間
注意：今の上場銘柄が中心（上場廃止の一部は入っていない）。米国は今のグループの構成銘柄。
出力：research/map_summary.md、research/map_proto.json（試作の図に使う直近13週の位置）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_rank2 as R2  # noqa: E402
from research_margin4 import dl_all, nw_t  # noqa: E402
from research_signs import cdiff  # noqa: E402

ROOT, OUT = R2.ROOT, R2.OUT
PERS = [("2008–14", 2008, 2015), ("2015–19", 2015, 2020), ("2020–22", 2020, 2023), ("2023–26", 2023, 2027), ("全期間", 2008, 2027)]
QN = {"SI": "強い・流入", "WI": "弱い・流入", "SO": "強い・流出", "WO": "弱い・流出"}
YN = {"share": "売買代金シェアの変化", "net": "上げ下げの売買代金の差", "turn": "順位の変化"}


def frames(prices, start):
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    C = C[C.index >= start].astype("float32")
    n = C.notna().sum(axis=1)
    while len(C) > 30 and n.iloc[-1] < 0.7 * n.iloc[-21:-1].median():   # 取り込み途中の最終日（株価がほとんど空）は使わない
        C, n = C.iloc[:-1], n.iloc[:-1]
    V = pd.DataFrame({t: p["volume"] for t, p in prices.items()}).reindex(C.index).astype("float32")
    return C, C * V


def axes(C, TV, groups):
    """groups＝{名前: [列]} → 日×グループの表（強さ・3つの縦・騰落）"""
    r1d = (C / C.shift(1) - 1).clip(-0.5, 0.5)
    r21, r63 = C / C.shift(21) - 1, C / C.shift(63) - 1
    f20, f60 = C.shift(-21) / C.shift(-1) - 1, C.shift(-61) / C.shift(-1) - 1
    sg = np.sign(r1d) * TV

    def ag(X, how):
        d = {}
        for k, cs in groups.items():
            x = X[cs]
            ok = x.notna().sum(axis=1) >= min(5, max(3, len(cs) // 2))
            d[k] = (x.median(axis=1) if how == "med" else x.sum(axis=1)).where(ok)
        return pd.DataFrame(d)
    m21, m63, tv, net = ag(r21, "med"), ag(r63, "med"), ag(TV, "sum"), ag(sg, "sum")
    mt, mn = TV.sum(axis=1), sg.sum(axis=1)

    def roll(x, n):
        return x.rolling(n, min_periods=int(n * 0.7)).sum()
    k1, k3 = m21.rank(axis=1, pct=True), m63.rank(axis=1, pct=True)
    share = (roll(tv, 20).div(roll(mt, 20), axis=0) / roll(tv, 120).div(roll(mt, 120), axis=0) - 1) * 100
    nt = (roll(net, 20) / roll(tv, 20)).sub(roll(mn, 20) / roll(mt, 20), axis=0) * 100
    return {"rs": k3 * 100, "share": share, "net": nt, "turn": (k1 - k3) * 100, "r3": m63 * 100,
            "tv": roll(tv, 20) / 20, "f20": ag(f20.clip(-0.9, 3), "med"), "f60": ag(f60.clip(-0.9, 3), "med")}


def quad(rs, y):
    q = pd.DataFrame("", index=rs.index, columns=rs.columns)
    ok = rs.notna() & y.notna()
    q = q.mask(ok & (rs > 50) & (y > 0), "SI").mask(ok & (rs <= 50) & (y > 0), "WI")
    return q.mask(ok & (rs > 50) & (y <= 0), "SO").mask(ok & (rs <= 50) & (y <= 0), "WO")


def sector_test(A, title):
    L = [f"### {title}：業種そのもののその後（全業種の平均との差、％）", ""]
    wk = A["rs"].index[::5]
    wk = wk[wk >= "2008-01-01"]
    for h, lag in (("f20", 4), ("f60", 12)):
        F = A[h].loc[wk]
        F = F.sub(F.mean(axis=1), axis=0) * 100
        L += [f"**{h[1:]}日後**", "", "| 縦の作り方 | 象限 | " + " | ".join(p[0] for p in PERS) + " |", "|---|---|" + "---|" * len(PERS)]
        for y in YN:
            Q = quad(A["rs"].loc[wk], A[y].loc[wk])
            for q in QN:
                s = F.where(Q == q).mean(axis=1)
                cells = []
                for _, a, z in PERS:
                    v = s[(s.index.year >= a) & (s.index.year < z)].dropna()
                    cells.append("—" if len(v) < 25 else f"{v.mean():+.2f}（t{nw_t(v.to_numpy(), lag):+.1f}）")
                L.append(f"| {YN[y]} | {QN[q]} | " + " | ".join(cells) + " |")
        L.append("")
    return L


def signal_test(A, df, sec):
    L = ["### 日本株：A1 の合図の成績（その象限の合図 − それ以外、％±標準誤差（回数））", "",
         "| 縦の作り方 | 象限 | " + " | ".join(p[0] for p in PERS) + " |", "|---|---|" + "---|" * len(PERS)]
    idx = A["rs"].index
    pos = idx.searchsorted(pd.to_datetime(df["date"]), side="right") - 1
    g = [sec.get(t, "") for t in df["tic"]]
    y, yr = df["yd"].astype(float) * 100, df["date"].str[:4].astype(int)
    for k in YN:
        Q = quad(A["rs"], A[k])
        ci = {c: i for i, c in enumerate(Q.columns)}
        M = Q.to_numpy()
        q = np.array([M[p, ci[s]] if p >= 0 and s in ci else "" for p, s in zip(pos, g)])
        for n in QN:
            cells = []
            for _, a, z in PERS:
                sub = ((yr >= a) & (yr < z)).to_numpy() & (q != "")
                r = cdiff(y[sub], pd.Series(q[sub] == n, index=y[sub].index), df["mon"])
                cells.append("—" if r is None else f"{r['m']:+.1f}±{r['se']:.1f}（{r['n']}）")
            L.append(f"| {YN[k]} | {QN[n]} | " + " | ".join(cells) + " |")
        for nm, u, v in (("強い業種の中：流入 − 流出", "SI", "SO"), ("弱い業種の中：流入 − 流出", "WI", "WO")):
            cells = []
            for _, a, z in PERS:
                sub = ((yr >= a) & (yr < z)).to_numpy() & np.isin(q, [u, v])
                r = cdiff(y[sub], pd.Series(q[sub] == u, index=y[sub].index), df["mon"])
                cells.append("—" if r is None else f"{r['m']:+.1f}±{r['se']:.1f}（{r['n']}）")
            L.append(f"| {YN[k]} | {nm} | " + " | ".join(cells) + " |")
    return L + [""]


def stock_test(C, TV, df):
    """銘柄の地図の案：横＝その銘柄の売買代金の増え方（市場との差）、縦＝20日の上げ。A1 の合図を4つに分ける（線は 0% と +10%、検証の前に決めた）"""
    r21 = (C / C.shift(20) - 1) * 100
    mt = TV.sum(axis=1)

    def roll(x, n):
        return x.rolling(n, min_periods=int(n * 0.7)).mean()
    att = (roll(TV, 20) / roll(TV, 120)).div(roll(mt, 20) / roll(mt, 120), axis=0) * 100 - 100
    pos = C.index.searchsorted(pd.to_datetime(df["date"]), side="right") - 1
    ci = {c: i for i, c in enumerate(C.columns)}
    Ra, At = r21.to_numpy(), att.to_numpy()
    v = np.array([(Ra[p, ci[t]], At[p, ci[t]]) if p >= 0 and t in ci else (np.nan, np.nan) for p, t in zip(pos, df["tic"])])
    ok = np.isfinite(v).all(axis=1)
    y, yr = df["yd"].astype(float) * 100, df["date"].str[:4].astype(int)
    L = ["### 日本株：銘柄の地図（横＝売買代金の増え方、縦＝20日の上げ、その区分の合図 − それ以外、％±標準誤差（回数））", "",
         "| 区分 | " + " | ".join(p[0] for p in PERS) + " |", "|---|" + "---|" * len(PERS)]
    up, at = v[:, 0] >= 10, v[:, 1] > 0
    for nm, m in (("そろって上（売買代金が増え、+10%以上）", up & at), ("注目が先（売買代金が増え、+10%未満）", ~up & at),
                  ("株価が先（売買代金は増えず、+10%以上）", up & ~at), ("静か（売買代金は増えず、+10%未満）", ~up & ~at)):
        cells = []
        for _, a, z in PERS:
            sub = ((yr >= a) & (yr < z)).to_numpy() & ok
            r = cdiff(y[sub], pd.Series(m[sub], index=y[sub].index), df["mon"])
            cells.append("—" if r is None else f"{r['m']:+.1f}±{r['se']:.1f}（{r['n']}）")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    return L + [""]


def proto(A, kinds):
    wk = A["rs"].index[::-1][::5][:13][::-1]
    out = []
    for n in A["rs"].columns:
        p = [[d.strftime("%y%m%d")] + [None if not np.isfinite(v) else round(float(v), 1) for v in (A[k].at[d, n] for k in ("rs", "share", "net", "turn", "r3"))] for d in wk]
        out.append({"name": n, "kind": kinds, "tv": round(float(A["tv"].iloc[-1][n]) / 1e8, 1), "p": p})
    return out


def main():
    L = ["# 業種マップ（強さ×資金の向き）の検証（自動生成）", "", (__doc__ or "").split("出力：")[0].split("\n", 2)[2].strip(), ""]
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    df = df[df["date"] >= "2008-01-01"].reset_index(drop=True)
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    sec = {f"{c}.T": s for c, s in zip(uni["code"], uni["sector"].fillna("")) if s}
    grp = json.load(open(os.path.join(ROOT, "docs", "data", "jp_groups.json")))["groups"]
    th = {g["name"]: [f"{c}.T" for c in g["codes"]] for g in grp if g["kind"] == "テーマ"}
    prices = dl_all(sorted(set(sec) | {t for v in th.values() for t in v}))
    C, TV = frames(prices, "2006-06-01")
    print("jp", C.shape, flush=True)
    G = {}
    for t, s in sec.items():
        if t in C.columns:
            G.setdefault(s, []).append(t)
    G = {k: v for k, v in G.items() if len(v) >= 5}
    A = axes(C, TV, G)
    L += sector_test(A, "日本株（東証33業種）") + signal_test(A, df, sec) + stock_test(C, TV, df)
    P = {"date": str(C.index[-1].date()), "jp": proto(A, "業種")}
    T = {k: [t for t in v if t in C.columns] for k, v in th.items()}
    C2, TV2 = C[C.index >= "2025-01-01"], TV[TV.index >= "2025-01-01"]
    P["jpT"] = proto(axes(C2, TV2, {k: v for k, v in T.items() if len(v) >= 3}), "テーマ")
    grp = json.load(open(os.path.join(ROOT, "docs", "data", "us_groups.json")))["groups"]
    us = {k: {g["name"]: g["codes"] for g in grp if g["kind"] == k} for k in ("業種", "テーマ")}
    pu = dl_all(sorted({c for d in us.values() for v in d.values() for c in v}))
    CU, TU = frames(pu, "2006-06-01")
    print("us", CU.shape, flush=True)
    for k, key in (("業種", "us"), ("テーマ", "usT")):
        g = {n: [c for c in v if c in CU.columns] for n, v in us[k].items()}
        g = {n: v for n, v in g.items() if len(v) >= 3}
        if k == "業種":
            AU = axes(CU, TU, g)
            L += sector_test(AU, "米国株（20業種）")
        else:
            AU = axes(CU[CU.index >= "2025-01-01"], TU[TU.index >= "2025-01-01"], g)
        P[key] = proto(AU, k)
    P["dateUS"] = str(CU.index[-1].date())
    open(os.path.join(OUT, "map_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(P, open(os.path.join(OUT, "map_proto.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
