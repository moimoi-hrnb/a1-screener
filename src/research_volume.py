"""出来高インジケータ（TradingView「Simple Volume」系の4本）の合図に、出来高そのものの効き目があるかの検証。

合図の定義は4本のコードから（しきい値は変えていない。検証の前に決めた）：
  ポケットピボット（PP）＝上げた日の出来高が、直前10日（5・20日も）の「下げた日」の出来高の最大より多い。上げ下げは前日の終値との比較（始値との比較も）
  売りのPP＝下げた日の出来高が、直前10日の「上げた日」の最大より多い
  青2連・紫2連、HVE（取れる期間で最大）・HVY（252日で最大）・HVQ（63日で最大）、極端に少ない（50日平均の1/5以下）・LVY・LVQ
  Bull Snort＝50日平均の3倍以上・終値が値幅の上から35%以内・前日比プラス、緑・赤＝50日平均より多い上げ・下げの日
  U/D比＝上げた日の出来高の合計 ÷ 下げた日の合計（20日・50日）
比べ方：翌日の寄りで買い、5・20・60営業日後の終値まで。
  差A＝同じ日の全銘柄の平均との差
  差B＝同じ日に、同じトレンド（終値が50日線と200日線の上かどうか）で、その日の騰落率も同じくらい（10区分）の銘柄との差 → 出来高だけの上乗せ
  標準誤差は月ごとのかたまり（前後3か月の重なりも補正）
対象：売買代金の20日平均が 日本 1億円以上・米国 500万ドル以上
はっきりした差とみなす基準：差B の20日か60日で |差÷標準誤差|≥3、4期間の向きが全部同じ
注意：上場廃止の銘柄はほぼ入っていない（今の銘柄の一覧から作るため）
出力：research/volume_summary.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_rank2 as R2  # noqa: E402
from research_margin4 import dl_all  # noqa: E402
from research_signs import cdiff  # noqa: E402

ROOT, OUT = R2.ROOT, R2.OUT
PERS = [("2008–14", 2008, 2015), ("2015–19", 2015, 2020), ("2020–22", 2020, 2023), ("2023–26", 2023, 2027), ("全期間", 2008, 2027)]


def frames(prices):
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    C = C[C.index >= "2006-06-01"].astype("float32")
    n = C.notna().sum(axis=1)
    C = C[n >= 0.3 * n.rolling(21, min_periods=1).median()]
    while len(C) > 30 and C.iloc[-1].notna().sum() < 0.7 * C.iloc[-21:-1].notna().sum(axis=1).median():
        C = C.iloc[:-1]
    g = {k: pd.DataFrame({t: p[k] for t, p in prices.items()}).reindex(C.index).astype("float32") for k in ("open", "high", "low", "volume")}
    return C, g["open"], g["high"], g["low"], g["volume"].where(g["volume"] > 0)


def signals(C, O, H, L, V):
    S = {}
    P = C.shift(1)
    up, dn = C > P, C < P
    a50 = V.rolling(50, min_periods=30).mean()
    r = V / a50
    z = V.fillna(0)
    def pp(u, d, k):  # noqa: E306
        m = z.where(d, 0).rolling(k, min_periods=k).max().shift(1)
        return u & (V > m) & (m > 0)
    b, s = pp(up, dn, 10), pp(dn, up, 10)
    S["PP（10日・前日比）"] = b
    S["PP（5日）"], S["PP（20日）"] = pp(up, dn, 5), pp(up, dn, 20)
    S["PP（10日・始値比）"] = pp(C > O, C < O, 10)
    S["PP かつ 50日平均より多い"] = b & (r > 1)
    S["PP だが 50日平均より少ない"] = b & (r <= 1)
    ma10, ma50, ma200 = C.rolling(10).mean(), C.rolling(50, min_periods=40).mean(), C.rolling(200, min_periods=150).mean()
    trend = (C > ma50) & (C > ma200)
    near = (C / C.rolling(25, min_periods=20).mean() - 1) <= 0.08
    S["PP・50日線と200日線の上"] = b & trend
    S["PP・線の上・25日線から+8%以内"] = b & trend & near
    S["PP・線の下"] = b & ~trend & ma200.notna()
    S["青2連"], S["紫2連"] = b & b.shift(1, fill_value=False), s & s.shift(1, fill_value=False)
    S["売りのPP（紫）"] = s
    S["売りのPP・線の上"] = s & trend
    S["売りのPP・線の下"] = s & ~trend & ma200.notna()
    q, y = V.rolling(63, min_periods=63).max().shift(1), V.rolling(252, min_periods=252).max().shift(1)
    e = V.expanding(min_periods=252).max().shift(1)
    S["HVE・上げ"], S["HVE・下げ"] = (V > e) & up, (V > e) & dn
    S["HVY・上げ"], S["HVY・下げ"] = (V > y) & up, (V > y) & dn
    S["HVQ・上げ"], S["HVQ・下げ"] = (V > q) & up, (V > q) & dn
    S["極端に少ない（1/5以下）"] = r <= 0.2
    lq, ly = V.rolling(63, min_periods=63).min().shift(1), V.rolling(252, min_periods=252).min().shift(1)
    S["LVQ（3か月で最少）"], S["LVY（1年で最少）"] = V < lq, V < ly
    S["LVQ・線の上"] = (V < lq) & trend
    cl = (H > L) & (C >= H - 0.35 * (H - L))
    S["Bull Snort（3倍・高値引け）"] = up & (r >= 3) & cl
    S["3倍・上げ・高値引けでない"] = up & (r >= 3) & ~cl
    S["緑（上げ・平均超）"], S["赤（下げ・平均超）"] = up & (r > 1), dn & (r > 1)
    S["上げ・1.5〜3倍"], S["下げ・1.5倍以上"] = up & (r > 1.5) & (r < 3), dn & (r > 1.5)
    S["上げ・平均の半分以下"], S["下げ・平均の半分以下"] = up & (r <= .5), dn & (r <= .5)
    for k in (20, 50):
        u = z.where(up, 0).rolling(k).sum() / z.where(dn, 0).rolling(k).sum().replace(0, np.nan)
        S[f"U/D比{k}日 1.25以上"], S[f"U/D比{k}日 0.8以下"] = u >= 1.25, u <= 0.8
        S[f"U/D比{k}日 2以上"] = u >= 2
    n10 = b.astype("int8").rolling(10, min_periods=1).sum()
    S["PP が10日で3回以上"] = n10 >= 3
    s10 = s.astype("int8").rolling(10, min_periods=1).sum()
    S["売りのPPが10日で3回以上"] = s10 >= 3
    return S, trend


def stat(e, mon):
    """平均と、月ごとのかたまり（前後3か月の重なりも補正）の標準誤差"""
    n = len(e)
    if n < 100:
        return None
    m = e.mean()
    u = np.bincount(mon, weights=e - m)
    u = u[mon.min():]
    v = u @ u
    for k in (1, 2, 3):
        if len(u) > k:
            v += 2 * (1 - k / 4) * (u[k:] @ u[:-k])
    return m, np.sqrt(max(v, 1e-18)) / n, n


def fm(s):
    return "—" if s is None else f"{s[0]:+.2f}±{s[1]:.2f}"


def panel(prices, floor, title):
    C, O, H, L, V = frames(prices)
    print(title, C.shape, flush=True)
    S, trend = signals(C, O, H, L, V)
    tv = (C * V).rolling(20, min_periods=14).mean()
    ma = C.rolling(200, min_periods=150).mean()
    ok = (tv >= floor) & V.notna() & ma.notna() & (C.index.year >= 2008)[:, None]
    ok = ok.to_numpy()
    r1 = (C / C.shift(1) - 1).where(ok)
    dec = np.minimum((r1.rank(axis=1, pct=True) * 10).fillna(0).to_numpy(), 9.999).astype("int64")
    code = np.arange(len(C))[:, None] * 20 + dec + 10 * trend.to_numpy()
    yr = C.index.year.to_numpy()
    mon = (yr - 2008) * 12 + C.index.month.to_numpy() - 1
    Y, YY = np.broadcast_to(mon[:, None], ok.shape), np.broadcast_to(yr[:, None], ok.shape)
    ent = O.shift(-1).where(lambda x: x > 0)
    R, rows = {}, []
    for h in (5, 20, 60):
        F = ((C.shift(-h) / ent - 1).clip(-0.9, 3) * 100).to_numpy("float64")
        v = ok & np.isfinite(F) & np.isfinite(r1.to_numpy())
        w = np.where(v, F, 0)
        day = np.broadcast_to(np.arange(len(C))[:, None], ok.shape)
        nA = np.bincount(day[v], minlength=len(C))
        eA = np.bincount(day[v], weights=F[v], minlength=len(C)) / np.maximum(nA, 1)
        nB = np.bincount(code[v], minlength=len(C) * 20)
        eB = np.bincount(code[v], weights=F[v], minlength=len(C) * 20) / np.maximum(nB, 1)
        A, B = w - eA[:, None], w - eB[code]
        v2 = v & (nB[code] >= 5)
        for k, m in S.items():
            m = m.to_numpy()
            for nm, a, z in PERS:
                q = m & v2 & (YY >= a) & (YY < z)
                R[k, h, nm] = stat(A[q], Y[q]), stat(B[q], Y[q]), float((B[q] > 0).mean() * 100) if q.any() else np.nan
        del F, w, A, B
    base = int(ok.sum())
    Lm = [f"## {title}（{C.shape[1]:,}銘柄、{C.index[-1].date()} まで）", ""]
    for h in (20, 60, 5):
        Lm += [f"### {h}営業日後：差B（同じ日・同じトレンド・同じくらいの騰落率の銘柄との差、％±標準誤差）", "",
               "| 合図 | 当てはまる割合 | " + " | ".join(p[0] for p in PERS) + " | 差A 全期間 | 判定 |", "|---|---|" + "---|" * (len(PERS) + 2)]
        for k, m in S.items():
            b = [R[k, h, p[0]][1] for p in PERS]
            al = b[-1]
            sg = al is not None and all(x is not None and np.sign(x[0]) == np.sign(al[0]) for x in b)
            j = "—" if al is None else ("**" + ("良い" if al[0] > 0 else "悪い") + "**") if sg and abs(al[0]) >= 3 * al[1] else ("はっきりしない" if abs(al[0]) < 3 * al[1] else "期間で向きが変わる")
            Lm.append(f"| {k} | {(m.to_numpy() & ok).sum() / base * 100:.1f}% | " + " | ".join(fm(x) for x in b) + f" | {fm(R[k, h, '全期間'][0])} | {j} |")
        Lm.append("")
    return Lm, (C, O, H, L, V, S)


def a1_test(D, df):
    C, O, H, L, V, S = D
    pos = C.index.searchsorted(pd.to_datetime(df["date"]), side="right") - 1
    ci = {c: i for i, c in enumerate(C.columns)}
    j = np.array([ci.get(t, -1) for t in df["tic"]])
    good = (pos >= 260) & (j >= 0)
    X = dict(S)
    for nm, k in (("PP（10日・前日比）", "直前10日にPPが2回以上"), ("売りのPP（紫）", "直前10日に売りのPPが1回以上"), ("極端に少ない（1/5以下）", "直前10日に極端に少ない日"), ("LVQ（3か月で最少）", "直前10日にLVQ"), ("HVY・上げ", "直前60日にHVY・上げ")):
        n = 60 if "60" in k else 10
        X[k] = S[nm].astype("int8").shift(1, fill_value=0).rolling(n, min_periods=1).sum() >= (2 if "2回" in k else 1)
    y, yr = df["yd"].astype(float) * 100, df["date"].str[:4].astype(int)
    Lm = ["## 日本株：A1 の合図の日に重なったとき（同じ月の合図の平均との差の、あり − なし、％±標準誤差（回数））", "",
          "| 合図の日の出来高 | " + " | ".join(p[0] for p in PERS) + " | 判定 |", "|---|" + "---|" * (len(PERS) + 1)]
    for k, m in X.items():
        M = m.to_numpy()
        v = np.zeros(len(df), bool)
        v[good] = M[pos[good], j[good]]
        c = []
        for _, a, z in PERS:
            q = ((yr >= a) & (yr < z)).to_numpy() & good & y.notna().to_numpy()
            c.append(cdiff(y[q], pd.Series(v[q], index=y[q].index), df["mon"]))
        al = c[-1]
        sg = al and all(x and np.sign(x["m"]) == np.sign(al["m"]) for x in c)
        t = "—" if not al else ("**" + ("良い" if al["m"] > 0 else "悪い") + "**") if sg and abs(al["m"]) >= 2.5 * al["se"] else "はっきりしない" if abs(al["m"]) < 2.5 * al["se"] else "期間で向きが変わる"
        Lm.append(f"| {k} | " + " | ".join("—" if not x else f"{x['m']:+.1f}±{x['se']:.1f}（{x['n']}）" for x in c) + f" | {t} |")
    return Lm + [""]


def main():
    Lm = ["# 出来高の合図の検証（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    df = R2.RK.prep(json.load(open(os.path.join(OUT, "rank_trades.json")))["jp"])
    df = df[df["date"] >= "2008-01-01"].reset_index(drop=True)
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    a, D = panel(dl_all(sorted({f"{c}.T" for c in uni["code"]} | set(df["tic"]))), 1e8, "日本株")
    Lm += a + a1_test(D, df)
    del D
    us = pd.read_csv(os.path.join(ROOT, "data", "universe_us.csv"), dtype=str)
    a, _ = panel(dl_all(sorted({c.replace(".", "-") for c in us["code"].dropna()})), 5e6, "米国株")
    Lm += a
    open(os.path.join(OUT, "volume_summary.md"), "w", encoding="utf-8").write("\n".join(Lm) + "\n")
    print("\n".join(Lm))


if __name__ == "__main__":
    main()
