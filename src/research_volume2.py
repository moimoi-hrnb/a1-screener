"""出来高の合図の検証・その2：非公開の3本（Pocket Pivot Volume [Trade_Logic1019]／Pro-Setups: Volume／Simple Volume with Pocket Pivots）の説明にある条件のうち、その1で確かめていないもの。

定義は3本の説明文のとおり（しきい値は検証の前に決めた）：
  PP＋50日線の上・乖離10%以内 … Trade_Logic1019 の条件。Watch＝直近21日に1回以上、Confirmed＝2回以上・3回以上（今日も PP）
  PP＋陽線・値幅の上半分で引け／売りのPP＋陰線・値幅の下半分で引け … Pro-Setups の青・赤
  FHV … 陽線・上半分で引け・出来高が直前10日の最大の2倍以上
  HVD … 10年（2,520日）で最大
  静かな日 … 直近5日で最少、かつ50日平均の65%未満。その後の5日以内の PP・FHV も見る
  赤の未消化 … 直近20日の「平均より多い下げの日」の高値を、終値がまだ越えていない（元祖の説明の RRV）。今日越えた日も見る
  Power Volume … 5%以上の上げ・下げで50万株以上
  もみ合いの中の PP … 直近20日の高値と安値の差が15%以内で、21日に PP が2回以上・今日も PP
比べ方・対象・期間・基準は、その1（src/research_volume.py）と同じ
注意：上場廃止の銘柄はほぼ入っていない
出力：research/volume2_summary.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_rank2 as R2  # noqa: E402
import research_volume as RV  # noqa: E402
from research_margin4 import dl_all  # noqa: E402
from research_signs import cdiff  # noqa: E402

ROOT, OUT = R2.ROOT, R2.OUT


def signals(C, O, H, L, V):
    P = C.shift(1)
    up, dn, z = C > P, C < P, V.fillna(0)
    a50 = V.rolling(50, min_periods=30).mean()
    r = V / a50
    ma50, ma200 = C.rolling(50, min_periods=40).mean(), C.rolling(200, min_periods=150).mean()
    trend = (C > ma50) & (C > ma200)
    cr = (C - L) / (H - L).where(H > L)

    def pp(u, d):
        m = z.where(d, 0).rolling(10, min_periods=10).max().shift(1)
        return u & (V > m) & (m > 0)

    def cnt(m, n):
        return m.astype("int8").rolling(n, min_periods=1).sum()

    def ago(m, n):
        return cnt(m.shift(1, fill_value=False), n) >= 1
    b, s = pp(up, dn), pp(dn, up)
    S = {}
    t = b & (C > ma50) & (C / ma50 <= 1.10)
    S["PP＋50日線の上・乖離10%以内"] = t
    S["同・21日に2回以上（Confirmed）"] = t & (cnt(t, 21) >= 2)
    S["同・21日に3回以上"] = t & (cnt(t, 21) >= 3)
    S["PP が21日に3回以上（条件なし・毎日）"] = cnt(b, 21) >= 3
    pb = b & (C > O) & (cr >= .5)
    S["PP＋陽線・上半分で引け"] = pb
    S["PP＋陰線か下半分で引け"] = b & ~pb
    ps = s & (C < O) & (cr <= .5)
    S["売りのPP＋陰線・下半分で引け"] = ps
    m10 = V.rolling(10, min_periods=10).max().shift(1)
    f = (C > O) & up & (cr >= .5) & (V >= 2 * m10)
    S["FHV（10日の最大の2倍）"] = f
    S["FHV・平均の3倍未満"] = f & (r < 3)
    S["FHV・線の上"] = f & trend
    d10 = V.rolling(2520, min_periods=2520).max().shift(1)
    S["HVD（10年で最大）・上げ"], S["HVD・下げ"] = (V > d10) & up, (V > d10) & dn
    q = (V <= V.rolling(5, min_periods=5).min()) & (r < .65)
    S["静かな日（5日で最少・65%未満）"] = q
    S["静かな日・線の上"] = q & trend
    S["静かな日の後（5日以内）の PP"] = b & ago(q, 5)
    S["静かな日の後の PP・線の上"] = b & ago(q, 5) & trend
    S["静かな日の後の FHV"] = f & ago(q, 5)
    red = dn & (r > 1)
    top = H.where(red).rolling(20, min_periods=1).max().shift(1)
    S["赤の未消化（20日の赤の高値より下）"] = C < top
    S["赤の未消化・線の上"] = (C < top) & trend
    S["赤の高値を今日越えた"] = (C > top) & (P <= top)
    S["赤の高値を今日越えた・緑か PP"] = (C > top) & (P <= top) & (b | (r > 1))
    chg = C / P - 1
    S["Power Volume・上げ"], S["Power Volume・下げ"] = (chg >= .05) & (V >= 5e5), (chg <= -.05) & (V >= 5e5)
    base = (H.rolling(20).max() / L.rolling(20).min() - 1).shift(1) <= .15
    S["もみ合いの中で PP 2回以上"] = b & base & (cnt(b, 21) >= 2)
    S["もみ合いの中で PP 2回以上・線の上"] = b & base & (cnt(b, 21) >= 2) & trend
    return S, trend


def a1(D, df):
    C, S = D[0], D[5]
    pos = C.index.searchsorted(pd.to_datetime(df["date"]), side="right") - 1
    ci = {c: i for i, c in enumerate(C.columns)}
    j = np.array([ci.get(t, -1) for t in df["tic"]])
    good = (pos >= 260) & (j >= 0)
    y, yr = df["yd"].astype(float) * 100, df["date"].str[:4].astype(int)
    Lm = ["## 日本株：A1 の合図の日に重なったとき（同じ月の合図の平均との差の、あり − なし、％±標準誤差（回数））", "",
          "| 合図の日の出来高 | " + " | ".join(p[0] for p in RV.PERS) + " | 判定 |", "|---|" + "---|" * (len(RV.PERS) + 1)]
    for k, m in S.items():
        v = np.zeros(len(df), bool)
        v[good] = m.to_numpy()[pos[good], j[good]]
        c = []
        for _, a, z in RV.PERS:
            q = ((yr >= a) & (yr < z)).to_numpy() & good & y.notna().to_numpy()
            c.append(cdiff(y[q], pd.Series(v[q], index=y[q].index), df["mon"]))
        al = c[-1]
        sg = al and all(x and np.sign(x["m"]) == np.sign(al["m"]) for x in c)
        t = "—" if not al else "はっきりしない" if abs(al["m"]) < 2.5 * al["se"] else ("**" + ("良い" if al["m"] > 0 else "悪い") + "**") if sg else "期間で向きが変わる"
        Lm.append(f"| {k} | " + " | ".join("—" if not x else f"{x['m']:+.1f}±{x['se']:.1f}（{x['n']}）" for x in c) + f" | {t} |")
    return Lm + [""]


def main():
    RV.signals = signals
    Lm = ["# 出来高の合図の検証・その2（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    df = R2.RK.prep(json.load(open(os.path.join(OUT, "rank_trades.json")))["jp"])
    df = df[df["date"] >= "2008-01-01"].reset_index(drop=True)
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    a, D = RV.panel(dl_all(sorted({f"{c}.T" for c in uni["code"]} | set(df["tic"]))), 1e8, "日本株")
    Lm += a + a1(D, df)
    del D
    us = pd.read_csv(os.path.join(ROOT, "data", "universe_us.csv"), dtype=str)
    a, _ = RV.panel(dl_all(sorted({c.replace(".", "-") for c in us["code"].dropna()})), 5e6, "米国株")
    Lm += a
    open(os.path.join(OUT, "volume2_summary.md"), "w", encoding="utf-8").write("\n".join(Lm) + "\n")
    print("\n".join(Lm))


if __name__ == "__main__":
    main()
