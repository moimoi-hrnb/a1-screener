"""出来高の合図の検証・その3：比べる相手をもっと厳しくそろえた確かめ直し。

その1・その2は「同じ日・同じトレンド・その日の騰落率の10区分」で比べた。急増した日は上げ幅がとくに大きいので、上げ過ぎの反動を出来高の効き目と取り違えているおそれがある。
ここでは、同じ月に、騰落率の幅（17区分。+3〜5%、+5〜7%、+7〜10%、+10〜15%、+15〜20%、+20%以上…）・トレンド・ふだんの値動きの大きさ（直前60日、3区分）が全部同じで、その合図が出ていない銘柄と比べる。
値＝翌日の寄りで買い、20・60営業日後の終値まで。先に同じ日の全銘柄の平均を引く（％±標準誤差、月ごとのかたまり・前後3か月の重なりも補正）。
勝率＝プラスで終わった割合の、比べる相手との差（ポイント）。「翌終」＝翌日の寄りでなく終値で買った場合（寄りの飛びの影響を除く）
基準は同じ：|差÷標準誤差|≥3 かつ4期間の向きが全部同じ
出力：research/volume3_summary.md
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volume as RV  # noqa: E402
import research_volume2 as RV2  # noqa: E402
from research_margin4 import dl_all  # noqa: E402

ROOT, OUT, PERS = RV.ROOT, RV.OUT, RV.PERS
BANDS = np.array([-.2, -.15, -.10, -.07, -.05, -.03, -.02, -.01, 0, .01, .02, .03, .05, .07, .10, .15, .20])


def sigs(C, O, H, L, V):
    a, tr = RV.signals(C, O, H, L, V)
    b, _ = RV2.signals(C, O, H, L, V)
    r = V / V.rolling(50, min_periods=30).mean()
    up, dn = C > C.shift(1), C < C.shift(1)
    S = {"急増（3倍以上で上げ）": up & (r >= 3), "急増・高値引け": a["Bull Snort（3倍・高値引け）"], "急増・高値引けでない": a["3倍・上げ・高値引けでない"],
         "上げ・2〜3倍": up & (r >= 2) & (r < 3), "上げ・3〜5倍": up & (r >= 3) & (r < 5), "上げ・5倍以上": up & (r >= 5),
         "急増・線の上": up & (r >= 3) & tr, "急増・線の下": up & (r >= 3) & ~tr, "下げ・3倍以上": dn & (r >= 3)}
    for k in ("PP（10日・前日比）", "売りのPP（紫）", "HVY・上げ", "HVE・上げ", "極端に少ない（1/5以下）"):
        S[k] = a[k]
    for k in ("同・21日に2回以上（Confirmed）", "FHV（10日の最大の2倍）", "FHV・平均の3倍未満", "静かな日（5日で最少・65%未満）", "赤の高値を今日越えた", "Power Volume・上げ", "Power Volume・下げ", "もみ合いの中で PP 2回以上"):
        S[k] = b[k]
    return S, tr


def run(prices, floor, title):
    C, O, H, L, V = RV.frames(prices)
    S, tr = sigs(C, O, H, L, V)
    tv = (C * V).rolling(20, min_periods=14).mean()
    r1 = C / C.shift(1) - 1
    sd = r1.rolling(60, min_periods=40).std().shift(1)
    ok = ((tv >= floor) & V.notna() & C.rolling(200, min_periods=150).mean().notna() & r1.notna() & sd.notna() & (C.index.year >= 2008)[:, None]).to_numpy()
    vt = np.minimum((sd.where(ok).rank(axis=1, pct=True) * 3).fillna(0).to_numpy(), 2.999).astype("int64")
    yr = C.index.year.to_numpy()
    mon = (yr - 2008) * 12 + C.index.month.to_numpy() - 1
    di, _ = np.nonzero(ok)
    bd = np.searchsorted(BANDS, r1.to_numpy()[ok], side="right")
    cell = ((mon[di] * 18 + bd) * 2 + tr.to_numpy()[ok]) * 3 + vt[ok]
    nc = int(cell.max()) + 1
    X = {k: m.to_numpy()[ok] for k, m in S.items()}
    ent = O.shift(-1).where(lambda x: x > 0)
    print(title, C.shape, len(di), flush=True)
    Lm = [f"## {title}（{C.shape[1]:,}銘柄、{C.index[-1].date()} まで）", ""]
    for h in (20, 60):
        fx = C.shift(-h)
        F = ((fx / ent - 1).clip(-0.9, 3) * 100).to_numpy("float64")[ok]
        G = ((fx / C.shift(-1) - 1).clip(-0.9, 3) * 100).to_numpy("float64")[ok]
        v = np.isfinite(F) & np.isfinite(G)
        nd = np.maximum(np.bincount(di[v], minlength=len(C)), 1)
        dm = lambda Z: np.where(v, Z - (np.bincount(di[v], weights=Z[v], minlength=len(C)) / nd)[di], 0)  # noqa: E731
        Ys = {"d": dm(F), "g": dm(G), "w": np.where(v, F > 0, 0) * 100.0}
        T = {k: np.bincount(cell[v], weights=y[v], minlength=nc) for k, y in Ys.items()}
        N = np.bincount(cell[v], minlength=nc)
        Lm += [f"### {h}営業日後", "", "| 合図 | 回数 | " + " | ".join(p[0] for p in PERS) + " | 勝率の差 全期間 | 勝率の差 2023–26 | 翌終 全期間 | 判定 |", "|---|---|" + "---|" * (len(PERS) + 4)]
        for k, x in X.items():
            q = x & v
            ns = N - np.bincount(cell[q], minlength=nc)
            q &= ns[cell] >= 5
            D = {}
            for n_, y in Ys.items():
                sg = np.bincount(cell[x & v], weights=y[x & v], minlength=nc)
                D[n_] = (y - ((T[n_] - sg) / np.maximum(ns, 1))[cell])
            yy, mm = yr[di], mon[di]
            res = {}
            for n_ in D:
                for nm, a, z in PERS:
                    s = q & (yy >= a) & (yy < z)
                    res[n_, nm] = RV.stat(D[n_][s], mm[s])
            b = [res["d", p[0]] for p in PERS]
            al = b[-1]
            same = al is not None and all(u is not None and np.sign(u[0]) == np.sign(al[0]) for u in b)
            j = "—" if al is None else "はっきりしない" if abs(al[0]) < 3 * al[1] else ("**" + ("良い" if al[0] > 0 else "悪い") + "**") if same else "期間で向きが変わる"
            Lm.append(f"| {k} | {int(q.sum()):,} | " + " | ".join(RV.fm(u) for u in b) + f" | {RV.fm(res['w', '全期間'])} | {RV.fm(res['w', '2023–26'])} | {RV.fm(res['g', '全期間'])} | {j} |")
        Lm.append("")
    return Lm


def main():
    Lm = ["# 出来高の合図の検証・その3（比べる相手を厳しくそろえた。自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    Lm += run(dl_all(sorted({f"{c}.T" for c in uni["code"]})), 1e8, "日本株")
    us = pd.read_csv(os.path.join(ROOT, "data", "universe_us.csv"), dtype=str)
    Lm += run(dl_all(sorted({c.replace(".", "-") for c in us["code"].dropna()})), 5e6, "米国株")
    open(os.path.join(OUT, "volume3_summary.md"), "w", encoding="utf-8").write("\n".join(Lm) + "\n")
    print("\n".join(Lm))


if __name__ == "__main__":
    main()
