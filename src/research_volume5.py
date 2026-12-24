"""出来高インジケータ8本の比べ方：それぞれの初期設定どおりの「良い印」「悪い印」が出た日の、その後の成績。

① Adv Simple Volume（青／紫）　② Volume Milestones（3か月以上で最大。上げ下げを問わない）　③ Simple Volume Pro（青・Bull Snort・最大の出来高／赤）
④ Smart Volume（青・最大の出来高／赤）　⑤ Trade_Logic1019（50日線の上・乖離10%以内の青、21日に2回以上で Confirmed）
⑥ Pro-Setups（陽線・上半分で引けた青と FHV／陰線・下半分で引けた赤）　⑦ 元祖 Simple Volume（青・Bull Snort・最大の出来高／平均より多い下げ）　⑧ B24（青は目印。▼が悪い印）
③④は上げ下げを始値と比べる（初期設定）。ほかは前日の終値。⑤〜⑦は非公開なので、説明文の定義で作った。⑦の初期設定が始値か終値かは分からないため、終値とした
差・勝率の差の測り方と基準は、その3（src/research_volume3.py）と同じ。そのままの成績＝翌日の寄りで買い、20営業日後の終値までの平均と勝率（比べる相手を引かない）。カッコは同じ日の全銘柄の平均
出力：research/volume5_summary.md
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volume as RV  # noqa: E402
import research_volume3 as R3  # noqa: E402
from research_margin4 import dl_all  # noqa: E402


def sigs(C, O, H, L, V):
    P, z = C.shift(1), V.fillna(0)
    r = V / V.rolling(50, min_periods=30).mean()
    ma50 = C.rolling(50, min_periods=40).mean()
    tr = (C > ma50) & (C > C.rolling(200, min_periods=150).mean())
    rg = H > L
    cr = (C - L) / (H - L).where(rg)
    uc, dc, uo, do = C > P, C < P, C > O, C < O

    def pp(u, d):
        m = z.where(d, 0).rolling(10, min_periods=10).max().shift(1)
        return u & (V > m) & (m > 0)
    bc, sc, bo = pp(uc, dc), pp(dc, uc), pp(uo, do)
    hv = V > V.rolling(63, min_periods=63).max().shift(1)
    sn = uc & (r >= 3) & rg & (cr >= .65)
    t = bc & (C > ma50) & (C / ma50 <= 1.10)
    fhv = uo & (cr >= .5) & (V >= 2 * V.rolling(10, min_periods=10).max().shift(1))
    S = {"① 良い印（青）": bc, "② 良い印（3か月以上で最大）": hv, "③ 良い印（青・Bull Snort・最大）": bo | sn | (hv & uo), "③ のうち Bull Snort": sn,
         "④ 良い印（青・最大）": bo | (hv & uo), "⑤ 良い印（条件つきの青）": t, "⑤ Confirmed": t & (t.astype("int8").rolling(21, min_periods=1).sum() >= 2),
         "⑥ 良い印（青・FHV）": (bc & uo & (cr >= .5)) | fhv, "⑦ 良い印（青・Bull Snort・最大）": bc | sn | (hv & uc),
         "① 悪い印（紫）": sc, "③④ 悪い印（赤）": do & (r > 1), "⑥ 悪い印（赤）": sc & do & (cr <= .5), "⑦ 悪い印（赤）": dc & (r > 1),
         "⑧ B24 の▼": (uc & (r >= 3) & rg & (cr < .65)) | (dc & (r >= 3)), "極端に少ない（③④⑦⑧のオレンジ）": r <= .2}
    return S, tr


def raw(prices, floor):
    """そのままの成績（比べる相手を引かない）"""
    C, O, H, L, V = RV.frames(prices)
    S, _ = sigs(C, O, H, L, V)
    r1 = C / C.shift(1) - 1
    ok = (((C * V).rolling(20, min_periods=14).mean() >= floor) & V.notna() & C.rolling(200, min_periods=150).mean().notna() & r1.rolling(60, min_periods=40).std().shift(1).notna() & (C.index.year >= 2008)[:, None]).to_numpy()
    F = ((C.shift(-20) / O.shift(-1).where(lambda x: x > 0) - 1).clip(-0.9, 3) * 100).to_numpy("float64")
    ok &= np.isfinite(F)
    n = np.maximum(ok.sum(axis=1), 1)
    day, dw = np.where(ok, F, 0).sum(axis=1) / n, ((F > 0) & ok).sum(axis=1) / n * 100
    y = C.index.year.to_numpy()
    Lm = ["### そのままの成績（20営業日後。カッコは同じ日の全銘柄の平均）", "", "| 印 | 平均 全期間 | 勝率 全期間 | 平均 2023–26 | 勝率 2023–26 |", "|---|---|---|---|---|"]
    for k, m in S.items():
        c = []
        for a in (2008, 2023):
            q = m.to_numpy() & ok & (y >= a)[:, None]
            d = np.nonzero(q)[0]
            c += [f"{F[q].mean():+.2f}%（{day[d].mean():+.2f}%）", f"{(F[q] > 0).mean() * 100:.1f}%（{dw[d].mean():.1f}%）"] if len(d) else ["—", "—"]
        Lm.append(f"| {k} | " + " | ".join(c) + " |")
    return Lm + [""]


def main():
    R3.sigs = sigs
    Lm = ["# 出来高インジケータ8本の比べ方（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for nm, f, col, fl in (("日本株", "jp", lambda c: f"{c}.T", 1e8), ("米国株", "us", lambda c: c.replace(".", "-"), 5e6)):
        u = pd.read_csv(os.path.join(R3.ROOT, "data", f"universe_{f}.csv"), dtype=str)
        p = dl_all(sorted({col(c) for c in u["code"].dropna()}))
        Lm += R3.run(p, fl, nm) + raw(p, fl)
        del p
    open(os.path.join(R3.OUT, "volume5_summary.md"), "w", encoding="utf-8").write("\n".join(Lm) + "\n")
    print("\n".join(Lm))


if __name__ == "__main__":
    main()
