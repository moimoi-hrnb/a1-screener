"""B2（Trading Value Pro v9）のサインと判断は、その後の成績を見分けるか。B24 に取り込むべきものがあるか。

定義は B2 のコードどおり（日足・初期値）。売買代金＝(高値+安値+終値)÷3×出来高、平常＝前日までの20日平均、
  活況・大口流入・異常＝平常比が exp(1.0・1.75・2.5×対数の散らばり)以上（散らばり＝前日までの60日の中央絶対偏差×1.4826）
  吸収＝大口流入以上で値動き±1.5%以内、ブレイク＝大口流入以上・+2%以上・終値が60日で最高、細り高値＝終値が60日で最高なのに20日平均の売買代金が下向き、継続流入＝10日に3日以上が活況
  判断＝買い・買い準備・警戒・売り（資金の向きは値動きから推定した買いの割合×売買代金の50日合計）
比べ方：翌日の寄りで買い、同じ日の全銘柄の平均との差（%）。売買代金の20日平均が 日本 1億円以上・米国 500万ドル以上。「判断」は B2 と同じく 10億円・2,000万ドル以上
B24 に加える基準（先に決めた）：20日後か60日後で |差÷誤差|≥3、4期間とも同じ向き、B24 の注意が無い日だけで見ても |差÷誤差|≥3
出力：research/tover3_summary.md
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_tover as T1  # noqa: E402
import research_volume as RV  # noqa: E402


def ncdf(x):
    t = 1 / (1 + .2316419 * x.abs())
    d = .3989422804014327 * np.exp(-x * x / 2)
    p = d * t * (.319381530 + t * (-.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))))
    return (1 - p).where(x >= 0, p)


def b2(C, H, L, V, cut):
    tv = (H + L + C) / 3 * V.fillna(0)
    P = C.shift(1)
    s20, s60 = tv.rolling(20).mean(), tv.rolling(60).mean()
    lg = np.log(tv.where(tv > 0))
    med = lg.rolling(60).median()
    sd = ((lg - med).abs().rolling(60).median() * 1.4826).shift(1)
    rv = tv / s20.shift(1)
    tier = sum((rv >= np.exp(z * sd)).astype("int8") for z in (1.0, 1.75, 2.5)).where(sd > 0, 0)
    lr = np.log(C / P)
    bf = ncdf(lr / lr.rolling(60).std(ddof=0))
    net = (tv * (2 * bf - 1)).fillna(0).rolling(50).sum()
    chg = (C / P - 1) * 100
    newhi = C > C.rolling(60).max().shift(1)
    absorb = (tier >= 2) & (chg.abs() <= 1.5)
    brk = (tier >= 2) & (chg >= 2) & newhi
    slope = -2 * s20.shift(4) - s20.shift(3) + s20.shift(1) + 2 * s20
    thin = newhi & ~(slope >= 0)
    hi, lo = H.rolling(60).max(), L.rolling(60).min()
    pos = (C - lo) / (hi - lo).where(hi > lo) * 100
    fin, fout, buy, sell = net > 0, net < 0, bf >= .55, bf <= .45
    left = s20 >= cut
    A = {}
    for k, c in (("売り", (tier >= 2) & sell & fout), ("警戒（高値圏の吸収）", absorb & (pos >= 75)), ("警戒（高値寄りで流出）", (tier >= 2) & fout & (pos >= 60)), ("買い（ブレイク）", brk & fin),
                 ("買い（急増＋買い優勢）", (tier >= 2) & buy & fin), ("買い準備（安値圏の吸収）", absorb & (pos <= 45) & fin), ("買い準備（活況＋流入）", (tier >= 1) & fin & (s20 > s60))):
        A["判断：" + k] = left & c
        left = left & ~c
    return {"活況": tier == 1, "大口流入": tier == 2, "異常": tier == 3, "吸収": absorb, "ブレイク": brk, "60日の新高値ぜんぶ（比べる相手）": newhi, "細り高値": thin, "細っていない新高値": newhi & ~thin,
            "継続流入": (tier >= 1).astype("int8").rolling(10).sum() >= 3, "資金の向きがプラス": fin, "資金の向きがマイナス": fout,
            "判断：買いと買い準備ぜんぶ": A["判断：買い（ブレイク）"] | A["判断：買い（急増＋買い優勢）"] | A["判断：買い準備（安値圏の吸収）"] | A["判断：買い準備（活況＋流入）"], **A,
            "10億円・2,000万ドルに届かない（見送り）": s20 < cut}


def market(nm, px, floor, cut):
    C, O, H, L, V = (x.astype("float64") for x in RV.frames(px))
    print(nm, C.shape, flush=True)
    m200 = C.rolling(200, min_periods=150).mean()
    ok = np.array(((C * V).rolling(20, min_periods=14).mean() >= floor) & V.notna() & m200.notna() & C.shift(1).notna() & (C.index.year >= 2008)[:, None])
    t = T1.Test(C, O, ok)
    A = T1.marks(C, O, H, L, V)
    quiet = (~(A["▼▼ 飛びつき"] | A["▼ 弱い形"] | A["極端に少ない"] | A["細り"])).to_numpy()[ok]
    S = b2(C, H, L, V, cut)
    Lm = []
    for h in (20, 60):
        Lm += [f"## {nm}・{h}営業日後（下の段は、B24 の注意が無い日だけ）", ""] + T1.HD
        for k, m in S.items():
            Lm += [t.row(k, m, h), t.row("　注意なしの日だけ", m, h, quiet)]
        Lm.append("")
    return Lm


def main():
    from research_margin4 import dl_all
    R = ["# B2（Trading Value Pro）のサインの確かめ（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for nm, m, fl, cut in (("日本株", "jp", 1e8, 1e9), ("米国株", "us", 5e6, 2e7)):
        u = pd.read_csv(os.path.join(RV.ROOT, "data", f"universe_{m}.csv"), dtype=str).dropna(subset=["code"]).drop_duplicates("code")
        tk = u["code"] + ".T" if m == "jp" else u["code"].str.replace(".", "-", regex=False)
        R += market(nm, dl_all(sorted(tk)), fl, cut)
        open(os.path.join(RV.OUT, "tover3_summary.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
