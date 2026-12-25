"""research_tover3 の続き：米国株で「弱い」と出た B2 のサインは、銘柄の大きさや値動きの大きさの違いのせいではないか。

比べる相手：同じ日に、売買代金（3区分）・ふだんの値動き（5区分）・直前60日の騰落（3区分）が同じで、サインの無い銘柄。翌日の寄りで買う
  （同じ月で比べると、同じ銘柄の月内の前後の日が混ざり、でたらめな株価でも新高値が「弱い」と出たので、同じ日にした）
残す基準（先に決めた）：60営業日後の差が誤差の3倍以上で、4期間とも同じ向き。勝率も同じ向き
出力：research/tover4_summary.md
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_tover as T1  # noqa: E402
import research_tover3 as T3  # noqa: E402
import research_volume as RV  # noqa: E402


def market(nm, px, floor, cut):
    C, O, H, L, V = (x.astype("float64") for x in RV.frames(px))
    tv = (C * V).rolling(20, min_periods=14).mean()
    sd = (C / C.shift(1) - 1).rolling(60, min_periods=40).std()
    r60 = C / C.shift(60) - 1
    ok = np.array((tv >= floor) & V.notna() & C.rolling(200, min_periods=150).mean().notna() & sd.notna() & r60.notna() & (C.index.year >= 2008)[:, None])
    t = T1.Test(C, O, ok)
    q = lambda x, n: np.minimum((x.where(ok).rank(axis=1, pct=True) * n).fillna(0).to_numpy(), n - .001).astype("int64")[ok]  # noqa: E731
    cell = ((t.di * 3 + q(tv, 3)) * 5 + q(sd, 5)) * 3 + q(r60, 3)
    n = int(cell.max()) + 1
    S = T3.b2(C, H, L, V, cut)
    A = T1.marks(C, O, H, L, V)
    S = {k: S[k] for k in ("大口流入", "異常", "吸収", "ブレイク", "細り高値", "資金の向きがプラス", "判断：買いと買い準備ぜんぶ", "判断：買い（急増＋買い優勢）", "判断：警戒（高値圏の吸収）", "判断：売り")} | {"（比べる用）B24 ▼▼": A["▼▼ 飛びつき"], "（比べる用）B24 ▼": A["▼ 弱い形"]}
    Lm = []
    for h in (20, 60):
        y, w, v = t.y[h]
        Lm += [f"## {nm}・{h}営業日後", "", "| 形 | 割合 | " + " | ".join(p[0] for p in T1.PER) + " | 勝率の差 全期間 | 勝率の差 2023–26 | はっきり |", "|---|---|" + "---|" * 8]
        for k, m in S.items():
            g = m.to_numpy()[ok] & v
            o = v & ~g
            N = np.bincount(cell[o], minlength=n)
            s = g & (N[cell] >= 3)
            ex = lambda z: z - (np.bincount(cell[o], weights=z[o], minlength=n) / np.maximum(N, 1))[cell]  # noqa: B023,E731
            d, e = ex(y), ex(w)
            st = lambda z, a, b: RV.stat(z[c], t.mm[c]) if (c := s & (t.yy >= a) & (t.yy < b)).any() else None  # noqa: B023,E731
            x = [st(d, a, b) for _, a, b in T1.PER]
            f, wr = x[-1], st(e, 2008, 2027)
            good = f and abs(f[0]) >= 3 * f[1] and all(i and np.sign(i[0]) == np.sign(f[0]) for i in x[:-1]) and np.sign(wr[0]) == np.sign(f[0])
            Lm.append(f"| {k} | {g.sum() / v.sum() * 100:.2f}% | " + " | ".join(RV.fm(i) for i in x) + f" | {RV.fm(wr)} | {RV.fm(st(e, 2023, 2027))} | {('**弱い**' if f[0] < 0 else '**強い**') if good else '—'} |")
        Lm.append("")
    return Lm


def main():
    from research_margin4 import dl_all
    R = ["# B2 のサイン：大きさと値動きをそろえた確かめ（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for nm, m, fl, cut in (("米国株", "us", 5e6, 2e7), ("日本株", "jp", 1e8, 1e9)):
        u = pd.read_csv(os.path.join(RV.ROOT, "data", f"universe_{m}.csv"), dtype=str).dropna(subset=["code"]).drop_duplicates("code")
        tk = u["code"] + ".T" if m == "jp" else u["code"].str.replace(".", "-", regex=False)
        R += market(nm, dl_all(sorted(tk)), fl, cut)
        open(os.path.join(RV.OUT, "tover4_summary.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
