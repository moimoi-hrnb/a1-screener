"""その6で残った2つの形の念押し：条件を少しずらす・年ごと・連続した日の重複を除く・翌日の終値で買う。

米国：上昇トレンド（終値＞50日線＞200日線）の押し目（5日で−3%以下）で、50日の「上げた日の出来高÷下げた日の出来高」が1.5以上
日本：出来高の20日平均が120日平均の0.7倍以下（60営業日後が弱い）
「場面だけ」＝出来高の条件を外したもの。差＝同じ場面で似た銘柄（同じ月・その日と20日の騰落率・ふだんの値動き）との差＝出来高の上乗せ
両市場で同じ表を出す（ほかの市場でも同じ向きかを見る）
出力：research/volume7_summary.md
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_rank2 as R2  # noqa: E402
import research_volume as RV  # noqa: E402
from research_margin4 import dl_all  # noqa: E402

PER = [("2008–14", 2008, 2015), ("2015–19", 2015, 2020), ("2020–22", 2020, 2023), ("2023–26", 2023, 2027), ("2008–19", 2008, 2020), ("2020–26", 2020, 2027)]


def run(prices, floor, title):
    C, O, H, L, V = RV.frames(prices)
    P, z = C.shift(1), V.fillna(0)
    r1, r20, r5 = C / P - 1, C / C.shift(20) - 1, C / C.shift(5) - 1
    m50, m200 = C.rolling(50, min_periods=40).mean(), C.rolling(200, min_periods=150).mean()
    ut = (C > m50) & (m50 > m200)

    def ud(n):
        return z.where(C > P, 0).rolling(n).sum() / z.where(C < P, 0).rolling(n).sum().replace(0, np.nan)

    def tr(a, b):
        return V.rolling(a, min_periods=int(a * .6)).mean() / V.rolling(b, min_periods=int(b * .6)).mean()
    u50, pb = ud(50), ut & (r5 <= -.03)
    yes = C.notna()
    base = pb & (u50 >= 1.5)
    first = base & ~(base.shift(1, fill_value=False).astype("int8").rolling(10, min_periods=1).sum() >= 1)
    T = {"押し目だけ（出来高の条件なし）": (yes, pb), "▲ 押し目＋U/D比50日1.5以上": (pb, base), "・最初の日だけ（10日あける）": (pb, first), "・U/D 1.3以上": (pb, pb & (u50 >= 1.3)), "・U/D 1.7以上": (pb, pb & (u50 >= 1.7)), "・U/D 2以上": (pb, pb & (u50 >= 2)),
         "・U/D比40日": (pb, pb & (ud(40) >= 1.5)), "・U/D比60日": (pb, pb & (ud(60) >= 1.5)), "・押し目−2%": (ut & (r5 <= -.02), ut & (r5 <= -.02) & (u50 >= 1.5)), "・押し目−5%": (ut & (r5 <= -.05), ut & (r5 <= -.05) & (u50 >= 1.5)), "（反対）押し目＋U/D比1未満": (pb, pb & (u50 < 1)),
         "細り 20日÷120日 0.7以下": (yes, tr(20, 120) <= .7), "・0.6以下": (yes, tr(20, 120) <= .6), "・0.8以下": (yes, tr(20, 120) <= .8), "・20日÷90日": (yes, tr(20, 90) <= .7), "・30日÷120日": (yes, tr(30, 120) <= .7), "・上昇トレンドの中だけ": (ut, ut & (tr(20, 120) <= .7)), "・上昇トレンド以外": (~ut, ~ut & (tr(20, 120) <= .7))}
    tv = (C * V).rolling(20, min_periods=14).mean()
    sd = r1.rolling(60, min_periods=40).std().shift(1)
    ok = np.array((tv >= floor) & V.notna() & m200.notna() & r1.notna() & sd.notna() & r20.notna() & (C.index.year >= 2008)[:, None])
    q = lambda x, n: np.minimum((x.where(ok).rank(axis=1, pct=True) * n).fillna(0).to_numpy(), n - .001).astype("int64")  # noqa: E731
    yr = C.index.year.to_numpy()
    mon = (yr - 2008) * 12 + C.index.month.to_numpy() - 1
    di, _ = np.nonzero(ok)
    bd = np.searchsorted([-.05, -.02, 0, .02, .05, .10, .20], r1.to_numpy()[ok], side="right")
    cell = ((mon[di] * 8 + bd) * 5 + q(r20, 5)[ok]) * 3 + q(sd, 3)[ok]
    nc, yy, mm = int(cell.max()) + 1, yr[di], mon[di]
    TT = {k: (a.to_numpy()[ok], b.to_numpy()[ok]) for k, (a, b) in T.items()}
    Lm = [f"## {title}", ""]
    for h in (20, 60):
        fx = C.shift(-h)
        Z = {"寄": fx / O.shift(-1).where(lambda x: x > 0) - 1, "終": fx / C.shift(-1) - 1}
        Z = {k: (x.clip(-.9, 3) * 100).to_numpy("float64")[ok] for k, x in Z.items()}
        v = np.isfinite(Z["寄"]) & np.isfinite(Z["終"])
        nd = np.maximum(np.bincount(di[v], minlength=len(C)), 1)
        dm = lambda u: np.where(v, u - (np.bincount(di[v], weights=u[v], minlength=len(C)) / nd)[di], 0)  # noqa: E731
        y, g, w = dm(Z["寄"]), dm(Z["終"]), dm((Z["寄"] > 0) * 100.0)
        Lm += [f"### {h}営業日後", "", "| 形 | 回数 | " + " | ".join("差 " + p[0] for p in PER) + " | 翌終で買う 2020–26 | 全銘柄との差 2008–19 | 全銘柄との差 2020–26 | 勝率の差 2008–19 | 勝率の差 2020–26 | プラスの年 |", "|---|---|" + "---|" * (len(PER) + 6)]
        for k, (cx, sm) in TT.items():
            ix = np.nonzero(cx & v)[0]
            c, s, ys, ms = cell[ix], sm[ix], yy[ix], mm[ix]
            N = np.bincount(c, minlength=nc) - np.bincount(c[s], minlength=nc)
            ok2 = s & (N[c] >= 5)

            def ex(a):
                return a[ix] - ((np.bincount(c, weights=a[ix], minlength=nc) - np.bincount(c[s], weights=a[ix][s], minlength=nc)) / np.maximum(N, 1))[c]
            d, e = ex(y), ex(g)
            m = lambda a, s_, lo, hi: RV.stat(a[s_ & (ys >= lo) & (ys < hi)], ms[s_ & (ys >= lo) & (ys < hi)])  # noqa: E731
            mk = y[ix]
            ya = [mk[s & (ys == t)].mean() for t in range(2008, 2027) if (s & (ys == t)).sum() >= 50]
            same = cx.all() and k.startswith("押し目だけ")
            Lm.append(f"| {k} | {int(s.sum()):,} | " + " | ".join("—" if same else RV.fm(m(d, ok2, lo, hi)) for _, lo, hi in PER) + f" | {'—' if same else RV.fm(m(e, ok2, 2020, 2027))} | {RV.fm(m(mk, s, 2008, 2020))} | {RV.fm(m(mk, s, 2020, 2027))} | {RV.fm(m(w[ix], s, 2008, 2020))} | {RV.fm(m(w[ix], s, 2020, 2027))} | {sum(t > 0 for t in ya)}/{len(ya)} |")
        Lm.append("")
    return Lm


def main():
    Lm = ["# 残った2つの形の念押し（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for nm, f, col, fl in (("日本株", "jp", lambda c: f"{c}.T", 1e8), ("米国株", "us", lambda c: c.replace(".", "-"), 5e6)):
        u = pd.read_csv(os.path.join(R2.ROOT, "data", f"universe_{f}.csv"), dtype=str)
        Lm += run(dl_all(sorted({col(c) for c in u["code"].dropna()})), fl, nm)
    open(os.path.join(R2.OUT, "volume7_summary.md"), "w", encoding="utf-8").write("\n".join(Lm) + "\n")
    print("\n".join(Lm))


if __name__ == "__main__":
    main()
