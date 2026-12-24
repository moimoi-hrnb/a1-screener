"""出来高で「買ってよい日」を見つけられるかの総当たり（選ぶ期間と確かめる期間を分ける）。

出来高の特徴32種類 × 値動きの場面8種類。2008〜19年だけで選び、2020〜26年は選んだものの答え合わせだけに使う。
比べ方：同じ場面の中で、同じ月・同じくらいのその日の騰落率（8区分）・直前20日の騰落率（5区分）・ふだんの値動き（3区分）が同じで、その特徴が無い銘柄との差。先に同じ日の全銘柄の平均を引く
  → 出来高そのものの上乗せ。「買った人の成績」＝同じ日の全銘柄の平均との差（そのまま）
選ぶ基準（2008〜19年）：20日か60日で |差÷標準誤差|≥4、2008–14 と 2015–19 の向きが同じ
合格（2020〜26年）：同じ日数で、向きが同じ・|差÷標準誤差|≥2・2020–22 と 2023–26 の向きも同じ
A1 の合図の中でも同じ特徴を調べる（選ぶ基準は 2.5、合格は 2）
注意：上場廃止の銘柄はほぼ入っていない
出力：research/volume6_summary.md
"""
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

PER = {"選": (2008, 2020), "a": (2008, 2015), "b": (2015, 2020), "確": (2020, 2027), "c": (2020, 2023), "d": (2023, 2027)}


def feats(C, O, H, L, V):
    P, z = C.shift(1), V.fillna(0)
    r1 = C / P - 1
    up, dn = C > P, C < P
    a5, a20, a50, a120 = (V.rolling(n, min_periods=int(n * .6)).mean() for n in (5, 20, 50, 120))
    r = V / a50
    rg = H > L
    cr = (C - L) / (H - L).where(rg)

    def cnt(m, n):
        return m.astype("int8").shift(1, fill_value=0).rolling(n, min_periods=1).sum()

    def pp(u, d):
        m = z.where(d, 0).rolling(10, min_periods=10).max().shift(1)
        return u & (V > m) & (m > 0)
    b, s = pp(up, dn), pp(dn, up)
    wn = (up & (r >= 3) & rg & (cr < .65)) | (dn & (r >= 3))
    sg = r >= 3
    ud = z.where(up, 0).rolling(20).sum() / z.where(dn, 0).rolling(20).sum().replace(0, np.nan)
    ud50 = z.where(up, 0).rolling(50).sum() / z.where(dn, 0).rolling(50).sum().replace(0, np.nan)
    cmf = ((2 * cr.fillna(.5) - 1) * z).rolling(20).sum() / z.rolling(20).sum().replace(0, np.nan)
    obv = (np.sign(r1.fillna(0)) * z).cumsum()
    oh = obv >= obv.rolling(60, min_periods=60).max()
    ph = C >= C.rolling(60, min_periods=60).max()
    vw = (C * z).rolling(50).sum() / z.rolling(50).sum().replace(0, np.nan)
    sd = r.rolling(50, min_periods=30).std()
    t = a20 / a120
    F = {"今日の出来高 平均の半分以下": r <= .5, "今日 0.5〜0.8倍": (r > .5) & (r <= .8), "今日 1.5〜3倍・上げ": up & (r >= 1.5) & (r < 3), "今日 1.5倍以上・上げ・高値引け": up & (r >= 1.5) & (cr >= .65),
         "今日 3倍以上・上げ・高値引け": up & (r >= 3) & (cr >= .65), "▼（B24）": wn, "青（PP）": b, "紫": s, "青が21日に4回以上": cnt(b, 21) >= 4, "紫が21日に0回": cnt(s, 21) == 0, "紫が21日に3回以上": cnt(s, 21) >= 3,
         "5日平均が50日平均の0.6倍以下（枯れ）": a5 / a50 <= .6, "5日平均が50日平均の1.5倍以上": a5 / a50 >= 1.5, "20日平均が120日平均の0.7倍以下": t <= .7, "20日平均が120日平均の1.3倍以上": t >= 1.3, "20日平均が120日平均の1.8倍以上": t >= 1.8,
         "U/D比20日 1.5以上": ud >= 1.5, "U/D比20日 0.67以下": ud <= .67, "U/D比50日 1.5以上": ud50 >= 1.5, "U/D比50日 0.67以下": ud50 <= .67, "CMF 0.15以上": cmf >= .15, "CMF −0.15以下": cmf <= -.15,
         "OBV が60日高値・株価はまだ": oh & ~ph, "株価が60日高値・OBV はまだ": ph & ~oh, "50日VWAP の0〜3%上": (C / vw >= 1) & (C / vw <= 1.03), "50日VWAP の15%以上上": C / vw >= 1.15,
         "出来高が安定（ばらつき小）": sd <= .35, "出来高が荒い（ばらつき大）": sd >= 1.2, "急増が60日間なし": cnt(sg, 60) == 0, "急増から5日以内": cnt(sg, 5) >= 1, "▼が20日以内": cnt(wn, 20) >= 1, "枯れの後に1.5倍以上の上げ": up & (r >= 1.5) & ((a5 / a50).shift(1) <= .6)}
    m25, m50, m200 = C.rolling(25).mean(), C.rolling(50, min_periods=40).mean(), C.rolling(200, min_periods=150).mean()
    ut = (C > m50) & (m50 > m200)
    r20 = C / C.shift(20) - 1
    hh, ll = H.rolling(20).max(), L.rolling(20).min()
    X = {"すべて": C.notna(), "上昇トレンド": ut, "1年高値": C >= C.rolling(250, min_periods=200).max(), "20日高値": (C >= C.rolling(20).max()) & ut, "上昇トレンドの押し目（5日で−3%以下）": ut & (C / C.shift(5) - 1 <= -.03),
         "もみ合い（20日の幅12%以内・上昇トレンド）": ut & (hh / ll - 1 <= .12), "25日線の0〜3%上・上昇トレンド": ut & (C / m25 >= 1) & (C / m25 <= 1.03), "急落の後（20日で−15%以下）": r20 <= -.15}
    return F, X, r1, r20, m200


def scan(prices, floor, title, df):
    C, O, H, L, V = RV.frames(prices)
    F, X, r1, r20, m200 = feats(C, O, H, L, V)
    tv = (C * V).rolling(20, min_periods=14).mean()
    sd = r1.rolling(60, min_periods=40).std().shift(1)
    ok = np.array((tv >= floor) & V.notna() & m200.notna() & r1.notna() & sd.notna() & r20.notna() & (C.index.year >= 2008)[:, None])

    def q(x, n):
        return np.minimum((x.where(ok).rank(axis=1, pct=True) * n).fillna(0).to_numpy(), n - .001).astype("int64")
    yr = C.index.year.to_numpy()
    mon = (yr - 2008) * 12 + C.index.month.to_numpy() - 1
    di, _ = np.nonzero(ok)
    bd = np.searchsorted([-.05, -.02, 0, .02, .05, .10, .20], r1.to_numpy()[ok], side="right")
    cell = ((mon[di] * 8 + bd) * 5 + q(r20, 5)[ok]) * 3 + q(sd, 3)[ok]
    nc = int(cell.max()) + 1
    yy, mm = yr[di], mon[di]
    Ff = {k: m.to_numpy()[ok] for k, m in F.items()}
    Xf = {k: m.to_numpy()[ok] for k, m in X.items()}
    ent = O.shift(-1).where(lambda x: x > 0)
    Y = {}
    for h in (20, 60):
        f = ((C.shift(-h) / ent - 1).clip(-.9, 3) * 100).to_numpy("float64")[ok]
        v = np.isfinite(f)
        nd = np.maximum(np.bincount(di[v], minlength=len(C)), 1)
        w = (f > 0) * 100.0
        dm = lambda u: np.where(v, u - (np.bincount(di[v], weights=u[v], minlength=len(C)) / nd)[di], 0)  # noqa: E731
        Y[h] = v, dm(f), dm(w)
    print(title, C.shape, len(di), flush=True)
    res = []
    for xk, xm in Xf.items():
        for h, (v, y, w) in Y.items():
            base = xm & v
            ix = np.nonzero(base)[0]
            c, yb, wb, ys, ms = cell[ix], y[ix], w[ix], yy[ix], mm[ix]
            N, T = np.bincount(c, minlength=nc), np.bincount(c, weights=yb, minlength=nc)
            for fk, fm in Ff.items():
                s = fm[ix]
                if s.sum() < 3000 or s.mean() > .9:
                    continue
                ns = N - np.bincount(c[s], minlength=nc)
                g = s & (ns[c] >= 5)
                d = yb - ((T - np.bincount(c[s], weights=yb[s], minlength=nc)) / np.maximum(ns, 1))[c]
                st = {p: RV.stat(d[g & (ys >= a) & (ys < z)], ms[g & (ys >= a) & (ys < z)]) for p, (a, z) in PER.items()}
                rw = {p: RV.stat(yb[s & (ys >= a) & (ys < z)], ms[s & (ys >= a) & (ys < z)]) for p, (a, z) in PER.items()}
                wr = {p: wb[s & (ys >= a) & (ys < z)].mean() if (s & (ys >= a) & (ys < z)).any() else np.nan for p, (a, z) in PER.items()}
                res.append((xk, fk, h, st, rw, wr))
    t = lambda s: 0 if s is None else s[0] / s[1]  # noqa: E731
    sgn = lambda *a: all(x is not None for x in a) and len({np.sign(x[0]) for x in a}) == 1  # noqa: E731
    Lm = [f"## {title}（{C.shape[1]:,}銘柄、{len(res)}通り）", ""]
    for nm, ky in (("出来高そのものの上乗せ（似た銘柄との差）で選んだもの", 3), ("買った人の成績（同じ日の全銘柄との差）で選んだもの", 4)):
        sel = [x for x in res if abs(t(x[ky]["選"])) >= 4 and sgn(x[ky]["a"], x[ky]["b"])]
        win = [x for x in sel if sgn(x[ky]["選"], x[ky]["c"], x[ky]["d"]) and abs(t(x[ky]["確"])) >= 2]
        good = [x for x in sel if x[ky]["選"][0] > 0]
        Lm += [f"### {nm}", "", f"2008〜19年で選ばれたもの {len(sel)}（良い {len(good)}・悪い {len(sel) - len(good)}）→ 2020〜26年でも合格 {len(win)}（良い {sum(x[ky]['選'][0] > 0 for x in win)}）", "",
               "| 場面 | 出来高の特徴 | 日数 | 差 2008–19 | 差 2020–22 | 差 2023–26 | 全銘柄との差 2008–19 | 全銘柄との差 2020–26 | 勝率の差 2020–26 | 合格 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for x in sorted(sel, key=lambda x: -(x[ky]["確"][0] if x[ky]["確"] else -99)):
            if x not in win and x[ky]["選"][0] < 0:
                continue
            Lm.append(f"| {x[0]} | {x[1]} | {x[2]} | {RV.fm(x[3]['選'])} | {RV.fm(x[3]['c'])} | {RV.fm(x[3]['d'])} | {RV.fm(x[4]['選'])} | {RV.fm(x[4]['確'])} | {x[5]['確']:+.1f} | {'○' if x in win else '×'} |")
        Lm.append("")
    if df is not None:
        pos = C.index.searchsorted(pd.to_datetime(df["date"]), side="right") - 1
        ci = {c: i for i, c in enumerate(C.columns)}
        j = np.array([ci.get(t_, -1) for t_ in df["tic"]])
        good = (pos >= 260) & (j >= 0)
        y, yr_ = df["yd"].astype(float) * 100, df["date"].str[:4].astype(int)
        Lm += ["### A1 の合図の中で（あり − なし、％±標準誤差（回数））", "", "| 出来高の特徴（合図の日） | " + " | ".join(("2008–14", "2015–19", "2020–22", "2023–26", "2008–19", "2020–26")) + " | 結果 |", "|---|---|---|---|---|---|---|---|"]
        for k, m in F.items():
            v = np.zeros(len(df), bool)
            v[good] = m.to_numpy()[pos[good], j[good]]
            o = {}
            for p, (a, z) in PER.items():
                g = ((yr_ >= a) & (yr_ < z)).to_numpy() & good & y.notna().to_numpy()
                o[p] = cdiff(y[g], pd.Series(v[g], index=y[g].index), df["mon"])
            if not o["選"] or not o["確"]:
                continue
            tt = lambda e: e["m"] / e["se"] if e and e["se"] else 0  # noqa: E731
            sm = lambda *a: all(a) and len({np.sign(e["m"]) for e in a}) == 1  # noqa: E731
            pick = abs(tt(o["選"])) >= 2.5 and sm(o["a"], o["b"])
            ps = pick and sm(o["選"], o["c"], o["d"]) and abs(tt(o["確"])) >= 2
            Lm.append(f"| {k} | " + " | ".join("—" if not o[p] else f"{o[p]['m']:+.1f}±{o[p]['se']:.1f}（{o[p]['n']}）" for p in ("a", "b", "c", "d", "選", "確")) + f" | {('**合格・' + ('良い' if o['選']['m'] > 0 else '悪い') + '**') if ps else '選ばれたが不合格' if pick else '—'} |")
        Lm.append("")
    return Lm


def main():
    Lm = ["# 出来高で「買ってよい日」を見つけられるか（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    tr = json.load(open(os.path.join(R2.OUT, "rank_trades.json")))
    for nm, f, col, fl in (("日本株", "jp", lambda c: f"{c}.T", 1e8), ("米国株", "us", lambda c: c.replace(".", "-"), 5e6)):
        df = R2.RK.prep(tr[f]) if f in tr else None
        if df is not None:
            df = df[df["date"] >= "2008-01-01"].reset_index(drop=True)
        u = pd.read_csv(os.path.join(R2.ROOT, "data", f"universe_{f}.csv"), dtype=str)
        Lm += scan(dl_all(sorted({col(c) for c in u["code"].dropna()} | (set(df["tic"]) if df is not None else set()))), fl, nm, df)
    open(os.path.join(R2.OUT, "volume6_summary.md"), "w", encoding="utf-8").write("\n".join(Lm) + "\n")
    print("\n".join(Lm))


if __name__ == "__main__":
    main()
