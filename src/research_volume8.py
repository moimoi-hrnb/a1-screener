"""B24 の注意の範囲を決めるための確かめ：買う人の立場（翌日の寄りで買う）で、注意が出ている日と出ていない日の成績。

全銘柄との差＝同じ日の全銘柄の平均との差（％±標準誤差）。そのまま＝引かない平均と勝率
場面＝すべて／上昇トレンドで20日高値（スイングで買いやすい所）／A1 の合図の日（A1 の売買手順の成績、同じ月の合図の平均との差）
対象は日本株だけ（注意は日本株の日足だけに出すため）
出力：research/volume8_summary.md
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

PER = [("2008–14", 2008, 2015), ("2015–19", 2015, 2020), ("2020–22", 2020, 2023), ("2023–26", 2023, 2027), ("全期間", 2008, 2027)]


def main():
    df = R2.RK.prep(json.load(open(os.path.join(R2.OUT, "rank_trades.json")))["jp"])
    df = df[df["date"] >= "2008-01-01"].reset_index(drop=True)
    u = pd.read_csv(os.path.join(R2.ROOT, "data", "universe_jp.csv"), dtype=str)
    C, O, H, L, V = RV.frames(dl_all(sorted({f"{c}.T" for c in u["code"].dropna()} | set(df["tic"]))))
    r = V / V.rolling(50, min_periods=30).mean()
    P = C.shift(1)
    rg = H > L
    cr = (C - L) / (H - L).where(rg)
    m50, m200 = C.rolling(50, min_periods=40).mean(), C.rolling(200, min_periods=150).mean()
    up, dn, sg = C > P, C < P, r >= 3
    a = (up & sg & rg & (cr < .65)) | (dn & sg)
    b = up & sg & ~(rg & (cr < .65))
    big = C / P - 1 >= .10
    thin = V.rolling(20, min_periods=12).mean() / V.rolling(120, min_periods=72).mean() <= .7
    dry = r <= .2
    rec = lambda m, n: m.astype("int8").rolling(n, min_periods=1).sum() >= 1  # noqa: E731
    S = {"A ▼いまの版（高値で引けない急増・下げの急増）": a, "B 急増して高値引け（いまは●）": b, "└ B のうち10%以上の上げ": b & big, "└ B のうち10%未満の上げ": b & ~big, "A か B（3倍以上の日ぜんぶ）": a | b,
         "C 長い細り（20日÷120日が0.7以下）": thin, "D 極端に少ない日": dry, "A・B・C・D のどれか": a | b | thin | dry, "A・C・D のどれか": a | thin | dry, "注意なし（A〜D のどれでもない）": ~(a | b | thin | dry), "直前5日に A か B": rec((a | b).shift(1, fill_value=False), 5)}
    ok = np.array(((C * V).rolling(20, min_periods=14).mean() >= 1e8) & V.notna() & m200.notna() & P.notna() & (C.index.year >= 2008)[:, None])
    yr = C.index.year.to_numpy()
    mon = (yr - 2008) * 12 + C.index.month.to_numpy() - 1
    di, _ = np.nonzero(ok)
    yy, mm = yr[di], mon[di]
    X = {"すべての日": np.ones(len(di), bool), "上昇トレンドの20日高値": ((C >= C.rolling(20).max()) & (C > m50) & (m50 > m200)).to_numpy()[ok]}
    Lm = ["# 注意の範囲を決める確かめ（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    ent = O.shift(-1).where(lambda x: x > 0)
    for h in (20, 60):
        f = ((C.shift(-h) / ent - 1).clip(-.9, 3) * 100).to_numpy("float64")[ok]
        v = np.isfinite(f)
        nd = np.maximum(np.bincount(di[v], minlength=len(C)), 1)
        dm = lambda z: np.where(v, z - (np.bincount(di[v], weights=z[v], minlength=len(C)) / nd)[di], 0)  # noqa: E731
        y, w = dm(f), dm((f > 0) * 100.0)
        for xk, xm in X.items():
            Lm += [f"## {xk}・{h}営業日後（全銘柄との差）", "", "| 形 | 割合 | " + " | ".join(p[0] for p in PER) + " | 勝率の差 全期間 | 勝率の差 2023–26 | そのまま 全期間 | そのまま 2023–26 |", "|---|---|" + "---|" * (len(PER) + 4)]
            for k, m in {"（この場面ぜんぶ）": C.notna(), **S}.items():
                s = m.to_numpy()[ok] & xm & v
                st = lambda z, lo, hi: RV.stat(z[s & (yy >= lo) & (yy < hi)], mm[s & (yy >= lo) & (yy < hi)])  # noqa: E731
                rw = lambda lo: f"{f[s & (yy >= lo)].mean():+.2f}%・{(f[s & (yy >= lo)] > 0).mean() * 100:.1f}%" if (s & (yy >= lo)).any() else "—"  # noqa: E731
                Lm.append(f"| {k} | {s.sum() / (xm & v).sum() * 100:.1f}% | " + " | ".join(RV.fm(st(y, lo, hi)) for _, lo, hi in PER) + f" | {RV.fm(st(w, 2008, 2027))} | {RV.fm(st(w, 2023, 2027))} | {rw(2008)} | {rw(2023)} |")
            Lm.append("")
    pos = C.index.searchsorted(pd.to_datetime(df["date"]), side="right") - 1
    ci = {c: i for i, c in enumerate(C.columns)}
    j = np.array([ci.get(t, -1) for t in df["tic"]])
    good = (pos >= 260) & (j >= 0)
    yd, y_ = df["yd"].astype(float) * 100, df["date"].str[:4].astype(int)
    Lm += ["## A1 の合図の日（あり − なし）", "", "| 形 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
    for k, m in S.items():
        z = np.zeros(len(df), bool)
        z[good] = m.to_numpy()[pos[good], j[good]]
        c = []
        for _, lo, hi in PER:
            g = ((y_ >= lo) & (y_ < hi)).to_numpy() & good & yd.notna().to_numpy()
            c.append(cdiff(yd[g], pd.Series(z[g], index=yd[g].index), df["mon"]))
        Lm.append(f"| {k} | " + " | ".join("—" if not e else f"{e['m']:+.1f}±{e['se']:.1f}（{e['n']}）" for e in c) + " |")
    open(os.path.join(R2.OUT, "volume8_summary.md"), "w", encoding="utf-8").write("\n".join(Lm) + "\n")
    print("\n".join(Lm))


if __name__ == "__main__":
    main()
