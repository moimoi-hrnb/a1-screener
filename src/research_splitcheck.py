"""信用の判定（売り残・買い残÷1日平均の出来高）の検証に、株式分割による後知恵が混ざっていないかの確かめ。

- Yahoo の過去の出来高は分割後の株数に直されているが、信用残（J-Quants・JPX）は当時の株数のまま。
  あとで分割した銘柄（たいてい大きく上がった銘柄）は、分割前の信用残が実際より軽く見える（＝追い風に入りやすい）。
- 出来高を当時の株数に戻して判定をやり直し、直す前と比べる。
  出力：research/purpose_split.md（集計した数字だけ）
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_purpose as P  # noqa: E402

PER = [("2017–26", 2017, 2100), ("2017–19", 2017, 2019), ("2020–22", 2020, 2022), ("2023–26", 2023, 2026)]
NM = {0.: "ふつう", 1.: "追い風", 2.: "売り残多め・なし", 3.: "避ける"}


def splits(tics):
    fn = os.path.join(P.CACHE, "jp_splits.pkl")
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    import yfinance as yf
    out, got = {}, set()
    for rep in range(3):
        todo = [t for t in tics if t not in got]
        for i in range(0, len(todo), 80):
            ch = todo[i:i + 80]
            try:
                raw = yf.download(ch, start="2016-06-01", interval="1d", auto_adjust=False, actions=True, group_by="ticker", threads=True, progress=False)
            except Exception as e:  # noqa: BLE001
                print(e, file=sys.stderr)
                continue
            for t in ch:
                try:
                    q = raw[t]
                    if not q["Close"].notna().any():
                        continue
                    s = q["Stock Splits"].dropna()
                except KeyError:
                    continue
                got.add(t)
                s = s[s > 0]
                s = s[s != 1]
                if len(s):
                    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
                    out[t] = s
            time.sleep(1)
    print("splits", len(got), "of", len(tics), "with split", len(out), flush=True)
    pickle.dump((out, got), open(fn, "wb"))
    return out, got


def verdict(sd, bd, ok):
    v = np.select([(sd >= 1) | (bd >= 5), (sd > 0) & (sd < .1) & (bd < 1), (sd >= .3) | (sd == 0)], [3., 1., 2.], 0.)
    return np.where(ok, v, np.nan)


def add(q, tics, S, B, SP):
    """q（tic・date・av＝分割後の1日平均の出来高）に、直す前 c0・直したあと c1 を付ける"""
    ti = q["tic"].to_numpy().astype(int)
    ci = S.columns.get_indexer([t[:-2] for t in tics])[ti]
    ri = S.index.searchsorted(q["date"] - pd.Timedelta(days=5), side="right") - 1
    ok = (ci >= 0) & (ri >= 0) & (q["date"] >= "2017-01-20").to_numpy()
    s, b = np.where(ok, S.to_numpy(float)[ri, ci], np.nan), np.where(ok, B.to_numpy(float)[ri, ci], np.nan)
    # 信用残の申込日の株数にそろえる：その日より後の分割をかける
    day = S.index.to_numpy()[np.maximum(ri, 0)]
    F = np.ones(len(q))
    for i, t in enumerate(tics):
        if t in SP:
            m = np.where(ti == i)[0]
            for d, r in SP[t].items():
                F[m[day[m] < np.datetime64(d)]] *= float(r)
    av = q["av"].to_numpy()
    good = ok & ~np.isnan(s) & ~np.isnan(b) & (s + b > 0) & (av > 0)
    with np.errstate(all="ignore"):
        q["c0"], q["c1"] = verdict(s / av, b / av, good), verdict(s * F / av, b * F / av, good)
    q["F"] = F
    with np.errstate(all="ignore"):   # 当時の株数にそろえた 売残・買残（1日平均の出来高の何日分か）
        q["sd"], q["bd"] = np.where(good, s * F / av, np.nan), np.where(good, b * F / av, np.nan)
    return q


def table(d, y, lag, L, title):
    d = d[d[y].notna() & d["c1"].notna()].copy()
    a, b = np.nanpercentile(d[y], [.1, 99.7])
    d[y] = d[y].clip(a, b)
    d["x"] = d[y] - d.groupby("date")[y].transform("mean")
    L += [f"### {title}", "", "平均・勝率（同じ日の全体との差±標準誤差）", "", "| 判定 | " + " | ".join(p[0] for p in PER) + " | 数 |", "|---|" + "---|" * 5]
    rows = [(f"{w} {NM[v]}", d[c] == v) for v in (1., 3., 2., 0.) for c, w in (("c0", "直す前"), ("c1", "直したあと"))]
    rows += [("直す前だけ追い風（直すと外れた）", (d["c0"] == 1) & (d["c1"] != 1)), ("あとで分割した銘柄すべて", d["F"] > 1)]
    for n, m in rows:
        r = []
        for _, p, q in PER:
            z = d[m & d["y"].between(p, q)]
            s = P.stat(z, "x", lag)
            r.append("—" if s is None else f"{z[y].mean():+.2f}・{(z[y] > 0).mean() * 100:.0f}%（{s[0]:+.2f}±{s[1]:.2f}）")
        L.append(f"| {n} | " + " | ".join(r) + f" | {int(m.sum())} |")
    L.append("")


def main():
    from research_margin3 import load
    r = P.build("jp")
    tics = r["tics"]
    SP, got = splits(tics)
    S, B = load()
    L = ["# 信用の判定と株式分割（自動生成）", "", __doc__ or "", "", f"分割を調べられた銘柄 {len(got)}／{len(tics)}、期間中に分割・併合があった銘柄 {len(SP)}", ""]
    # 信用残が当時の株数のままか：分割の前後の週で買い残が何倍になったか
    rt = []
    for t, s in SP.items():
        if t[:-2] not in B.columns:
            continue
        b = B[t[:-2]]
        for d, k in s.items():
            i = b.index.searchsorted(d)
            if 2 <= i < len(b) - 2 and k >= 2 and b.iloc[i - 2] > 0 and b.iloc[i + 1] > 0:
                rt.append((b.iloc[i + 1] / b.iloc[i - 2]) / k)
    rt = np.array(rt)
    L += [f"2分割以上の{len(rt)}回で、分割の前後の買い残の倍率÷分割の比率：中央値 {np.median(rt):.2f}（1に近ければ、信用残は当時の株数のまま）", ""]
    M = r["M"]
    M = M[M["y"] >= 2017].copy()
    M["av"] = M["tv"] * 1e8 / M["close"]
    M = add(M.reset_index(drop=True), tics, S, B, SP)
    for y, t, lag in (("f60", "60営業日後まで持つ（毎月末、売買代金1億円以上の全銘柄）", 3), ("f120", "120営業日後まで持つ", 6), ("f250", "250営業日後まで持つ", 12)):
        table(M, y, lag, L, t)
    # A1 の合図（今の売り方）
    g = pd.DataFrame(json.load(open(os.path.join(P.OUT, "rank_trades.json")))["jp"])
    e = pd.DataFrame(json.load(open(os.path.join(P.OUT, "ext_trades.json")))["jp"])
    print(list(e.columns), flush=True)
    id_ = {t: float(i) for i, t in enumerate(tics)}
    g = g[g["tic"].isin(id_) & (g["date"] >= "2017-01-20") & ~((g["mcap"] < 1000) & ~g["star"].fillna(False).astype(bool))].copy()
    from research_margin4 import dl_all
    pr = dl_all(sorted(set(g["tic"])))
    av = {}
    for t, p in pr.items():
        if p is not None and len(p):
            v = p["volume"].astype(float).rolling(20, min_periods=15).mean()
            for d, x in v.items():
                av[(t, str(pd.Timestamp(d).date()))] = x
    g["av"] = [av.get((t, d), np.nan) for t, d in zip(g["tic"], g["date"])]
    g["tic"], g["date"] = g["tic"].map(id_), pd.to_datetime(g["date"])
    g["y"], g["r"] = g["date"].dt.year, g["ret"] * 100
    g = add(g.reset_index(drop=True), tics, S, B, SP)
    table(g, "r", 5, L, "A1 の買う候補（今の売り方）")
    with open(os.path.join(P.OUT, "purpose_split.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
