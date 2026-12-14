"""v139 検証：サイトの色分けの段階が、A1 の合図の成績と合っているか（日本株、合図 2000〜2026：research/rank_trades.json）。
(1) 業種の強さ（3か月の騰落率の中央値の、全業種での順位＝サイトの secR3 と同じ作り方）を10段階に分けた成績
(2) 移動平均乖離率（21日、daisuke_gewinn の Moving average deviation rate と同じ：乖離率の42日の平均±2σの帯）：
    合図の日に帯の上に出ている／中／下に出ている、で成績を比べる（サイトの乖離率の段の背景の赤・緑）
成績：1回の損益の「同じ月の合図の平均との差」（％）と、対数平均（％、複利で効く値）、回数。期間 2000–26／2008–19／2020–26／2023–26
出力：research/grade_summary.md"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cloud as RC  # noqa: E402
import research_rank2 as R2  # noqa: E402

ROOT = R2.ROOT
OUT = R2.OUT
PER = [("2000–26", 2000, 2027), ("2008–19", 2008, 2020), ("2020–26", 2020, 2027), ("2023–26", 2023, 2027)]


def table(df, key, labels, title, note=""):
    lr = np.log1p(df["ret"].clip(-0.99, None))
    L = [f"## {title}", "", note, "", "| 区分 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
    for b in labels:
        cells = []
        for _, a, z in PER:
            m = (df[key] == b) & (df["y"] >= a) & (df["y"] < z)
            n = int(m.sum())
            if n < 30:
                cells.append(f"—（{n}回）")
                continue
            yd = df.loc[m, "yd"] * 100
            cells.append(f"{yd.mean():+.2f}±{yd.std() / np.sqrt(n):.2f}／{lr[m].mean() * 100:+.1f}／{n}")
        L.append(f"| {b} | " + " | ".join(cells) + " |")
    return L + [""]


def main():
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    sec = {f"{c}.T": s for c, s in zip(uni["code"], uni["sector"].fillna(""))}
    tick = sorted(set(sec) | set(df["tic"]))
    prices = RC.dl(tick)
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    C = C[C.index >= pd.Timestamp("1999-06-01")].astype("float32")
    print("prices", C.shape, flush=True)
    # (1) 業種の強さ（サイトと同じ：63日の騰落率の業種中央値の順位）
    cols = [c for c in C.columns if sec.get(c)]
    g = pd.Series({c: sec[c] for c in cols})
    r63 = C[cols] / C[cols].shift(63) - 1
    med = r63.T.groupby(g).median().T
    cnt = C[cols].notna().T.groupby(g).sum().T
    RS = med.where(cnt >= 5).rank(axis=1, pct=True)
    pos = C.index.get_indexer(pd.to_datetime(df["date"]))
    gi = RS.columns.get_indexer([sec.get(t, "") for t in df["tic"]])
    v = np.full(len(df), np.nan)
    ok = (pos >= 0) & (gi >= 0)
    v[ok] = RS.to_numpy()[pos[ok], gi[ok]]
    df["rs3"] = v
    labs = [f"上位{100 - a - 10}〜{100 - a}%" for a in range(0, 100, 10)]   # 順位 0〜0.1（いちばん弱い）＝上位90〜100%
    df["rsb"] = pd.cut(df["rs3"], np.linspace(0, 1.0000001, 11), right=False, labels=labs)
    order = [f"上位{100 - a - 10}〜{100 - a}%" for a in range(90, -10, -10)]
    L = ["# 色分けの段階の検証（自動生成）", "", f"日本株の A1 の合図 {len(df)} 回（2000〜2026）。値＝同じ月の合図の平均との差（％）±標準誤差／対数平均（％）／回数。", ""]
    L += table(df, "rsb", order, "(1) 業種の強さ（3か月）の10段階",
               "サイトの業種の列の色と、絞り込み「強い業種」（上位40%）の根拠。上位0〜10%が最も強い業種。")
    # (2) 乖離率の帯（21日線からの乖離率、その42日の平均±2σ）
    d = (C / C.rolling(21, min_periods=21).mean() - 1) * 100
    mu = d.rolling(42, min_periods=42).mean()
    sd = d.rolling(42, min_periods=42).std()
    up, dn = mu + 2 * sd, mu - 2 * sd
    ci = C.columns.get_indexer(df["tic"])
    ok = (pos >= 0) & (ci >= 0)

    def pick(X):
        a = np.full(len(df), np.nan)
        a[ok] = X.to_numpy()[pos[ok], ci[ok]]
        return a
    dv, uv, lv = pick(d), pick(up), pick(dn)
    df["mdb"] = np.where(np.isnan(dv) | np.isnan(uv), "値なし", np.where(dv > uv, "帯の上（+2σ超え）", np.where(dv < lv, "帯の下（−2σ割れ）", "帯の中")))
    # 直近5日に帯の上に出たか
    above = (d > up).astype("float32").rolling(5, min_periods=1).max()
    a5 = pick(above)
    df["md5"] = np.where(np.isnan(a5), "値なし", np.where(a5 > 0, "直近5日に+2σ超えあり", "直近5日に+2σ超えなし"))
    L += table(df, "mdb", ["帯の上（+2σ超え）", "帯の中", "帯の下（−2σ割れ）"], "(2) 合図の日の移動平均乖離率（21日）の帯",
               "サイトの乖離率の段で背景を赤（上）・緑（下）に塗っている状態。")
    L += table(df, "md5", ["直近5日に+2σ超えあり", "直近5日に+2σ超えなし"], "(2b) 合図の前5日に+2σを超えたか", "")
    open(os.path.join(OUT, "grade_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
