"""v134：日証金の融資残・貸株残の動きで、JPX の信用残（株探と同じ、買残・売残）の「実際の数字が無い日」をどれだけ正確に埋められるかの検証。
JPX の実際の数字の日を1つずつ隠し、その前後の実際の数字の日の「JPX÷日証金」の比率を直線でつないで日証金に掛けた推定と比べる（サイトの点線と同じ作り方）。
比べる相手：日証金を使わず、前後の実際の数字を直線でつないだだけの推定。
データ：data/margin_hist_jp.json（インターネットアーカイブに残っている JPX の過去のファイル）＋ data/margin_jp.json（毎営業日ためている分）、
build/taisyaku/{code}.csv（日証金。Actions のキャッシュ）。出力：research/mest_eval.md（数字だけ。生データは書かない）"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TS = os.path.join(ROOT, "build", "taisyaku")


def load_jpx():
    days = {}
    for fn in ("margin_hist_jp.json", "margin_jp.json"):
        p = os.path.join(ROOT, "data", fn)
        if os.path.exists(p):
            days.update(json.load(open(p, encoding="utf-8"))["days"])
    return {pd.Timestamp(k): v for k, v in days.items()}


def main():
    J = load_jpx()
    jd = sorted(J)
    rows = []
    ext = []
    for f in sorted(os.listdir(TS)) if os.path.isdir(TS) else []:
        if not f.endswith(".csv"):
            continue
        c = f[:-4]
        g = pd.read_csv(os.path.join(TS, f), parse_dates=["d"]).dropna().drop_duplicates("d").set_index("d").sort_index()
        if len(g) < 100:
            continue
        pos = {d: i for i, d in enumerate(g.index)}
        R = [(d, J[d][c]) for d in jd if c in J[d] and d in pos]
        if len(R) < 3:
            continue
        # 実際の数字が後ろ（または前）にしか無い区間：比率を据え置いて日証金に掛ける（サイトの点線の、いちばん古い実際の数字より前の部分）
        for a_ in range(len(R)):
            for b_ in range(len(R)):
                if a_ == b_:
                    continue
                (da, va), (db, vb) = R[a_], R[b_]
                ia, ib = pos[da], pos[db]
                for col, j, gk in (("買残", 1, "L"), ("売残", 0, "S")):
                    Ga, Gb = g[gk].iloc[ia], g[gk].iloc[ib]
                    if va[j] < 10000 or Ga <= 0 or Gb <= 0:
                        continue
                    ext.append((col, abs(ia - ib), abs(Ga * vb[j] / Gb / va[j] - 1), abs(vb[j] / va[j] - 1)))
        for k in range(1, len(R) - 1):
            (d0, v0), (d1, v1), (d2, v2) = R[k - 1], R[k], R[k + 1]
            i0, i1, i2 = pos[d0], pos[d1], pos[d2]
            w = (i1 - i0) / (i2 - i0)
            for col, j, gk in (("買残", 1, "L"), ("売残", 0, "S")):
                a0, a1, a2 = v0[j], v1[j], v2[j]
                G0, G1, G2 = g[gk].iloc[i0], g[gk].iloc[i1], g[gk].iloc[i2]
                if a1 < 10000 or min(G0, G1, G2) <= 0:
                    continue
                r = a0 / G0 + (a2 / G2 - a0 / G0) * w
                est = G1 * r
                lin = a0 + (a2 - a0) * w
                rows.append({"c": c, "d": d1, "col": col, "span": i2 - i0, "act": a1,
                             "e_tsk": abs(est / a1 - 1), "e_lin": abs(lin / a1 - 1), "e_flat": abs(a0 / a1 - 1)})
    df = pd.DataFrame(rows)
    # 日付のずれの確かめ：日証金の日付を前後に1〜2営業日ずらしたら合うか（間隔20営業日以内の買残）
    sh = []
    for f in sorted(os.listdir(TS))[:1500] if os.path.isdir(TS) else []:
        if not f.endswith(".csv"):
            continue
        c = f[:-4]
        g = pd.read_csv(os.path.join(TS, f), parse_dates=["d"]).dropna().drop_duplicates("d").set_index("d").sort_index()
        if len(g) < 100:
            continue
        pos = {d: i for i, d in enumerate(g.index)}
        R = [(pos[d], J[d][c]) for d in jd if c in J[d] and d in pos]
        for k in range(1, len(R) - 1):
            (i0, v0), (i1, v1), (i2, v2) = R[k - 1], R[k], R[k + 1]
            if i2 - i0 > 20 or v1[1] < 10000:
                continue
            w = (i1 - i0) / (i2 - i0)
            for sft in (-2, -1, 0, 1, 2):
                try:
                    G0, G1, G2 = (g["L"].iloc[i + sft] for i in (i0, i1, i2))
                except IndexError:
                    continue
                if min(G0, G1, G2) <= 0 or min(i0, i1, i2) + sft < 0:
                    continue
                r = v0[1] / G0 + (v2[1] / G2 - v0[1] / G0) * w
                sh.append((sft, abs(G1 * r / v1[1] - 1)))
    SH = pd.DataFrame(sh, columns=["s", "e"]).groupby("s")["e"].median() if sh else None
    L = ["# 信用残（JPX）の推定の検証：日証金の動きで埋めると、どれだけ合うか", ""]
    if df.empty:
        L.append("データが足りず検証できませんでした。")
    else:
        L += [f"- 検証した点：{len(df):,}（{df['c'].nunique():,}銘柄、JPX の実際の数字の日 {df['d'].nunique()}日）。期間 {df['d'].min():%Y-%m-%d}〜{df['d'].max():%Y-%m-%d}",
              "- 誤差＝|推定÷実際−1|。「日証金」＝サイトの点線と同じ作り方、「直線」＝日証金を使わず前後をつないだだけ、「据え置き」＝前の実際の数字のまま", ""]
        bins = [0, 5, 20, 60, 130, 10000]
        lab = ["〜5営業日", "6〜20営業日", "21〜60営業日", "61〜130営業日", "131営業日〜"]
        df["b"] = pd.cut(df["span"], bins, labels=lab)
        for col in ("買残", "売残"):
            L += [f"## {col}", "", "| 前後の実際の数字の間隔 | 点の数 | 日証金：誤差の中央値 | 日証金：10%以内の割合 | 日証金：誤差の80%点 | 直線：中央値 | 据え置き：中央値 |", "|---|---|---|---|---|---|---|"]
            x = df[df["col"] == col]
            for b, y in x.groupby("b", observed=True):
                L.append(f"| {b} | {len(y):,} | {y['e_tsk'].median():.1%} | {(y['e_tsk'] <= 0.1).mean():.0%} | {y['e_tsk'].quantile(.8):.1%} | {y['e_lin'].median():.1%} | {y['e_flat'].median():.1%} |")
            L.append("")
            yy = x.assign(y=x["d"].dt.year).groupby("y")
            L += ["| 年 | 点の数 | 日証金：中央値 | 直線：中央値 |", "|---|---|---|---|"]
            for y, z in yy:
                L.append(f"| {y} | {len(z):,} | {z['e_tsk'].median():.1%} | {z['e_lin'].median():.1%} |")
            L.append("")
        E = pd.DataFrame(ext, columns=["col", "gap", "e_tsk", "e_flat"])
        E["b"] = pd.cut(E["gap"], [0, 20, 60, 130, 250, 10000], labels=["〜20営業日", "21〜60", "61〜130", "131〜250", "251〜"])
        L += ["## 片側だけ（比率を据え置く）：いちばん近い実際の数字から離れた日の誤差", "", "| 実際の数字からの距離 | 列 | 点の数 | 日証金：中央値 | 日証金：10%以内 | 日証金：80%点 | 実際の数字のまま：中央値 |", "|---|---|---|---|---|---|---|"]
        for (b_, col), y in E.groupby(["b", "col"], observed=True):
            L.append(f"| {b_} | {col} | {len(y):,} | {y['e_tsk'].median():.1%} | {(y['e_tsk'] <= 0.1).mean():.0%} | {y['e_tsk'].quantile(.8):.1%} | {y['e_flat'].median():.1%} |")
        L.append("")
        if SH is not None:
            L += ["## 日証金の日付をずらしたときの誤差の中央値（買残・間隔20営業日以内）", "", "| ずらし（営業日） | 中央値 |", "|---|---|"] + [f"| {k:+d} | {v:.1%} |" for k, v in SH.items()] + [""]
        summ = {col: {str(b): [round(float(y["e_tsk"].median()), 4), round(float((y["e_tsk"] <= 0.1).mean()), 3), len(y)]
                      for b, y in df[df["col"] == col].groupby("b", observed=True)} for col in ("買残", "売残")}
        json.dump(summ, open(os.path.join(ROOT, "research", "mest_eval.json"), "w", encoding="utf-8"), ensure_ascii=False)
    open(os.path.join(ROOT, "research", "mest_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
