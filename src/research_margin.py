"""v130：信用倍率（買残÷売残）とその後の株価の関係を、サイトでためている銘柄別の信用残（data/margin_jp.json、2026-12-04〜）で検証する。

銘柄ごとの信用残の過去データは無料では手に入らない（JPX は最新の日だけ、J-Quants はスタンダードプラン以上）ため、
ためたデータが増えるにつれて毎週この検証を回し、research/margin_eval.md に書く。

・信用残は申込日の翌営業日16時ごろの公表なので、使えるのは申込日の2営業日後の終値から（先読みしない）
・その後 5・20・60 営業日の騰落率を、同じ日の全銘柄の中央値との差（市場全体の動きを除いた超過）で比べる
・区分：信用倍率 売残0（買いだけ）／1倍未満（売り長）／1〜3倍／3〜10倍／10倍以上、と買残の1週間の増減
・判断の目安：その期間で使える日が40日（20日後の騰落率）に満たないうちは「まだ判断できない」と書く
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import ROOT, download  # noqa: E402

MG = json.load(open(os.path.join(ROOT, "data", "margin_jp.json"), encoding="utf-8"))["days"]
days = sorted(MG)
codes = sorted({c for d in days for c in MG[d]})
print("margin days", len(days), days[:1], days[-1:], "codes", len(codes))
px = download([f"{c}.T" for c in codes], period="2y")
C = pd.DataFrame({t[:-2]: p["close"] for t, p in px.items() if p is not None and len(p)}).sort_index()
C = C[~C.index.duplicated()].ffill(limit=3)
idx = C.index
H = (5, 20, 60)
recs = []
for d in days:
    pos = idx.searchsorted(pd.Timestamp(d), side="right") + 1   # 申込日の2営業日後
    if pos >= len(idx):
        continue
    base = C.iloc[pos]
    fw = {h: (C.iloc[pos + h] / base - 1) if pos + h < len(idx) else None for h in H}
    prev = None
    for dd in reversed(days[:days.index(d)]):
        if (pd.Timestamp(d) - pd.Timestamp(dd)).days >= 7:
            prev = MG[dd]
            break
    for c, (s, b, ss, bs) in MG[d].items():
        if c not in C.columns or not (base.get(c) == base.get(c)):
            continue
        r = {"d": d, "c": c, "ratio": (b / s) if s > 0 else np.inf,
             "bw": ((b / prev[c][1] - 1) if prev and c in prev and prev[c][1] > 0 else None)}
        for h in H:
            r[f"f{h}"] = None if fw[h] is None else fw[h].get(c)
        recs.append(r)
df = pd.DataFrame(recs)
out = ["# 信用倍率とその後の株価（サイトでためたデータでの検証）", "",
       f"データ：申込日 {days[0]}〜{days[-1]}（{len(days)}日分）、{len(codes)}銘柄。毎週土曜に更新。", ""]
res = {"days": len(days), "from": days[0], "to": days[-1], "buckets": {}}
if len(df):
    df["bk"] = pd.cut(df["ratio"].replace(np.inf, 1e9), [-1, 1, 3, 10, 1e8, 2e9], right=False,
                      labels=["1倍未満（売り長）", "1〜3倍", "3〜10倍", "10倍以上", "売残0（買いだけ）"])
    for h in H:
        k = f"f{h}"
        x = df.dropna(subset=[k]).copy()
        if not len(x):
            out += [f"## {h}日後：まだデータがありません", ""]
            continue
        x[k] = x[k].astype(float)
        x["ex"] = x[k] - x.groupby("d")[k].transform("median")   # 同じ日の全銘柄の中央値との差
        nd = x["d"].nunique()
        need = {5: 20, 20: 40, 60: 60}[h]
        out += [f"## {h}営業日後（使えた日 {nd}日{'' if nd >= need else f'。{need}日に満たないので、まだ判断できない'}）", "",
                "| 区分 | 件数 | 超過の平均% | 超過の中央値% | 勝ち（中央値より上）% |", "|---|---|---|---|---|"]
        for bk, g in x.groupby("bk", observed=True):
            # 日ごとの平均をとってから平均（同じ日の銘柄どうしの相関で件数を水増ししない）
            m = g.groupby("d")["ex"].mean()
            se = m.std(ddof=1) / np.sqrt(len(m)) if len(m) > 1 else np.nan
            out.append(f"| {bk} | {len(g)} | {m.mean()*100:+.2f}（±{1.96*se*100:.2f}） | {g['ex'].median()*100:+.2f} | {(g['ex'] > 0).mean()*100:.0f} |")
            res["buckets"].setdefault(str(bk), {})[h] = {"n": int(len(g)), "days": int(len(m)), "mean": float(m.mean()), "ci": float(1.96 * se) if se == se else None}
        y = x.dropna(subset=["bw"])
        if len(y):
            out += ["", "買残の1週間の増減（増えた＝上位3割、減った＝下位3割）", "", "| 区分 | 件数 | 超過の平均% |", "|---|---|---|"]
            q3, q7 = y["bw"].quantile([0.3, 0.7])
            for nm, g in (("買残が減った", y[y["bw"] <= q3]), ("買残が増えた", y[y["bw"] >= q7])):
                out.append(f"| {nm} | {len(g)} | {g.groupby('d')['ex'].mean().mean()*100:+.2f} |")
        out.append("")
os.makedirs(os.path.join(ROOT, "research"), exist_ok=True)
open(os.path.join(ROOT, "research", "margin_eval.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
json.dump(res, open(os.path.join(ROOT, "research", "margin_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n".join(out))
