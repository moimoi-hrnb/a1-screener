"""米国株：恐怖指数（CNN Fear & Greed の再現）で買いの合図を見送るルールの検証。
research/cloud_trades.json の米国株の買う候補（4）に、合図の日の恐怖指数をつけて、帯ごと・ルールごとに比べる。
出力：research/fear_summary.md、research/fear_history.csv"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import fg as FG  # noqa: E402
import tvhist  # noqa: E402

OUT = "research"
data = {}
lines = ["# 恐怖指数で米国株の合図を見送るルールの検証（自動生成）", ""]
for k, s in FG.SYMS.items():
    d = tvhist.history(s, 9000)
    data[k] = d
    lines.append(f"- {k} {s}: {d.index[0].date()} 〜 {d.index[-1].date()}（{len(d)}本）")
f = FG.compute(data).dropna()
f.to_csv(f"{OUT}/fear_history.csv", header=["fear"])
lines.append(f"- 恐怖指数が計算できる期間：{f.index[0].date()} 〜 {f.index[-1].date()}")
lines.append("")

T = json.load(open(f"{OUT}/cloud_trades.json"))["us"]
df = pd.DataFrame(T)
df["date"] = pd.to_datetime(df["date"])
df["ret"] = df["ret"].astype(float) * 100.0
df["fear"] = f.reindex(df["date"]).to_numpy()
f5 = f.shift(5)
df["fearUp"] = (f.reindex(df["date"]).to_numpy() > f5.reindex(df["date"]).to_numpy())
df = df.dropna(subset=["fear"])
lines.append(f"米国株の買う候補（4）のうち、恐怖指数がある合図：{len(df)} 回（{df['date'].min().date()} 〜 {df['date'].max().date()}）")
lines.append("")


def st(x: pd.DataFrame) -> str:
    if len(x) == 0:
        return "—"
    r = x["ret"]
    dm = x.groupby("date")["ret"].mean().mean()  # 同じ日の合図をまとめた平均（暴落日の固まりの重みを減らす）
    return (f"{r.mean():+.2f}%（{len(x)}回・勝{(r > 0).mean() * 100:.0f}%・中央{r.median():+.1f}%・"
            f"下位5%{r.quantile(0.05):+.0f}%・日ごと平均{dm:+.2f}%）")


PER = [("全期間", None, None), ("2016–19", "2016-01-01", "2019-12-31"), ("2020–22", "2020-01-01", "2022-12-31"),
       ("2023–26", "2023-01-01", "2026-12-31")]
BK = [(0, 25, "〜25 極端な恐怖"), (25, 40, "25〜40 恐怖"), (40, 60, "40〜60 中立"), (60, 75, "60〜75 強欲"), (75, 101, "75〜 極端な強欲")]


def sub(a, b):
    x = df
    if a:
        x = x[(x["date"] >= a) & (x["date"] <= b)]
    return x


lines.append("## 合図の日の恐怖指数の帯ごと（1回の損益。サイトの期待値と同じ売り方・費用込み）")
lines.append("")
lines.append("| 帯 | " + " | ".join(p[0] for p in PER) + " |")
lines.append("|---|" + "---|" * len(PER))
for lo, hi, name in BK:
    lines.append(f"| {name} | " + " | ".join(st(sub(a, b)[(sub(a, b)["fear"] >= lo) & (sub(a, b)["fear"] < hi)]) for _, a, b in PER) + " |")
lines.append(f"| すべて | " + " | ".join(st(sub(a, b)) for _, a, b in PER) + " |")
lines.append("")

lines.append("## ルールごと（残す合図／見送る合図）")
lines.append("")
RULES = [
    ("見送りなし", lambda x: x["fear"] >= -1),
    ("40未満は見送り（今）", lambda x: x["fear"] >= 40),
    ("30未満は見送り", lambda x: x["fear"] >= 30),
    ("25未満は見送り", lambda x: x["fear"] >= 25),
    ("40未満で5日前より下がっているときだけ見送り", lambda x: (x["fear"] >= 40) | x["fearUp"]),
    ("25未満、または 25〜40 で下がっているときは見送り", lambda x: (x["fear"] >= 40) | ((x["fear"] >= 25) & x["fearUp"])),
]
lines.append("| ルール | 期間 | 残す | 見送る | 残す回数の割合 | 合計損益（残す、1回1単位） |")
lines.append("|---|---|---|---|---|---|")
for name, fn in RULES:
    for pn, a, b in PER:
        x = sub(a, b)
        k = fn(x)
        lines.append(f"| {name} | {pn} | {st(x[k])} | {st(x[~k])} | {k.mean() * 100:.0f}% | {x[k]['ret'].sum():+.0f} |")
lines.append("")

lines.append("## 1年のうち恐怖指数が40未満だった日の割合（＝米国株の買う候補が出ない日）")
lines.append("")
yr = (f < 40).groupby(f.index.year).mean() * 100
y25 = (f < 25).groupby(f.index.year).mean() * 100
lines.append("| 年 | 40未満 | 25未満 |")
lines.append("|---|---|---|")
for y in yr.index:
    lines.append(f"| {y} | {yr[y]:.0f}% | {y25[y]:.0f}% |")
lines.append("")
lines.append(f"直近の値：{f.index[-1].date()} {f.iloc[-1]:.1f}（20日前 {f.iloc[-21]:.1f}）")
lines.append("")
open(f"{OUT}/fear_summary.md", "w").write("\n".join(lines))
print("\n".join(lines))
