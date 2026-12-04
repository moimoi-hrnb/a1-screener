"""米国株：恐怖指数の見送りルールを「10銘柄の運用」で比べる（research_cloud.py の運用の検証と同じ作り）。
合図の25%をランダムに抜いた運用を40通り回した平均。年率と最大の落ち込み。
恐怖指数は research/fear_history.csv（research_fear.py が作る、2018-12 から）。
出力：research/fear_port.md"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import research_cloud as RC  # noqa: E402

OUT = "research"
START = pd.Timestamp("2019-02-12")
f = pd.read_csv(f"{OUT}/fear_history.csv", index_col=0, parse_dates=True)["fear"]
T = json.load(open(f"{OUT}/cloud_trades.json"))["us"]
trades = []
for r in T:
    if "ed" not in r:
        continue
    d = pd.Timestamp(r["date"])
    if d < START or d not in f.index:
        continue
    trades.append({"tic": r["tic"], "ed": pd.Timestamp(r["ed"]), "xd": pd.Timestamp(r["xd"]), "ret": r["ret"],
                   "ep": r["ep"], "up": r["up"], "fear": float(f[d])})
tics = sorted({t["tic"] for t in trades})
print("trades", len(trades), "tickers", len(tics), flush=True)
prices = RC.dl(tics)
closes = {t: df["close"] for t, df in prices.items()}
cal = pd.DatetimeIndex(sorted(set(d for s in closes.values() for d in s.index if d >= START)))
pos = {d: i for i, d in enumerate(cal)}
cl = {k: s.reindex(cal, method="ffill").to_numpy(float) for k, s in closes.items()}
trades = [t for t in trades if t["tic"] in cl and t["ed"] in pos and t["xd"] in pos]
for t in trades:
    t["ei"], t["xi"] = pos[t["ed"]], pos[t["xd"]]
by_day = {}
for i, t in enumerate(trades):
    by_day.setdefault(t["ei"], []).append(i)
print("usable trades", len(trades), flush=True)

SLOTS = 10


def sim(keep, lo, band, cap, half=False):
    """lo 未満は見送り。lo 以上 band 未満の合図は cap 枠まで（half=True なら半分の大きさ）。"""
    cash = 1.0
    held = []
    curve = np.empty(len(cal))
    for di in range(len(cal)):
        nh = []
        for ti, sz in held:
            tr = trades[ti]
            if tr["xi"] <= di:
                cash += sz * (1 + tr["ret"])
            else:
                nh.append((ti, sz))
        held = nh
        val = cash
        for ti, sz in held:
            tr = trades[ti]
            c = cl[tr["tic"]][di]
            val += sz * (c / tr["ep"]) if c == c else sz
        eq = val
        cand = [ti for ti in by_day.get(di, []) if keep[ti] and trades[ti]["fear"] >= lo]
        if cand:
            cand.sort(key=lambda ti: -trades[ti]["up"])
            ht = {trades[ti]["tic"] for ti, _ in held}
            for ti in cand:
                if len(held) >= SLOTS:
                    break
                tr = trades[ti]
                if tr["tic"] in ht:
                    continue
                inband = tr["fear"] < band
                if inband and sum(1 for x, _ in held if trades[x]["fear"] < band) >= cap:
                    continue
                sz = min(eq / SLOTS * (0.5 if (half and inband) else 1.0), cash)
                if sz <= 0:
                    break
                cash -= sz
                held.append((ti, sz))
                ht.add(tr["tic"])
        curve[di] = eq
    return curve


PER = [("全期間（2019-02〜）", "2019-01-01", "2100-01-01"), ("2019–22", "2019-01-01", "2023-01-01"),
       ("2023–26", "2023-01-01", "2100-01-01")]


def metrics(curve):
    out = {}
    for name, a, b in PER:
        m = (cal >= a) & (cal < b)
        cv = curve[m]
        yrs = (cal[m][-1] - cal[m][0]).days / 365.25
        out[name] = (((cv[-1] / cv[0]) ** (1 / yrs) - 1) * 100, float((cv / np.maximum.accumulate(cv) - 1).min()) * 100)
    return out


V = [("40未満は見送り（今）", 40, 40, 0, False),
     ("見送りなし", 0, 0, 0, False),
     ("30未満は見送り", 30, 30, 0, False),
     ("25未満は見送り", 25, 25, 0, False),
     ("25未満は見送り＋25〜40は5枠まで", 25, 40, 5, False),
     ("25未満は見送り＋25〜40は3枠まで", 25, 40, 3, False),
     ("25未満は見送り＋25〜40は半分の大きさ", 25, 40, 99, True),
     ("見送りなし＋40未満は5枠まで", 0, 40, 5, False),
     ("見送りなし＋40未満は半分の大きさ", 0, 40, 99, True)]
RUNS = 40
rng = np.random.default_rng(7)
acc = {v[0]: [] for v in V}
for r in range(RUNS):
    keep = rng.random(len(trades)) >= 0.25
    for name, lo, band, cap, half in V:
        acc[name].append(metrics(sim(keep, lo, band, cap, half)))
    print("run", r, flush=True)
lines = ["# 恐怖指数のルールを10銘柄の運用で比べる（米国株だけ、自動生成）", "",
         f"合図 {len(trades)} 回（{START.date()}〜）、25%をランダムに抜いて {RUNS} 通りの平均（±は標準誤差）。年率％／最大の落ち込み％。"
         "同じ日の候補は上げ%の大きい順。1枠＝資産÷10。", ""]
lines.append("| ルール | " + " | ".join(p[0] for p in PER) + " |")
lines.append("|---|" + "---|" * len(PER))
for name, *_ in V:
    cells = []
    for pn, *_ in PER:
        c = np.array([m[pn][0] for m in acc[name]])
        d = np.array([m[pn][1] for m in acc[name]])
        cells.append(f"{c.mean():.1f}±{c.std(ddof=1) / np.sqrt(RUNS):.1f}／{d.mean():.0f}")
    lines.append(f"| {name} | " + " | ".join(cells) + " |")
lines.append("")
lines.append("今（40未満は見送り）との差（同じ抜き方どうし、年率の差±標準誤差／落ち込みの差、＋は浅くなった）：")
base = V[0][0]
for name, *_ in V[1:]:
    parts = []
    for pn, *_ in PER:
        dl_ = np.array([acc[name][i][pn][0] - acc[base][i][pn][0] for i in range(RUNS)])
        dd_ = np.array([acc[name][i][pn][1] - acc[base][i][pn][1] for i in range(RUNS)])
        parts.append(f"{pn} {dl_.mean():+.2f}±{dl_.std(ddof=1) / np.sqrt(RUNS):.2f}／{dd_.mean():+.1f}")
    lines.append(f"- {name}：" + "、".join(parts))
lines.append("")
# 何日間、候補が出せたか（保有ゼロの日の割合）
open(f"{OUT}/fear_port.md", "w").write("\n".join(lines))
print("\n".join(lines))
