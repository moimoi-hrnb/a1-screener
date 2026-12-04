"""月足雲の中心が下向きの合図を見送るルール（F）を、日本株・米国株それぞれ10銘柄の運用で比べる（2000〜2026）。
合図は research/cloud_trades.json（買う候補4、売り方・費用はサイトの期待値と同じ）。B_cloudUp が None の合図＝中心が下向き。
同じ日の候補：日本株は★（月足パラ上向き3か月以内）を先に、米国株は上げ%の大きい順。1枠＝資産÷10。
合図の25%をランダムに抜いた運用を40通り回した平均（±は標準誤差）。年率％／最大の落ち込み％。
出力：research/cloudF_port.md"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cloud as RC  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
START = pd.Timestamp("2000-01-01")
RUNS = 40
SLOTS = 10
PER = [("全期間", "2000-01-01", "2100-01-01"), ("2000–14", "2000-01-01", "2015-01-01"),
       ("2015–19", "2015-01-01", "2020-01-01"), ("2020–26", "2020-01-01", "2100-01-01")]


def run_market(mkt, rows):
    T = []
    for r in rows:
        if "ed" not in r:
            continue
        a = r.get("A_sar")
        T.append({"tic": r["tic"], "ed": pd.Timestamp(r["ed"]), "xd": pd.Timestamp(r["xd"]), "ret": r["ret"], "ep": r["ep"],
                  "up": r["up"], "star": mkt == "jp" and a is not None and a[1] <= 2, "cup": r.get("B_cloudUp") is not None})
    tics = sorted({t["tic"] for t in T})
    prices = RC.dl(tics)
    cal = pd.DatetimeIndex(sorted(set(d for df in prices.values() for d in df.index if d >= START)))
    pos = {d: i for i, d in enumerate(cal)}
    cl = {k: df["close"].reindex(cal, method="ffill").to_numpy(float) for k, df in prices.items()}
    T = [t for t in T if t["tic"] in cl and t["ed"] in pos and t["xd"] in pos]
    for t in T:
        t["ei"], t["xi"] = pos[t["ed"]], pos[t["xd"]]
    by_day = {}
    for i, t in enumerate(T):
        by_day.setdefault(t["ei"], []).append(i)
    n_out = sum(1 for t in T if not t["cup"])

    def sim(keep, F):
        cash, held = 1.0, []
        curve = np.empty(len(cal))
        for di in range(len(cal)):
            nh = []
            for ti, sz in held:
                if T[ti]["xi"] <= di:
                    cash += sz * (1 + T[ti]["ret"])
                else:
                    nh.append((ti, sz))
            held = nh
            val = cash
            for ti, sz in held:
                c = cl[T[ti]["tic"]][di]
                val += sz * (c / T[ti]["ep"]) if c == c else sz
            cand = [ti for ti in by_day.get(di, []) if keep[ti] and (not F or T[ti]["cup"])]
            if cand:
                cand.sort(key=lambda ti: (0 if T[ti]["star"] else 1, -T[ti]["up"]))
                ht = {T[ti]["tic"] for ti, _ in held}
                for ti in cand:
                    if len(held) >= SLOTS:
                        break
                    if T[ti]["tic"] in ht:
                        continue
                    sz = min(val / SLOTS, cash)
                    if sz <= 0:
                        break
                    cash -= sz
                    held.append((ti, sz))
                    ht.add(T[ti]["tic"])
            curve[di] = val
        return curve

    def metrics(cv_all):
        out = {}
        for name, a, b in PER:
            m = (cal >= a) & (cal < b)
            cv = cv_all[m]
            yrs = (cal[m][-1] - cal[m][0]).days / 365.25
            out[name] = (((cv[-1] / cv[0]) ** (1 / yrs) - 1) * 100, float((cv / np.maximum.accumulate(cv) - 1).min()) * 100)
        return out

    rng = np.random.default_rng(5)
    acc = {False: [], True: []}
    for r in range(RUNS):
        keep = rng.random(len(T)) >= 0.25
        for F in (False, True):
            acc[F].append(metrics(sim(keep, F)))
        print(mkt, "run", r, flush=True)
    L = [f"## {'日本株' if mkt == 'jp' else '米国株'}（合図 {len(T)} 回、うち中心が下向き {n_out} 回）", "",
         "| 形 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
    for F, nm in ((False, "今のまま"), (True, "F：中心が下向きは見送り")):
        cells = []
        for pn, *_ in PER:
            c = np.array([m[pn][0] for m in acc[F]])
            d = np.array([m[pn][1] for m in acc[F]])
            cells.append(f"{c.mean():.1f}±{c.std(ddof=1) / np.sqrt(RUNS):.1f}／{d.mean():.0f}")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    parts = []
    for pn, *_ in PER:
        d1 = np.array([acc[True][i][pn][0] - acc[False][i][pn][0] for i in range(RUNS)])
        d2 = np.array([acc[True][i][pn][1] - acc[False][i][pn][1] for i in range(RUNS)])
        parts.append(f"{pn} 年率 {d1.mean():+.2f}±{d1.std(ddof=1) / np.sqrt(RUNS):.2f}／落ち込み {d2.mean():+.1f}")
    L.append("")
    L.append("F と今のままの差（同じ抜き方どうし。落ち込みは＋が浅くなった）：" + "、".join(parts))
    L.append("")
    return L


def main():
    res = json.load(open(os.path.join(OUT, "cloud_trades.json")))
    L = ["# 月足雲の中心が下向きの合図を見送る（F）：10銘柄の運用（自動生成）", "",
         "合図の25%をランダムに抜いて40通りの平均（±は標準誤差）。年率％／最大の落ち込み％。", ""]
    for mkt in ("jp", "us"):
        L += run_market(mkt, res[mkt])
        with open(os.path.join(OUT, "cloudF_port.md"), "w") as f:
            f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
