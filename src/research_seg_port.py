"""運用（10銘柄・20銘柄）での検証：日本株の小型株ルール、米国株の★A（2000〜2026）。

合図は research/seg_trades.json（research_seg.py の出力。買う候補4、売り方・費用はサイトの期待値と同じ）。
日本株
  今のまま：同じ日の候補は★（月足パラ上向き3か月以内）を先に、次に上げ%の大きい順
  S：★なし かつ 時価総額1000億未満 は見送り
  M：時価総額1000億未満は★ありでも見送り
米国株（恐怖指数のルールは入れていない）
  今のまま：同じ日の候補は上げ%の大きい順
  P：★A を先に、次に上げ%の大きい順
  F：★なしは見送り（★Aだけ買う）
1枠＝その日の資産÷枠数、終値で毎日評価。合図の25%をランダムに抜いた運用を40通り回した平均（±は標準誤差）。
出力：research/seg_port.md
"""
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
PER = [("全期間", "2000-01-01", "2100-01-01"), ("2000–14", "2000-01-01", "2015-01-01"),
       ("2015–19", "2015-01-01", "2020-01-01"), ("2020–26", "2020-01-01", "2100-01-01")]
YEARS = list(range(2020, 2027))
VARS = {"jp": [("今のまま", "base"), ("S：★なしかつ1000億未満は見送り", "S"), ("M：1000億未満はすべて見送り", "M")],
        "us": [("今のまま", "base"), ("P：★Aを先に", "P"), ("F：★Aだけ買う", "F")]}


def run_market(mkt, rows):
    T = []
    for r in rows:
        mc = r.get("mcap")
        small = mc is not None and mc == mc and mc < 1000
        T.append({"tic": r["tic"], "ed": pd.Timestamp(r["ed"]), "xd": pd.Timestamp(r["xd"]), "ret": r["ret"], "ep": r["ep"],
                  "up": r["up"], "star": bool(r["star"]), "small": mkt == "jp" and small})
    tics = sorted({t["tic"] for t in T})
    prices = RC.dl(tics)
    print(mkt, "prices", len(prices), flush=True)
    cal = pd.DatetimeIndex(sorted(set(d for df in prices.values() for d in df.index if d >= START)))
    pos = {d: i for i, d in enumerate(cal)}
    cl = {k: df["close"].reindex(cal, method="ffill").to_numpy(float) for k, df in prices.items()}
    del prices
    T = [t for t in T if t["tic"] in cl and t["ed"] in pos and t["xd"] in pos]
    for t in T:
        t["ei"], t["xi"] = pos[t["ed"]], pos[t["xd"]]
    by_day = {}
    for i, t in enumerate(T):
        by_day.setdefault(t["ei"], []).append(i)
    n_small = sum(1 for t in T if t["small"])
    n_ss = sum(1 for t in T if t["small"] and not t["star"])
    n_star = sum(1 for t in T if t["star"])

    def allowed(t, v):
        if v == "S":
            return not (t["small"] and not t["star"])
        if v == "M":
            return not t["small"]
        if v == "F":
            return t["star"]
        return True

    def key(t, v):
        if mkt == "jp" or v in ("P", "F"):
            return (0 if t["star"] else 1, -t["up"])
        return (0, -t["up"])

    def sim(keep, v, slots):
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
            cand = [ti for ti in by_day.get(di, []) if keep[ti] and allowed(T[ti], v)]
            if cand and len(held) < slots:
                cand.sort(key=lambda ti: key(T[ti], v))
                ht = {T[ti]["tic"] for ti, _ in held}
                for ti in cand:
                    if len(held) >= slots:
                        break
                    if T[ti]["tic"] in ht:
                        continue
                    sz = min(val / slots, cash)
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
        for y in YEARS:
            m = np.where(cal.year == y)[0]
            if len(m) < 2:
                continue
            s = m[0] - 1 if m[0] > 0 else m[0]
            out[y] = ((cv_all[m[-1]] / cv_all[s] - 1) * 100, 0.0)
        return out

    L = [f"## {'日本株' if mkt == 'jp' else '米国株'}（合図 {len(T)} 回、★ {n_star} 回"
         + (f"、1000億未満 {n_small} 回（うち★なし {n_ss} 回）" if mkt == "jp" else "") + "）", ""]
    for slots in (10, 20):
        rng = np.random.default_rng(11)
        acc = {v: [] for _, v in VARS[mkt]}
        for r in range(RUNS):
            keep = rng.random(len(T)) >= 0.25
            for _, v in VARS[mkt]:
                acc[v].append(metrics(sim(keep, v, slots)))
            print(mkt, slots, "run", r, flush=True)
        L.append(f"### {slots}銘柄（年率％±標準誤差／最大の落ち込み％）")
        L.append("| 形 | " + " | ".join(p[0] for p in PER) + " |")
        L.append("|---|" + "---|" * len(PER))
        for nm, v in VARS[mkt]:
            cells = []
            for pn, *_ in PER:
                c = np.array([m[pn][0] for m in acc[v]])
                d = np.array([m[pn][1] for m in acc[v]])
                cells.append(f"{c.mean():.1f}±{c.std(ddof=1) / np.sqrt(RUNS):.1f}／{d.mean():.0f}")
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
        L.append("")
        L.append(f"単年の損益％（{slots}銘柄、40通りの平均）")
        L.append("| 形 | " + " | ".join(str(y) for y in YEARS) + " |")
        L.append("|---|" + "---|" * len(YEARS))
        for nm, v in VARS[mkt]:
            L.append(f"| {nm} | " + " | ".join(f"{np.mean([m[y][0] for m in acc[v] if y in m]):+.1f}" for y in YEARS) + " |")
        L.append("")
        L.append("今のままとの差（同じ抜き方どうし。年率±標準誤差、落ち込みは＋が浅くなった）")
        for nm, v in VARS[mkt][1:]:
            parts = []
            for pn, *_ in PER:
                d1 = np.array([acc[v][i][pn][0] - acc["base"][i][pn][0] for i in range(RUNS)])
                d2 = np.array([acc[v][i][pn][1] - acc["base"][i][pn][1] for i in range(RUNS)])
                parts.append(f"{pn} {d1.mean():+.2f}±{d1.std(ddof=1) / np.sqrt(RUNS):.2f}／{d2.mean():+.1f}")
            yd = []
            for y in YEARS:
                dy = [acc[v][i][y][0] - acc["base"][i][y][0] for i in range(RUNS) if y in acc[v][i]]
                yd.append(f"{y} {np.mean(dy):+.1f}")
            L.append(f"- {nm}：" + "、".join(parts) + "。単年：" + "、".join(yd))
        L.append("")
    return L


def main():
    res = json.load(open(os.path.join(OUT, "seg_trades.json")))
    L = ["# 運用の検証：日本株の小型株ルール・米国株の★A（自動生成）", "",
         "合図の25%をランダムに抜いて40通りの平均。1枠＝資産÷枠数。上場廃止の銘柄は入っていない。米国株は恐怖指数のルールなし。", ""]
    for mkt in ("jp", "us"):
        L += run_market(mkt, res[mkt])
        with open(os.path.join(OUT, "seg_port.md"), "w") as f:
            f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
