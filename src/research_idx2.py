"""検証（比べ直し）：日本株の基準指数を TOPIX から日経225 に替えると、合図と成績はどう変わるか（2000〜2026）。
並び順を今のサイトと同じ「★が先、次に ADR% が 2.5% に近い順」にして比べ直す（前回 research_idx.py は上げ%順）。

指数が効くところ：地合い①（底打ちレーダーの段階。指数の値動きから作る）と、底打ちレーダーの買いの合図、RS（日本株では参考）。
TOPIX は過去の研究と同じく TOPIX 連動 ETF（1306）で代用、日経225 は ^N225。対象はサイトと同じ範囲（東証の普通株）。
比べるもの：合図の数・重なり、1回あたりの損益、10銘柄・20銘柄の運用（★を先に、次に上げ%の大きい順。
時価総額1000億未満の★なしは見送り＝サイトと同じ）。合図の25%をランダムに抜いた運用を40通り回した平均。
出力：research/idx_summary.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A  # noqa: E402
import research_cloud as RC  # noqa: E402
import research_rank as RK  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
RUNS = 40
PER = [("全期間", 2000, 2027), ("2000–14", 2000, 2015), ("2015–19", 2015, 2020), ("2020–26", 2020, 2027)]
YEARS = list(range(2015, 2027))


def main():
    vixc = RC.dl(["^VIX"])["^VIX"]["close"]
    iw = RC.dl(["IWF", "IWD"], adjusted=True)
    gv = A.gv_states((iw["IWF"]["close"] / iw["IWD"]["close"]).dropna())
    idxs = {"TOPIX": RC.dl(["1306.T"])["1306.T"], "日経225": RC.dl(["^N225"])["^N225"]}
    for k, d in idxs.items():
        print(k, d.index[0].date(), d.index[-1].date(), "volume>0:", float((d["volume"] > 0).mean()), flush=True)
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    uni["mcap"] = pd.to_numeric(uni.get("mcap"), errors="coerce")
    tmap = {f"{c}.T": r for c, r in zip(uni["code"], uni.to_dict("records"))}
    prices = RC.dl(list(tmap))
    print("downloaded", len(prices), flush=True)
    res = {k: [] for k in idxs}
    for n, (t, df) in enumerate(prices.items()):
        mnow, cnow = tmap[t].get("mcap"), float(df["close"].iloc[-1])
        for k, ix in idxs.items():
            try:
                rs = RK.run_stock(df, True, ix, vixc, None, gv)
            except Exception as e:  # noqa: BLE001
                print("fail", t, k, e, file=sys.stderr)
                continue
            for r in rs:
                r["tic"] = t
                r["mcap"] = (mnow * r["close"] / cnow) / 1e8 if (mnow == mnow and mnow and cnow > 0) else None
                r["star"] = 1 <= r["mpA"] <= 3
            res[k] += rs
        if n % 300 == 0:
            print(n, {k: len(v) for k, v in res.items()}, flush=True)

    L = ["# 日本株の基準指数：TOPIX と 日経225 の比較（比べ直し：並び順は ADR% 2.5に近い順、自動生成）", "",
         "指数が効くのは地合い①（底打ちレーダー）と底打ちレーダーの買いの合図。TOPIX は 1306（ETF）で代用。", ""]
    dfs = {k: pd.DataFrame(v) for k, v in res.items()}
    for k, d in dfs.items():
        d["y"] = d["date"].str[:4].astype(int)
        d["key"] = d["tic"] + "|" + d["date"]
    a, b = set(dfs["TOPIX"]["key"]), set(dfs["日経225"]["key"])
    L.append(f"合図の数：TOPIX {len(a)}、日経225 {len(b)}、両方 {len(a & b)}、TOPIX だけ {len(a - b)}、日経225 だけ {len(b - a)}")
    L.append("")
    L.append("## 1回あたりの損益（％、回数・勝率）")
    L.append("| 基準 | " + " | ".join(p[0] for p in PER) + " |")
    L.append("|---|" + "---|" * len(PER))
    for k, d in dfs.items():
        cells = []
        for pn, y0, y1 in PER:
            x = d[(d["y"] >= y0) & (d["y"] < y1)]["ret"]
            cells.append(f"{x.mean() * 100:+.2f}（{len(x)}・{(x > 0).mean() * 100:.0f}%）")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    for nm, ks in (("TOPIX だけの合図", a - b), ("日経225 だけの合図", b - a)):
        src = dfs["TOPIX"] if nm.startswith("TOPIX") else dfs["日経225"]
        x = src[src["key"].isin(ks)]
        cells = []
        for pn, y0, y1 in PER:
            z = x[(x["y"] >= y0) & (x["y"] < y1)]["ret"]
            cells.append("—" if len(z) < 5 else f"{z.mean() * 100:+.2f}（{len(z)}）")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("単年の1回あたり損益（％）")
    L.append("| 基準 | " + " | ".join(str(Y) for Y in YEARS) + " |")
    L.append("|---|" + "---|" * len(YEARS))
    for k, d in dfs.items():
        L.append(f"| {k} | " + " | ".join(f"{d[d['y'] == Y]['ret'].mean() * 100:+.1f}" for Y in YEARS) + " |")
    L.append("")

    # 運用
    s0 = pd.Timestamp("2000-01-01")
    cal = pd.DatetimeIndex(sorted(set(dd for p in prices.values() for dd in p.index if dd >= s0)))
    pos = {dd: i for i, dd in enumerate(cal)}
    cl = {k: p["close"].reindex(cal, method="ffill").to_numpy(float) for k, p in prices.items()}
    del prices

    def prep(d):
        T = d.reset_index(drop=True)
        ei = np.array([pos.get(pd.Timestamp(x), -1) for x in T["ed"]])
        xi = np.array([pos.get(pd.Timestamp(x), -1) for x in T["xd"]])
        small = T["mcap"].apply(lambda v: v is not None and v == v and v < 1000).to_numpy()
        ok = (ei >= 0) & (xi >= 0) & ~(small & ~T["star"].astype(bool).to_numpy())
        by = {}
        for i in np.where(ok)[0]:
            by.setdefault(ei[i], []).append(i)
        return dict(T=T, ei=ei, xi=xi, by=by, tic=T["tic"].to_numpy(), ep=T["ep"].to_numpy(), ret=T["ret"].to_numpy(),
                    star=T["star"].to_numpy(), up=np.nan_to_num(-np.abs(T["adr"].astype(float).to_numpy() - 2.5), nan=-99))  # 並び順＝ADR% 2.5に近い順

    P = {k: prep(d) for k, d in dfs.items()}

    def sim(p, keep, slots):
        cash, held = 1.0, []
        curve = np.empty(len(cal))
        for di in range(len(cal)):
            nh = []
            for ti, sz in held:
                if p["xi"][ti] <= di:
                    cash += sz * (1 + p["ret"][ti])
                else:
                    nh.append((ti, sz))
            held = nh
            val = cash
            for ti, sz in held:
                c = cl[p["tic"][ti]][di]
                val += sz * (c / p["ep"][ti]) if c == c else sz
            cand = [ti for ti in p["by"].get(di, []) if keep[ti]]
            if cand and len(held) < slots:
                cand.sort(key=lambda ti: (0 if p["star"][ti] else 1, -p["up"][ti]))
                ht = {p["tic"][ti] for ti, _ in held}
                for ti in cand:
                    if len(held) >= slots:
                        break
                    if p["tic"][ti] in ht:
                        continue
                    sz = min(val / slots, cash)
                    if sz <= 0:
                        break
                    cash -= sz
                    held.append((ti, sz))
                    ht.add(p["tic"][ti])
            curve[di] = val
        return curve

    def metrics(cv_all):
        out = {}
        for pn, y0, y1 in PER:
            m = (cal.year >= y0) & (cal.year < y1)
            cv = cv_all[m]
            yrs = (cal[m][-1] - cal[m][0]).days / 365.25
            out[pn] = (((cv[-1] / cv[0]) ** (1 / yrs) - 1) * 100, float((cv / np.maximum.accumulate(cv) - 1).min()) * 100)
        for Y in YEARS:
            m = np.where(cal.year == Y)[0]
            if len(m) > 1:
                s = m[0] - 1 if m[0] > 0 else m[0]
                out[Y] = (cv_all[m[-1]] / cv_all[s] - 1) * 100
        return out

    L.append("## 運用（年率％±標準誤差／最大の落ち込み％）")
    for slots in (10, 20):
        acc = {k: [] for k in P}
        rng = np.random.default_rng(7)
        for r in range(RUNS):
            allk = sorted(set().union(*[set(p["T"]["key"]) for p in P.values()]))
            uu = dict(zip(allk, rng.random(len(allk))))  # 同じ合図には同じ乱数（両方の基準で同じ抜き方）
            for k, p in P.items():
                keep = np.array([uu[x] >= 0.25 for x in p["T"]["key"]])
                acc[k].append(metrics(sim(p, keep, slots)))
            print(slots, "run", r, flush=True)
        L.append(f"### {slots}銘柄")
        L.append("| 基準 | " + " | ".join(p[0] for p in PER) + " |")
        L.append("|---|" + "---|" * len(PER))
        for k in P:
            cells = []
            for pn, *_ in PER:
                c = np.array([m[pn][0] for m in acc[k]]); d = np.array([m[pn][1] for m in acc[k]])
                cells.append(f"{c.mean():.1f}±{c.std(ddof=1) / np.sqrt(RUNS):.1f}／{d.mean():.0f}")
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        parts = []
        for pn, *_ in PER:
            x = np.array([acc["日経225"][i][pn][0] - acc["TOPIX"][i][pn][0] for i in range(RUNS)])
            z = np.array([acc["日経225"][i][pn][1] - acc["TOPIX"][i][pn][1] for i in range(RUNS)])
            parts.append(f"{pn} {x.mean():+.2f}±{x.std(ddof=1) / np.sqrt(RUNS):.2f}／{z.mean():+.1f}")
        L.append("")
        L.append("日経225 − TOPIX（年率±標準誤差／落ち込み、＋は浅くなった）：" + "、".join(parts))
        L.append("")
        L.append("| 単年の損益％ | " + " | ".join(str(Y) for Y in YEARS) + " |")
        L.append("|---|" + "---|" * len(YEARS))
        for k in P:
            L.append(f"| {k} | " + " | ".join(f"{np.mean([m[Y] for m in acc[k] if Y in m]):+.1f}" for Y in YEARS) + " |")
        L.append("")
        with open(os.path.join(OUT, "idx2_summary.md"), "w") as fh:
            fh.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
