"""検証3：テーマの粗さ（銘柄の多いテーマ）を細かく分けると「強いテーマ」は良くなるか（日本株）。

検証2（research/strength2_summary.md）で、自分を除いたテーマの強さ（F）が今の既定（A）以上だったので、F を土台に比べる。
F0   自分を除いたテーマ3M上位40%か★（土台）
FG   F0 で、構成8銘柄以上のテーマだけ
FX   F0 で、国策（成長戦略17分野、約150銘柄の広いテーマ）を外す
S30  30銘柄以上のテーマを東証33業種で分ける（テーマ×業種で5銘柄以上のまとまり。5銘柄に満たない残りは「その他」にまとめ、5銘柄以上なら残す）
S50  50銘柄以上のテーマだけ同じように分ける
S30+ 30銘柄以上のテーマを分けたうえで、元の大きなテーマも残す（どちらか強い方）
どれも★は残す。運用は今のサイトと同じ。10・20銘柄、25%をランダムに外して RUNS 通り。
出力：research/strength3_summary.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cloud as RC  # noqa: E402
import research_rank2 as R2  # noqa: E402
import research_strength as S1  # noqa: E402
import research_strength2 as S2  # noqa: E402

ROOT, OUT = R2.ROOT, R2.OUT
RUNS = int(os.environ.get("RUNS", "20"))
PERIODS = S1.PERIODS


def split(thm_members: dict, sec: dict, minsize: int, keep_parent: bool) -> dict:
    """テーマ→銘柄 を、minsize 以上のテーマだけ業種で分ける。返り値：銘柄→[グループ名]。"""
    out: dict = {}
    for th, mem in thm_members.items():
        groups = {th: mem}
        if len(mem) >= minsize:
            by: dict = {}
            for t in mem:
                by.setdefault(sec.get(t, ["?"])[0], []).append(t)
            groups = {}
            rest = []
            for s, ts in by.items():
                if len(ts) >= 5:
                    groups[f"{th}／{s}"] = ts
                else:
                    rest += ts
            if len(rest) >= 5:
                groups[f"{th}／その他"] = rest
            if keep_parent:
                groups[th] = mem
        for g, ts in groups.items():
            for t in ts:
                out.setdefault(t, []).append(g)
    return out


def main():
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    sec = {f"{c}.T": [s] for c, s in zip(uni["code"], uni["sector"].fillna("")) if s}
    js = json.load(open(os.path.join(ROOT, "data", "themes_jp.json"), encoding="utf-8"))
    tm = {th["name"]: [f"{m['code']}.T" for m in th.get("members", [])] for th in js["themes"]}
    tick = sorted(set(sec) | {t for v in tm.values() for t in v} | set(df["tic"]))
    prices = RC.dl(tick)
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    C = C[C.index >= "1999-06-01"].astype("float32")
    pos = C.index.get_indexer(pd.to_datetime(df["date"]))
    tm = {k: [t for t in v if t in C.columns] for k, v in tm.items()}
    star = df["star"].astype(bool).to_numpy()

    def gm_of(d):
        g: dict = {}
        for th, mem in d.items():
            for t in mem:
                g.setdefault(t, []).append(th)
        return g

    configs = {
        "F0 自分を除いたテーマ3M上位40%か★（土台）": gm_of(tm),
        "FG 8銘柄以上のテーマだけ": gm_of({k: v for k, v in tm.items() if len(v) >= 8}),
        "FX 国策（広いテーマ）を外す": gm_of({k: v for k, v in tm.items() if not k.startswith("国策")}),
        "S30 30銘柄以上のテーマを業種で分ける": split(tm, sec, 30, False),
        "S50 50銘柄以上のテーマを業種で分ける": split(tm, sec, 50, False),
        "S30+ 分けたうえで元のテーマも残す": split(tm, sec, 30, True),
    }
    V = {"J 業種3M上位40%か★（v76まで）": None}
    L = ["# テーマを細かく分けると良くなるか（自動生成）", "", f"合図 {len(df)} 回（日本株）。どれも自分を除いたテーマの強さ・3M上位40%か★。", "",
         "## テーマの数", ""]
    for k, gm in configs.items():
        ng = len({g for v in gm.values() for g in v})
        L.append(f"- {k}：グループ {ng}")
        v = np.nan_to_num(S2.ranks3(C, gm, loo_df=df, pos=pos), nan=-1.0)
        V[k] = (v > 0.6) | star
        print(k, ng, flush=True)
    S3v = np.nan_to_num(S1.at_signal(S2.ranks3(C, sec), df, pos, sec), nan=-1.0)
    V["J 業種3M上位40%か★（v76まで）"] = (S3v > 0.6) | star
    del C
    yv, yd = df["y"].to_numpy(), df["yd"].to_numpy()
    L += ["", "## (1) 残る合図の1回の損益：同じ月の平均との差％／残る割合", "", "| 方式 | 2008–19 | 2020–26 |", "|---|---|---|"]
    for k, kp in V.items():
        L.append(f"| {k} | " + " | ".join(f"{yd[kp & (yv >= a) & (yv < z)].mean() * 100:+.2f}／{(kp & (yv >= a) & (yv < z)).sum() / ((yv >= a) & (yv < z)).sum() * 100:.0f}%"
                                           for a, z in ((2008, 2020), (2020, 2027))) + " |")
    adr = np.nan_to_num(-np.abs(df["adr"].astype(float).to_numpy() - 2.5), nan=-99)
    RC_dl = RC.dl
    RC.dl = lambda tickers, adjusted=False: {t: prices[t] for t in tickers if t in prices}
    P = R2.portfolio_setup(df)
    RC.dl = RC_dl
    del prices
    base = "F0 自分を除いたテーマ3M上位40%か★（土台）"
    for slots in (10, 20):
        rng = np.random.default_rng(41)
        acc = {k: [] for k in V}
        for r in range(RUNS):
            drop = rng.random(len(df)) >= 0.25
            for k, kp in V.items():
                acc[k].append(S1.metrics(P["cal"], R2.sim(P, drop & kp, adr, slots)))
            print("slots", slots, "run", r, flush=True)
        L += ["", f"## (2) 運用 {slots}銘柄（年率％±標準誤差／最大の落ち込み％、{RUNS}通り）", "",
              "| 方式 | " + " | ".join(p[0] for p in PERIODS) + " | F0との差 2008–19 | F0との差 2020–26 | F0との差 2021–26 | F0に勝った年 |",
              "|---|" + "---|" * (len(PERIODS) + 4)]
        for k in V:
            cells = []
            for pn, *_ in PERIODS:
                c = np.array([m[pn][0] for m in acc[k]]); d = np.array([m[pn][1] for m in acc[k]])
                cells.append(f"{c.mean():.1f}±{c.std(ddof=1) / np.sqrt(RUNS):.1f}／{d.mean():.0f}")
            dd = []
            for pn in ("2008–19 作る", "2020–26 確かめる", "2021–26 テーマ期"):
                x = np.array([acc[k][i][pn][0] - acc[base][i][pn][0] for i in range(RUNS)])
                dd.append(f"{x.mean():+.2f}±{x.std(ddof=1) / np.sqrt(RUNS):.2f}")
            wins = sum(1 for Y in range(2008, 2027) if np.mean([m[Y][0] for m in acc[k]]) > np.mean([m[Y][0] for m in acc[base]]))
            L.append(f"| {k} | " + " | ".join(cells) + " | " + " | ".join(dd) + f" | {wins}/19 |")
        open(os.path.join(OUT, "strength3_summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
