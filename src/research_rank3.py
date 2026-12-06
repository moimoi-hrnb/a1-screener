"""徹底検証の2回目：1回目（research_rank2）で「作る期間（2008–2019）」でいちばん良かった「ADR%だけ」を詰める。

1回目の結果（作る期間で選び、確かめる期間で確認）：ADR%だけ が 10銘柄・20銘柄とも最も良く、確かめる期間（2020–26）でも
今の見込みより年 +2.1〜2.7%。ただし合図1回ごとの平均損益（IC）は直近でほぼ差がない。そこで
(1) なぜ効くのか：ADR% の区分ごとに、1回の損益の平均・ばらつき・対数平均（複利で効く値）を期間別に出す
(2) ADR% の使い方の違いを比べる（選ぶのは今回も作る期間の成績で。確かめる期間は参考として見る）
    - ADR%だけ（区分の値）／ADR%の低い順（連続）／ADR% 2.5 に近い順／ADR%の区分＋過熱4つ／
      ADR%の区分で並べ、同じ区分の中は今の見込み／ADR%だけ・半減期5年／ADR%だけ・縮小50
    - 比べる相手：今の見込み、過熱4つだけ、ランダム
出力：research/rank3_summary.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_rank2 as R2  # noqa: E402

OUT = R2.OUT
RUNS = int(os.environ.get("RUNS", "40"))


def adr_bin_rank(df):
    lab = df["b_ADR%"].astype(str)
    return lab.map({"2〜3": 4, "〜2": 3, "3〜5": 2, "5〜8": 1, "8〜": 0}).fillna(2).to_numpy(float)


def main():
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    df["yr"] = df.groupby("mon")["ret"].rank(pct=True) - 0.5
    L = ["# 見込みの徹底検証 2回目：ADR% の使い方を詰める（自動生成）", ""]

    # (1) なぜ効くか
    L.append("## (1) ADR% の区分ごとの1回の損益（％）：平均／ばらつき（標準偏差）／対数平均（複利で効く値）／回数")
    L.append("")
    lr = np.log1p(df["ret"].clip(-0.99, None))
    per = [("2000–26", 2000, 2027), ("2008–19", 2008, 2020), ("2020–26", 2020, 2027)]
    L.append("| ADR% | " + " | ".join(p[0] for p in per) + " |")
    L.append("|---|" + "---|" * len(per))
    for b in ["〜2", "2〜3", "3〜5", "5〜8", "8〜"]:
        cells = []
        for _, a, z in per:
            m = (df["b_ADR%"] == b) & (df["y"] >= a) & (df["y"] < z)
            x = df.loc[m, "ret"]
            cells.append(f"{x.mean() * 100:+.1f}／{x.std() * 100:.1f}／{lr[m].mean() * 100:+.1f}／{len(x)}")
        L.append(f"| {b} | " + " | ".join(cells) + " |")
    L.append("")
    L.append("（損切り−25%・利食い+25%なので、値動きの荒い銘柄ほど早く−25%に届きやすい。ばらつきが大きいと、平均が同じでも複利では増えにくい）")
    L.append("")

    # (2) 方式
    scores = {}
    scores["今（縮小150・全特徴）"] = R2.walk(df, R2.METHODS["今（縮小150・全特徴）"])
    scores["ADR%だけ（区分の値）"] = R2.walk(df, dict(kind="add", feats=["ADR%"]))
    scores["ADR%だけ・半減期5年"] = R2.walk(df, dict(kind="add", feats=["ADR%"], half=5))
    scores["ADR%だけ・縮小50"] = R2.walk(df, dict(kind="add", feats=["ADR%"], shrink=50))
    scores["ADR%の低い順（連続）"] = -df["adr"].astype(float).fillna(99).to_numpy()
    scores["ADR% 2.5に近い順"] = -(df["adr"].astype(float) - 2.5).abs().fillna(99).to_numpy()
    scores["ADR%の区分＋過熱4つ"] = R2.walk(df, dict(kind="add", feats=R2.HOT))  # ADR% は過熱4つに含まれる
    tot = scores["今（縮小150・全特徴）"]
    scores["ADR%の区分→区分の中は今の見込み"] = adr_bin_rank(df) * 100 + np.nan_to_num(tot, nan=-50)
    scores["過熱4つだけ"] = scores.pop("ADR%の区分＋過熱4つ")
    scores["ランダム"] = np.random.default_rng(5).random(len(df))

    L.append("## (2) 合図1回ごとの IC（×100、t 値）")
    L.append("")
    L.append("| 方式 | " + " | ".join(p[0] for p in R2.PER) + " |")
    L.append("|---|" + "---|" * len(R2.PER))
    for k, s in scores.items():
        t, _ = R2.ic_table(df, s)
        L.append(f"| {k} | " + " | ".join(f"{v[0] * 100:+.1f}（t {v[1]:+.1f}）" for v in t.values()) + " |")
    L.append("")
    with open(os.path.join(OUT, "rank3_summary.md"), "w") as fh:
        fh.write("\n".join(L))

    P = R2.portfolio_setup(df)
    keys = {k: np.nan_to_num(np.asarray(s, float), nan=-99) for k, s in scores.items()}
    for slots in (10, 20):
        rng = np.random.default_rng(23)  # 1回目と違う外し方
        acc = {k: [] for k in keys}
        for r in range(RUNS):
            keep = rng.random(len(P["T"])) >= 0.25
            for k, key in keys.items():
                acc[k].append(R2.metrics(P["cal"], R2.sim(P, keep, key, slots)))
            print("slots", slots, "run", r, flush=True)
        base, rnd = acc["今（縮小150・全特徴）"], acc["ランダム"]
        L.append(f"## (3) 運用 {slots}銘柄（年率％±標準誤差／最大の落ち込み％、{RUNS}通り）")
        L.append("")
        L.append("| 方式 | " + " | ".join(p[0] for p in R2.PER) + " | 今との差 作る期間 | 今との差 確かめる期間 | ランダムとの差 全期間 | 今に勝った年 |")
        L.append("|---|" + "---|" * (len(R2.PER) + 4))
        for k in keys:
            cells = []
            for pn, *_ in R2.PER:
                c = np.array([m[pn][0] for m in acc[k]]); d = np.array([m[pn][1] for m in acc[k]])
                cells.append(f"{c.mean():.1f}±{c.std(ddof=1) / np.sqrt(RUNS):.1f}／{d.mean():.0f}")
            dd = []
            for ref, pn in ((base, "2008–19（作る期間）"), (base, "2020–26（確かめる期間）"), (rnd, "2008–26")):
                x = np.array([acc[k][i][pn][0] - ref[i][pn][0] for i in range(RUNS)])
                dd.append(f"{x.mean():+.2f}±{x.std(ddof=1) / np.sqrt(RUNS):.2f}")
            wins = sum(1 for Y in range(2008, 2027) if np.mean([m[Y][0] for m in acc[k]]) > np.mean([m[Y][0] for m in base]))
            L.append(f"| {k} | " + " | ".join(cells) + " | " + " | ".join(dd) + f" | {wins}/19 |")
        L.append("")
        L.append(f"単年の損益％（{slots}銘柄）")
        L.append("| 方式 | " + " | ".join(str(Y) for Y in range(2008, 2027)) + " |")
        L.append("|---|" + "---|" * 19)
        for k in keys:
            L.append(f"| {k} | " + " | ".join(f"{np.mean([m[Y][0] for m in acc[k]]):+.0f}" for Y in range(2008, 2027)) + " |")
        L.append("")
        with open(os.path.join(OUT, "rank3_summary.md"), "w") as fh:
            fh.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
