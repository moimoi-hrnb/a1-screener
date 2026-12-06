"""徹底検証の3回目：「ADR% 2.5に近い順」に ATR倍（50日線からの離れ＝伸びすぎ）を加えると良くなるか。

選び方は今回も「作る期間（2008–2019）」の成績。確かめる期間（2020–2026）は確認用。外し方は1・2回目と別（乱数 37）。
(1) ATR倍の区分ごとの1回の損益：平均／ばらつき／対数平均（複利で効く値）／回数（全体と、ADR% 2〜5 の銘柄だけ）
(2) 方式：ADR% 2.5に近い順（今のサイト）／＋ATR倍10・7・5以上を後ろへ／＋ATR倍を少し・強く減点／
    ADR%とATR倍の区分（足し算、毎年作り直し）／ATR倍だけ／比べる相手：前の見込み（9つ）、ランダム
出力：research/rank4_summary.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_rank2 as R2  # noqa: E402

OUT = R2.OUT
RUNS = int(os.environ.get("RUNS", "40"))


def bin_table(df, mask, L, title):
    lr = np.log1p(df["ret"].clip(-0.99, None))
    per = [("2000–26", 2000, 2027), ("2008–19", 2008, 2020), ("2020–26", 2020, 2027)]
    L += [f"#### {title}", "", "| ATR倍 | " + " | ".join(p[0] for p in per) + " |", "|---|" + "---|" * len(per)]
    for b in ["〜2", "2〜4", "4〜7", "7〜10", "10〜"]:
        cells = []
        for _, a, z in per:
            m = mask & (df["b_ATR倍"] == b) & (df["y"] >= a) & (df["y"] < z)
            x = df.loc[m, "ret"]
            cells.append("—" if len(x) < 30 else f"{x.mean() * 100:+.1f}／{x.std() * 100:.1f}／{lr[m].mean() * 100:+.1f}／{len(x)}")
        L.append(f"| {b} | " + " | ".join(cells) + " |")
    L.append("")


def main():
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    df["yr"] = df.groupby("mon")["ret"].rank(pct=True) - 0.5
    L = ["# 見込みの徹底検証 3回目：ADR% に ATR倍を加えるか（自動生成）", "",
         "## (1) ATR倍の区分ごとの1回の損益（％）：平均／ばらつき／対数平均（複利で効く値）／回数", ""]
    bin_table(df, np.ones(len(df), bool), L, "合図すべて")
    adr = df["adr"].astype(float)
    bin_table(df, ((adr >= 2) & (adr < 5)).to_numpy(), L, "ADR% 2〜5 の合図だけ（ADR%の影響を除いて見る）")

    d25 = -(adr - 2.5).abs().fillna(99).to_numpy()
    atrx = df["atrx"].astype(float).fillna(0).to_numpy()
    scores = {
        "ADR% 2.5に近い順（今のサイト）": d25,
        "＋ATR倍10以上を後ろへ": d25 - 100 * (atrx >= 10),
        "＋ATR倍7以上を後ろへ": d25 - 100 * (atrx >= 7),
        "＋ATR倍5以上を後ろへ": d25 - 100 * (atrx >= 5),
        "＋ATR倍を少し減点（距離＋0.1×ATR倍）": d25 - 0.1 * np.maximum(atrx, 0),
        "＋ATR倍を強く減点（距離＋0.3×ATR倍）": d25 - 0.3 * np.maximum(atrx, 0),
        "ADR%とATR倍の区分（足し算）": R2.walk(df, dict(kind="add", feats=["ADR%", "ATR倍"])),
        "ATR倍だけ": R2.walk(df, dict(kind="add", feats=["ATR倍"])),
        "前の見込み（9つの足し算）": R2.walk(df, R2.METHODS["今（縮小150・全特徴）"]),
        "ランダム": np.random.default_rng(5).random(len(df)),
    }
    L += ["## (2) 合図1回ごとの IC（×100、t 値）", "", "| 方式 | " + " | ".join(p[0] for p in R2.PER) + " |", "|---|" + "---|" * len(R2.PER)]
    for k, s in scores.items():
        t, _ = R2.ic_table(df, s)
        L.append(f"| {k} | " + " | ".join(f"{v[0] * 100:+.1f}（t {v[1]:+.1f}）" for v in t.values()) + " |")
    L.append("")
    open(os.path.join(OUT, "rank4_summary.md"), "w").write("\n".join(L))

    P = R2.portfolio_setup(df)
    keys = {k: np.nan_to_num(np.asarray(s, float), nan=-99) for k, s in scores.items()}
    base_k = "ADR% 2.5に近い順（今のサイト）"
    for slots in (10, 20):
        rng = np.random.default_rng(37)
        acc = {k: [] for k in keys}
        for r in range(RUNS):
            keep = rng.random(len(P["T"])) >= 0.25
            for k, key in keys.items():
                acc[k].append(R2.metrics(P["cal"], R2.sim(P, keep, key, slots)))
            print("slots", slots, "run", r, flush=True)
        base, rnd = acc[base_k], acc["ランダム"]
        L += [f"## (3) 運用 {slots}銘柄（年率％±標準誤差／最大の落ち込み％、{RUNS}通り）", "",
              "| 方式 | " + " | ".join(p[0] for p in R2.PER) + " | 今のサイトとの差 作る期間 | 今のサイトとの差 確かめる期間 | ランダムとの差 全期間 | 今のサイトに勝った年 |",
              "|---|" + "---|" * (len(R2.PER) + 4)]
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
        open(os.path.join(OUT, "rank4_summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
