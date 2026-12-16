"""v149 検証：サイトの「先」（先導株）の今の定義そのままで、A1 の合図の成績が変わるか（日本株・東証33業種）。

サイトの定義（src/run.py の sectors）：
  業種の中で 売買代金20日平均が中央値以上 の銘柄のうち、63日騰落率の上位3銘柄＝先導株
  強い業種＝業種の63日騰落率の中央値が、全業種の上位30%（v148 の濃い「先」）
値はすべて合図の日の終値まで（先読みなし）。業種は5銘柄以上の日だけ。
比べ方：同じ月の合図の平均との差（yd、%）で、先導株 − それ以外 ± 標準誤差（同じ月の合図をひとかたまりに）。
  (a) 全部の合図 (b) 強い業種の合図の中だけ (c) それ以外の業種の中だけ
期間：2008–14／2015–19／2020–22／2023–26 と全期間。
テーマ（ETF のテーマ・分野テーマ(新)）は、構成銘柄の過去の記録が無い（または年1回）ので、ここでは業種だけ。
出力：research/lead2_summary.md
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

ROOT = R2.ROOT
OUT = R2.OUT
PERS = [("2008–14", "2008", "2015"), ("2015–19", "2015", "2020"), ("2020–22", "2020", "2023"), ("2023–26", "2023", "2027"),
        ("全期間 2008–26", "2008", "2027")]


def cdiff(y, m, month):
    """サインあり − なし と、月ごとのかたまりの標準誤差"""
    y1, y0 = y[m], y[~m]
    if len(y1) < 20 or len(y0) < 20:
        return None

    def cse(v, mo):
        e = (v - v.mean()).groupby(mo).sum()
        return float((e ** 2).sum()) / len(v) ** 2
    se = np.sqrt(cse(y1, month[m]) + cse(y0, month[~m]))
    return float(y1.mean() - y0.mean()), float(se), int(len(y1)), int(len(y0))


def main():
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    df = df[df["date"] >= "2008-01-01"].reset_index(drop=True)
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    sec = {f"{c}.T": s for c, s in zip(uni["code"], uni["sector"].fillna("")) if s}
    tick = sorted(set(sec) | set(df["tic"]))
    prices = RC.dl(tick)
    print("signals", len(df), "prices", len(prices), flush=True)
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    C = C[C.index >= "2007-01-01"].astype("float32")
    V = pd.DataFrame({t: p["volume"] for t, p in prices.items()}).reindex(C.index).astype("float32")
    r63 = C / C.shift(63) - 1
    tv20 = (C * V).rolling(20, min_periods=10).mean()
    dts = pd.to_datetime(df["date"])
    pos = C.index.searchsorted(dts, side="right") - 1
    g = pd.Series({t: sec.get(t, "") for t in C.columns})
    lead, strong = np.zeros(len(df), bool), np.zeros(len(df), bool)
    have = np.zeros(len(df), bool)
    cache = {}
    for i, (p, t) in enumerate(zip(pos, df["tic"])):
        if p < 63 or t not in C.columns or not sec.get(t):
            continue
        if p not in cache:
            x = pd.DataFrame({"r": r63.iloc[p], "tv": tv20.iloc[p], "g": g}).dropna()
            x = x[x["g"] != ""]
            n = x.groupby("g").size()
            x = x[x["g"].isin(n[n >= 5].index)]
            med = x.groupby("g")["r"].median()
            rk = med.rank(ascending=False, pct=True)   # 1位が小さい
            st = set(rk[rk <= 0.3].index)
            ld = set()
            for gg, y in x.groupby("g"):
                y = y[y["tv"] >= y["tv"].median()].sort_values("r", ascending=False).head(3)
                ld |= set(y.index)
            cache[p] = (ld, st)
        ld, st = cache[p]
        have[i] = True
        lead[i] = t in ld
        strong[i] = sec[t] in st
    print("have", int(have.sum()), "lead", int(lead.sum()), "strong", int(strong.sum()), flush=True)
    y = df["yd"].astype(float) * 100
    month = df["date"].str[:7]
    yr = df["date"].str[:4]
    L = ["# サイトの「先」（先導株）の検証（業種、自動生成）", "",
         "定義はサイトと同じ：業種の中で売買代金20日平均が中央値以上の銘柄のうち、63日騰落率の上位3つ＝先導株。"
         "強い業種＝業種の63日騰落率の中央値が全業種の上位30%。値は合図の日の終値まで。",
         "値＝同じ月の合図の平均との差（％、決済までの1回の損益）の、先導株 − それ以外 ± 標準誤差（同じ月の合図をひとかたまり）（先導株の回数／それ以外の回数）。", "",
         f"合図 {int(have.sum())} 回のうち 先導株 {int(lead[have].sum())} 回（{lead[have].mean() * 100:.0f}%）、"
         f"強い業種の先導株 {int((lead & strong)[have].sum())} 回（{(lead & strong)[have].mean() * 100:.0f}%）。", "",
         "| 比べるもの | " + " | ".join(p[0] for p in PERS) + " |", "|---|" + "---|" * len(PERS)]
    rows = [("(a) 全部の合図：先導株 − それ以外", have, lead),
            ("(b) 強い業種の合図の中：先導株 − それ以外", have & strong, lead),
            ("(c) 強い業種以外の合図の中：先導株 − それ以外", have & ~strong, lead),
            ("(参考) 強い業種の先導株 − 全部のそれ以外", have, lead & strong),
            ("(参考) 強い業種 − それ以外の業種（先導かどうかは問わない）", have, strong)]
    out = {}
    for name, base, flag in rows:
        cells = []
        for pn, a, z in PERS:
            sub = base & (yr >= a).to_numpy() & (yr < z).to_numpy()
            r = cdiff(y[sub], pd.Series(flag[sub], index=y[sub].index), month[sub])
            cells.append("—" if r is None else f"{r[0]:+.1f}±{r[1]:.1f}（{r[2]}／{r[3]}）")
            out.setdefault(name, {})[pn] = r
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L.append("")
    # まとめ（機械的に）
    b = out["(b) 強い業種の合図の中：先導株 − それ以外"]
    sg = [np.sign(b[p[0]][0]) for p in PERS[:4] if b[p[0]]]
    allr = b[PERS[4][0]]
    verdict = (f"比べられた{len(sg)}つの期間とも同じ向き" if len(set(sg)) == 1 else f"比べられた{len(sg)}つの期間で向きが変わる") + (
        f"、全期間 {allr[0]:+.1f}±{allr[1]:.1f}（{'はっきりした差' if abs(allr[0]) >= 2 * allr[1] else 'はっきりした差はない'}）" if allr else "")
    L += ["## まとめ", "", f"- 強い業種の中で先導株かどうか：{verdict}。", ""]
    open(os.path.join(OUT, "lead2_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
