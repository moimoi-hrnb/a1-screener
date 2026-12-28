"""サイトの「おすすめ」ボタンの条件と順番の確かめ（docs/index.html の recNo・recCmp と同じ。片方だけ変えない）。

GitHub Actions（research_pick.yml）から実行。結果は research/pick_summary.md（集計した数字だけ）。
- 合図は research/rank_trades.json（A1 の買う候補の最初の日、翌朝の寄りで買う。売り方・費用は今の A1 と同じ）。
  サイトと同じく、日本株は時価総額1000億円未満で★なし、米国株は恐怖指数40未満の日を先に除く。
- 保有数の制限は付けない。同じ日に出た候補どうしで「おすすめ」「外した候補」「1位」を比べる。
外す条件
  日本株  月足パラボリックも月足の雲も上向きでない／ADR 8%以上／ATR倍 10以上／当日 +10%以上／出来高 5倍以上／信用の判定が「避ける」
  米国株  月足パラボリックも月足の雲も上向きでない／週足が Stage 2 でない／ADR 8%以上
（米国株の「AVWAP の安値の帯の上だけ」は、ほかの条件のあとでは約27,000回のうち16回しか変わらないので入れない）
順番
  日本株  ★ → ADR が 2.5% に近い（v172：信用の追い風を先にするのはやめた。効果は株式分割による見かけのものだった：research/purpose_split.md）
  米国株  ATR倍が高い
信用残は2016年12月から。それより前は信用の条件なしで見る。差の±は月ごとに束ねた標準誤差。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
PL = [("全期間", 2000, 2100), ("2000–14", 2000, 2014), ("2015–19", 2015, 2019), ("2020–26", 2020, 2026), ("2023–26", 2023, 2026)]
PM = [("2017–26", 2017, 2100), ("2017–19", 2017, 2019), ("2020–22", 2020, 2022), ("2023–26", 2023, 2026)]


def signals(m):
    d = pd.DataFrame(json.load(open(os.path.join(OUT, "rank_trades.json")))[m]).drop_duplicates(["tic", "date"])
    a = pd.DataFrame(json.load(open(os.path.join(OUT, "avwap_trades.json")))[m]).drop_duplicates(["tic", "date"])[["tic", "date", "lp"]]
    d = d.merge(a, on=["tic", "date"], how="left")
    d["y"], d["mon"], d["r"] = d["date"].str[:4].astype(int), d["date"].str[:7], d["ret"] * 100
    d["star"] = d["star"].fillna(False).astype(bool)
    d["up_m"] = (d["mpA"].fillna(0) > 0) | (d["mpB"].fillna(0) > 0)
    if m == "jp":
        d = d[~((d["mcap"] < 1000) & ~d["star"])]
    else:
        f = pd.read_csv(os.path.join(OUT, "fear_history.csv"))
        f = f.set_index(f.columns[0])[f.columns[1]]
        d = d[~(d["date"].map(f) < 40)]
    return d.reset_index(drop=True)


def credit(d):
    """合図の日に分かっていた信用残の判定（research_margin6 と同じ：申込日から5日後に使えるとする）。"""
    import research_margin5 as M5
    import research_margin6 as M6
    from research_margin3 import load
    from research_margin4 import dl_all
    S, B = load()
    pr = dl_all([f"{c}.T" for c in S.columns])
    C, V = (pd.DataFrame({t[:-2]: p[k] for t, p in pr.items() if p is not None and len(p)}).sort_index().astype("float64") for k in ("close", "volume"))
    k = C.index >= "2015-06-01"
    C, V = C[k], V[k]
    cols = [c for c in S.columns if c in C.columns]
    S, B = S[cols].astype(float), B[cols].astype(float)
    g = d[d["date"] >= "2017-01-20"].reset_index(drop=True)
    # 信用残は当時の株数のまま、Yahoo の過去の出来高は分割後の株数。出来高を当時の株数に戻す（research_splitcheck.py。戻さないと、あとで分割した銘柄が「追い風」に見える）
    import research_splitcheck as SC
    SP, _ = SC.splits([f"{c}.T" for c in cols])
    for c in cols:
        for d_, r_ in SP.get(f"{c}.T", pd.Series(dtype=float)).items():
            V.loc[V.index < d_, c] /= float(r_)
    X = M5.state_at(S, B, V.rolling(20, min_periods=15).mean(), C.rolling(50, min_periods=40).mean(), C, g["date"], [t[:-2] for t in g["tic"]])
    g["cr"] = M6.verdict(X).where(X["sd"].notna() & (X["s"] + X["b"] > 0), "").to_numpy()
    print("信用あり", (g["cr"] != "").mean(), g["cr"].value_counts().to_dict())
    return g


def cell(q, col="x"):
    if len(q) < 30:
        return f"—（{len(q)}回）"
    e = q[col] - q[col].mean()
    se = e.groupby(q["mon"]).sum().pow(2).sum() ** .5 / len(q)
    return f"{q['r'].mean():+.1f}%・勝{(q['r'] > 0).mean() * 100:.0f}%（差 {q[col].mean():+.1f}±{se:.1f}、{len(q)}回）"


def table(d, per, rules, L, title):
    """rules：名前 →（残す条件、順番のキー（小さいほど上））"""
    d = d.copy()
    d["n"] = d.groupby("date")["r"].transform("size")
    d["x"] = d["r"] - d.groupby("date")["r"].transform("mean")
    d["tie"] = np.random.default_rng(1).random(len(d)) * 1e-6
    e = d[d["n"] >= 2]
    L += [f"### {title}", "", "| 形 | " + " | ".join(p[0] for p in per) + " |", "|---|" + "---|" * len(per)]

    def row(n, m, q=e):
        L.append(f"| {n} | " + " | ".join(cell(q[m & q["y"].between(a, b)]) for _, a, b in per) + " |")
    row("候補すべて", e["r"].notna())
    for n, (keep, key) in rules.items():
        k = keep(e)
        row(f"{n}：おすすめ", k)
        row(f"{n}：外した候補", ~k)
        t = e[k].copy()
        t["k"] = key(t) + t["tie"]
        t["rk"] = t.groupby("date")["k"].rank(method="first")
        t["m"] = t.groupby("date")["k"].transform("size")
        row(f"{n}：おすすめの1位", t["rk"] == 1, t)
        t2 = t[t["m"] >= 2].copy()
        t2["x"] = t2["r"] - t2.groupby("date")["r"].transform("mean")
        row(f"{n}：おすすめが2つ以上の日の1位（差はおすすめの平均と）", t2["rk"] == 1, t2)
    L.append("")


def main():
    L = ["# サイトの「おすすめ」の条件と順番の確かめ（自動生成）", "", (__doc__ or "").split("\n", 2)[2], "", "差＝同じ日の候補の平均との差（同じ日に2つ以上出た日だけ）。", ""]
    jp, us = signals("jp"), signals("us")
    ok = lambda d: d["up_m"] & (d["adr"] < 8) & ~(d["atrx"] >= 10) & (d["up"] < 10) & ~(d["vol"] >= 5)  # noqa: E731
    adr = lambda d: (d["adr"] - 2.5).abs()  # noqa: E731
    L.append("## 日本株")
    table(jp, PL, {"信用なし": (ok, lambda d: (~d["star"]) * 100 + adr(d))}, L, "2000年から（信用の条件なし）")
    if "--no-credit" not in sys.argv:
        g = credit(jp)
        ng, up = (lambda d: d["cr"] == "ng"), (lambda d: d["cr"] == "ok")
        table(g, PM, {"信用なし": (ok, lambda d: (~d["star"]) * 100 + adr(d)),
                      "サイトの形（避けるを外す・★→ADR）": (lambda d: ok(d) & ~ng(d), lambda d: (~d["star"]) * 100 + adr(d)),
                      "追い風を先に（避けるを外す・追い風→★→ADR）": (lambda d: ok(d) & ~ng(d), lambda d: (~up(d)) * 1e4 + (~d["star"]) * 100 + adr(d)),
                      "★→追い風→ADR": (lambda d: ok(d) & ~ng(d), lambda d: (~d["star"]) * 1e4 + (~up(d)) * 100 + adr(d)),
                      "追い風だけ": (lambda d: ok(d) & up(d), lambda d: (~d["star"]) * 100 + adr(d))}, L, "2017年から（信用の条件あり）")
    L.append("## 米国株")
    u = lambda d: d["up_m"] & (d["wst"] == 2) & (d["adr"] < 8)  # noqa: E731
    at = lambda d: -d["atrx"].fillna(0)  # noqa: E731
    table(us, PL, {"サイトの形（ATR倍の順）": (u, at), "上げ%の順": (u, lambda d: -d["up"]),
                   "AVWAP の安値の帯の上だけを足す": (lambda d: u(d) & ~d["lp"].isin(["中", "下"]), at)}, L, "2000年から")
    s = "\n".join(L)
    if "--no-credit" not in sys.argv:
        with open(os.path.join(OUT, "pick_summary.md"), "w", encoding="utf-8") as f:
            f.write(s + "\n")
    print(s)


if __name__ == "__main__":
    main()
