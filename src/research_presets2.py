"""目的別「おすすめ」（デイトレ・中期・長期、日本株）に、あとから増えた信用の判定・後押し点を足すべきかの検証。

候補の要素は計算の前に固定（スイングで検証済みのものだけ。src/research_combo2.py の⑤と同じ定義）。区切りの数字は動かさない。
- 対象・買値・期間の測り方は research_presets.py と同じ。土台＝サイトの今の条件（index.html の PS）。信用の「避ける」は、外した形と外さない形の両方を見る。
- 差＝同じ日の、土台に合う銘柄どうしの比べ（要素あり − なし）。±でなく t（保有期間の重なりは Newey–West で直す）。
- 信用の要素は 2017年1月から。信用を使わない要素は 2001年からも見る。
- 合格：2017年からの全期間で |t|≥2、前半（2017–21）と後半（2022–26）・3期間（2017–19／2020–22／2023–26）のすべてで同じ向き。信用を使わない要素は 2001–16年も同じ向き。
- 並び順：今の順の上位と、後押し点を先にした順の上位を比べる。
- スイングは research/combo2_eval.md の⑤。スキャルピングは値幅と売買代金だけで選ぶ（上がる向きを見ていない）ので、値幅が変わるかだけを見る。
出力：research/presets2_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_presets as R1  # noqa: E402
import research_purpose as P  # noqa: E402
import research_purpose2 as P2  # noqa: E402
import research_splitcheck as SC  # noqa: E402

PR = [("2017–26", 2017, 2026), ("前半17–21", 2017, 2021), ("後半22–26", 2022, 2026), ("2017–19", 2017, 2019), ("2020–22", 2020, 2022), ("2023–26", 2023, 2026)]
OLD = ("2001–16", 2001, 2016)
DAY = f"h52 < 0.6 and adr >= 3 and not {R1.HOT}"
MID = "adr < 3 and judge >= 1 and h52 >= 0.95 and atrx < 10"
LONG = "adr < 3 and h52 >= 0.95 and wStage == 2 and mup == 1 and mCloud == 2 and atrx < 10"


def prep(q, tics, S, B, SP):
    q = q.reset_index(drop=True).copy()
    q["av"] = q["tv"] * 1e8 / q["close"]
    q = SC.add(q, tics, S, B, SP)
    s, b = q["sd"], q["bd"]
    q["have"] = s.notna()
    q["ng"] = (s >= 1) | (b >= 5)
    q["ok"] = (s >= .1) & (s < .2) & (b >= .5) & (b < 5)
    q["wk"] = ~q["ng"] & ((s == 0) | (s >= .3))
    q["st"], q["lo"] = q["secR3"] >= .6, q["secR3"] < .4
    q["hot"], q["mdn"], q["s1"] = q["d25"] >= 15, q["mup"] == 0, q["star"] == 1
    q["pt"] = q["s1"].astype(int) + q["st"] + q["ok"] - q["wk"] - q["lo"] - q["hot"] - q["mdn"]
    return q


EL = [("信用が「避ける」", "ng", 1), ("信用が追い風", "ok", 1), ("売残0.3〜1日分か0", "wk", 1), ("強い業種（上位40%）", "st", 0), ("弱い業種（下位40%）", "lo", 0), ("25日線から+15%以上", "hot", 0), ("★（月足の始まり）", "s1", 0),
      ("後押し点 +1以上", "p1", 1), ("後押し点 −1以下", "m1", 1), ("後押し点 −2以下", "m2", 1)]


def diff(q, k, y, lag):
    """同じ日の中での あり−なし と t（Newey–West）"""
    m = q[k].astype(float)
    n = int(m.sum())
    if n < 60 or n > len(q) - 60:
        return None
    a, b = m - m.groupby(q["date"]).transform("mean"), q[y] - q.groupby("date")[y].transform("mean")
    s2 = (a * a).sum()
    if s2 <= 0:
        return None
    be = (a * b).sum() / s2
    e = (a * (b - be * a)).groupby(q["date"]).sum().to_numpy()
    v = (e ** 2).sum() + 2 * sum((1 - i / (lag + 1)) * (e[i:] * e[:-i]).sum() for i in range(1, lag + 1) if i < len(e))
    se = max(v, 1e-12) ** .5 / s2
    return be, be / se, n


def test(q, y, lag, L, title):
    d = q[q[y].notna()].copy()
    a, b = np.nanpercentile(d[y], [.1, 99.7])
    d[y] = d[y].clip(a, b)
    d["x"] = d[y]                      # 土台に合う銘柄どうし
    d["p1"], d["m1"], d["m2"] = d["pt"] >= 1, d["pt"] <= -1, d["pt"] <= -2
    f = lambda z: f"{z[y].mean():+.2f}・{(z[y] > 0).mean() * 100:.0f}%（{len(z):,}）" if len(z) >= 60 else f"—（{len(z)}）"  # noqa: E731
    new = d["have"] & (d["date"] >= "2017-01-20")
    L += [f"### {title}", "", "成績そのもの：平均・勝率（数）", "", "| 組 | " + " | ".join(p[0] for p in PR) + f" | {OLD[0]} |", "|---|" + "---|" * 7]
    g0 = d[~d["ng"]]
    rows = [("土台（信用を見ない）", d, 0), ("サイトの今の条件（避けるを外す）" if y != "bo" else "避けるを外す", g0, 0), ("　うち 避ける", d[d["ng"]], 1), ("　後押し +1以上", g0[g0["pt"] >= 1], 1), ("　後押し 0", g0[g0["pt"] == 0], 1), ("　後押し −1以下", g0[g0["pt"] <= -1], 1),
            ("　追い風", g0[g0["ok"]], 1), ("　強い業種", g0[g0["st"]], 0), ("　弱い業種", g0[g0["lo"]], 0)]
    for n, z, cr in rows:
        w = z[new.reindex(z.index)]
        L.append(f"| {n} | " + " | ".join(f(w[w["y"].between(p, r)]) for _, p, r in PR) + f" | {'（信用）' if cr else f(z[z['y'] <= 2016])} |")
    L += ["", "差（同じ日の あり−なし、％）と t", "", "| 要素 | " + " | ".join(p[0] for p in PR) + f" | {OLD[0]} | 合格 |", "|---|" + "---|" * 8]
    for n, k, cr in EL:
        g = d if k == "ng" else g0
        w = g[new.reindex(g.index)]
        r = [diff(w[w["y"].between(p, q_)], k, y, lag) for _, p, q_ in PR]
        o = None if cr else diff(g[g["y"] <= 2016], k, y, lag)
        ok = all(r) and abs(r[0][1]) >= 2 and len({np.sign(z[0]) for z in r + ([o] if o else [])}) == 1
        c = lambda z: "—" if z is None else f"{z[0]:+.2f}（t{z[1]:+.1f}、{z[2]:,}）"  # noqa: E731
        L.append(f"| {n} | " + " | ".join(c(z) for z in r) + f" | {'（信用）' if cr else c(o)} | {'**合格**' if ok else '—'} |")
    # 並び順
    key, sg = {"bo": ("tv", -1), "f120": ("vol", 1), "f250": ("d25", -1)}[y]
    top = 5 if y == "bo" else 10
    w = g0[new.reindex(g0.index)].copy()
    w["z"] = w[y] - w.groupby("date")[y].transform("mean")
    w = w[w.groupby("date")["z"].transform("size") > top]
    L += ["", f"並び順：上位{top}の成績（かっこ内は、同じ日の条件に合う銘柄の平均との差±標準誤差）", "", "| 並び | " + " | ".join(p[0] for p in PR) + " |", "|---|" + "---|" * 6]
    base = w[key] * sg / (w[key].abs().max() + 1)
    for n, v in (("今の順", base), ("後押し点の高い順 → 今の順", -w["pt"] * 10 + base), ("追い風を先に → 今の順", -w["ok"].astype(int) * 10 + base), ("強い業種を先に → 今の順", -w["st"].astype(int) * 10 + base)):
        t = w[v.groupby(w["date"]).rank(method="first") <= top]
        c = []
        for _, p, r in PR:
            z = t[t["y"].between(p, r)]
            s = P.stat(z, "z", lag)
            c.append("—" if s is None else f"{z[y].mean():+.2f}・{(z[y] > 0).mean() * 100:.0f}%（{s[0]:+.2f}±{s[1]:.2f}）")
        L.append(f"| {n} | " + " | ".join(c) + " |")
    L.append("")


def main():
    from research_margin3 import load
    r = P.build("jp")
    D, M, tics = r["D"], r["M"], r["tics"]
    mc = P2.enrich(D, "jp", tics)
    last = pd.concat([D[["tic", "date", "close"]], M[["tic", "date", "close"]]]).sort_values("date").groupby("tic")["close"].last().reindex(range(len(tics))).to_numpy()
    M["mc"] = mc[M["tic"].to_numpy().astype(int)] * M["close"].to_numpy() / last[M["tic"].to_numpy().astype(int)]
    S, B = load()
    SP, _ = SC.splits(tics)
    L = ["# 目的別おすすめ × 信用・後押し点（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), "", f"日の表の最後 {D['date'].max().date()}、信用残の最後 {S.index.max().date()}", ""]
    D = D[(D["oc"].abs() < 50) & (D["ngap"].abs() < 50)]
    D, M = prep(D, tics, S, B, SP), prep(M[M["mc"] >= 300], tics, S, B, SP)
    test(D.query(DAY), "bo", 0, L, "デイトレ：前日の高値を超えたら買って引けで売る（%）")
    test(M.query(MID), "f120", 6, L, "中期：約6か月（%）")
    test(M.query(LONG), "f250", 12, L, "長期：約1年（%）")
    # スキャルピング：翌日の値幅が信用で変わるか
    q = D[(D["tv"] >= 100) & (D["adr"] >= 4) & D["have"] & (D["y"] >= 2017)]
    L += ["### スキャルピング：翌日の値幅（高値−安値、中央値 %）", "", "| 組 | " + " | ".join(p[0] for p in PR) + " |", "|---|" + "---|" * 6]
    for n, z in (("今の条件", q), ("避ける", q[q["ng"]]), ("追い風", q[q["ok"]]), ("それ以外", q[~q["ng"] & ~q["ok"]])):
        L.append(f"| {n} | " + " | ".join(f"{z[z['y'].between(a, b)]['rng'].median():.1f}（{z['y'].between(a, b).sum():,}）" for _, a, b in PR) + " |")
    # 値段が止まった銘柄（買収・TOB の発表後など）：ADR が極端に小さいものを外して、成績が悪くならないか
    L += ["", "### ADR が極端に小さい銘柄（買収の値段で止まった銘柄など）を外してよいか", "", "かっこ内は数。今も上場している銘柄だけなので、買収が成立して消えた銘柄は入っていない", ""]
    ru = P.build("us")
    U = ru["M"]
    mu = P2.enrich(U, "us", ru["tics"])
    lu = pd.concat([ru["D"][["tic", "date", "close"]], U[["tic", "date", "close"]]]).sort_values("date").groupby("tic")["close"].last().reindex(range(len(ru["tics"]))).to_numpy()
    iu = U["tic"].to_numpy().astype(int)
    U = U[mu[iu] * U["close"].to_numpy() / lu[iu] >= 10]
    per = [("2001–14", 2001, 2014), ("2015–19", 2015, 2019), ("2020–26", 2020, 2026)]
    L += ["| 組 | " + " | ".join(p[0] for p in per) + " |", "|---|---|---|---|"]
    for t, q, y in (("日本 中期", M.query(MID), "f120"), ("日本 長期", M.query(LONG), "f250"), ("米国 中期", U.query(R1.C["us"]["mid"]["F BでATR倍10未満"]), "f120"), ("米国 長期", U.query(R1.C["us"]["long"]["F CでATR倍10未満"]), "f250")):
        for n, z in (("すべて", q), ("ADR 0.4未満", q[q["adr"] < .4]), ("ADR 0.4〜0.6", q[q["adr"].between(.4, .6, inclusive="left")]), ("ADR 0.6〜0.8", q[q["adr"].between(.6, .8, inclusive="left")]), ("ADR 0.6以上だけ残す", q[q["adr"] >= .6])):
            c = []
            for _, a, b in per:
                w = z.loc[z["y"].between(a, b), y].dropna()
                c.append(f"{w.mean():+.1f}・{(w > 0).mean() * 100:.0f}%（{len(w):,}）" if len(w) >= 10 else f"—（{len(w)}）")
            L.append(f"| {t}：{n} | " + " | ".join(c) + " |")
    with open(os.path.join(P.OUT, "presets2_eval.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
