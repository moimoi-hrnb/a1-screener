"""目的別「おすすめ」5つの条件と順番の確かめ（docs/index.html の PS と同じ。片方だけ変えない）。

GitHub Actions（research_purpose.yml）から実行。結果は research/presets_summary.md（集計した数字だけ）。
- 対象・日の選び方・買値は research_purpose.py と同じ。中期・長期は、その時点の時価総額が 日本株300億円以上・米国株100億ドル以上の銘柄だけ
  （今も上場している銘柄しか無いので、小さい銘柄を入れると「小さい株が大きくなった」ものばかり拾う）。
- 信用の「避ける」は、出来高を当時の株数に戻してから判定する（research_splitcheck.py：戻さないと、あとで分割した銘柄が「追い風」に見える）。
- 並び順は、2014年までで上位の成績がいちばん良いものを選び、2015年以降で確かめる。
- 差＝同じ日の全銘柄の平均との差。±は標準誤差。費用（手数料・値段のずれ）は引いていない。
- スイング（A1 の買う候補）は research_pick.py。
- サイトの中期・長期は、このほかに ADR 0.6%未満（買収で値段が止まった銘柄）を外す（v181。成績は変わらない。research_presets2.py）。
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_purpose as P  # noqa: E402
import research_purpose2 as P2  # noqa: E402
import research_splitcheck as SC  # noqa: E402

HOT = "(d25 >= 12 or tvr >= 3.5 or up >= 3 or vol >= 2.2)"
OK = "not (cr == 3)"
C = {
    "jp": {
        "day": {"A 高値から40%以上下・ADR3以上・過熱でない": f"h52 < 0.6 and adr >= 3 and not {HOT}", "B Aの30%以上下": f"h52 < 0.7 and adr >= 3 and not {HOT}", "C ADR4以上・過熱でない": f"adr >= 4 and not {HOT}",
                "D Aで50日線の下": f"h52 < 0.6 and adr >= 3 and atrx < 0 and not {HOT}", "E 過熱の銘柄（避ける側）": HOT},
        "mid": {"A 低ADR・スタンバイか合図・避けるを除く": f"adr < 3 and judge >= 1 and {OK}", "B 低ADR・高値の近く・週足2・月足上向き・強い業種・避けるを除く": f"adr < 3 and h52 >= 0.95 and wStage == 2 and mup == 1 and secR3 >= 0.6 and {OK}",
                "C 低ADR・スタンバイか合図・高値の近く・避けるを除く": f"adr < 3 and judge >= 1 and h52 >= 0.95 and {OK}", "D 低ADR・スタンバイか合図・月足上向き・週足2・避けるを除く": f"adr < 3 and judge >= 1 and mup == 1 and wStage == 2 and {OK}",
                "F CでATR倍10未満": f"adr < 3 and judge >= 1 and h52 >= 0.95 and atrx < 10 and {OK}"},
        "long": {"A 低ADR・高値の近く・週足2・月足上向き・避けるを除く": f"adr < 3 and h52 >= 0.95 and wStage == 2 and mup == 1 and {OK}", "B 低ADR・月足雲の上・200日線の上・安値帯の上・避けるを除く": f"adr < 3 and mCloud == 2 and u200 == 1 and lp == 2 and {OK}",
                 "C Aで月足雲の上": f"adr < 3 and h52 >= 0.95 and wStage == 2 and mup == 1 and mCloud == 2 and {OK}", "D Aで売買代金5億円以上": f"adr < 3 and h52 >= 0.95 and wStage == 2 and mup == 1 and tv >= 5 and {OK}",
                 "F CでATR倍10未満": f"adr < 3 and h52 >= 0.95 and wStage == 2 and mup == 1 and mCloud == 2 and atrx < 10 and {OK}", "G CでATR倍7未満": f"adr < 3 and h52 >= 0.95 and wStage == 2 and mup == 1 and mCloud == 2 and atrx < 7 and {OK}"},
    },
    "us": {
        "day": {"A 高値から40%以上下・ADR3以上・過熱でない": f"h52 < 0.6 and adr >= 3 and not {HOT}", "B Aの30%以上下": f"h52 < 0.7 and adr >= 3 and not {HOT}", "C ADR4以上・過熱でない": f"adr >= 4 and not {HOT}", "D Aで50日線の下": f"h52 < 0.6 and adr >= 3 and atrx < 0 and not {HOT}", "E A1の合図（避ける側）": "judge == 4"},
        "mid": {"A 月足上向き・高値の近く・強い業種": "mup == 1 and h52 >= 0.95 and secR3 >= 0.6", "B Aで週足2": "mup == 1 and wStage == 2 and h52 >= 0.95 and secR3 >= 0.6", "C スタンバイか合図": "judge >= 1", "D スタンバイか合図・ADR5未満": "judge >= 1 and adr < 5", "F BでATR倍10未満": "mup == 1 and wStage == 2 and h52 >= 0.95 and secR3 >= 0.6 and atrx < 10"},
        "long": {"A 月足上向き・週足2・高値の近く・強い業種": "mup == 1 and wStage == 2 and h52 >= 0.95 and secR3 >= 0.6", "B 月足上向き・週足2": "mup == 1 and wStage == 2", "C スタンバイか合図・月足上向き・週足2": "judge >= 1 and mup == 1 and wStage == 2", "D Aで月足雲の上": "mup == 1 and wStage == 2 and h52 >= 0.95 and secR3 >= 0.6 and mCloud == 2", "F CでATR倍10未満": "judge >= 1 and mup == 1 and wStage == 2 and atrx < 10"},
    },
}
# サイトの並び順（条件の記号 → 項目と向き。1＝小さい順、-1＝大きい順）
SITE = {"デイ": {"A": ("tv", -1)}, "中期": {"C": ("vol", 1), "F": ("vol", 1), "B": ("r20", -1)}, "長期": {"C": ("d25", -1), "F": ("d25", -1), "G": ("d25", -1)}}
ORD = ["adr", "atrx", "tv", "rs", "h52", "d25", "r20", "secR3", "vcs10", "mc", "vol", "tvr", "up"]


def txt(z, y, lag, ref="x"):
    s = P.stat(z, ref, lag)
    return "—" if s is None else f"{z[y].mean():+.2f}・{(z[y] > 0).mean() * 100:.0f}%（{s[0]:+.2f}±{s[1]:.2f}）"


def test(d, y, lag, R, top, L, title):
    d = d[d[y].notna()].copy()
    a, b = np.nanpercentile(d[y], [.1, 99.7])
    d[y] = d[y].clip(a, b)
    d["x"] = d[y] - d.groupby("date")[y].transform("mean")
    nd = d["date"].nunique()
    L += [f"### {title}", "", "平均・勝率（差±標準誤差）", "", "| 条件 | " + " | ".join(p[0] for p in P.PER) + " | 1日の数 | 全体を上回った年 |", "|---|" + "---|" * 6]
    row = lambda n, q, ref="x": L.append(f"| {n} | " + " | ".join(txt(q[q["y"].between(p, r)], y, lag, ref) for _, p, r in P.PER) + f" | {len(q) / nd:.1f} | {(q.groupby('y')[ref].mean() > 0).sum()}／{q['y'].nunique()} |")  # noqa: E731
    row("すべて", d)
    for n, e in R.items():
        q = d.query(e).copy()
        row(n, q)
        if n[0] == "E":
            continue
        q["z"] = q[y] - q.groupby("date")[y].transform("mean")   # 並びの効果＝同じ条件の中での差
        sc = []
        for f in ORD:
            for sg in (1, -1):
                rk = (q[f] * sg).groupby(q["date"]).rank(method="first")
                w = q[(rk <= top) & (q.groupby("date")["z"].transform("size") > top)]
                s = P.stat(w[w["y"] <= 2014], "z", lag)
                if s:
                    sc.append((s[0], f, sg, w))
        sc.sort(key=lambda t: -t[0])
        site = SITE.get(title[:2], {}).get(n[0])   # サイトの並び順は、上位3つに入らなくても必ず出す
        for s_, f, sg, w in sc[:3] + [z for z in sc[3:] if (z[1], z[2]) == site]:
            row(f"　{n[0]} の中で {f} が{'小さい' if sg == 1 else '大きい'}順の上位{top}（差は同じ条件の平均と）", w, "z")
    L.append("")


def scalp(m, r, L):
    fn = os.path.join(P.CACHE, f"{m}_5m.pkl")
    if not os.path.exists(fn):
        L += ["5分足なし", ""]
        return
    A5, D, tics = pickle.load(open(fn, "rb")), r["D"], r["tics"]
    cal = np.sort(A5["d"].unique())
    Q = D[D["date"] >= pd.Timestamp(cal[0]) - pd.Timedelta(days=6)]
    k = np.searchsorted(cal, Q["date"].to_numpy(), side="right")
    Q = Q[k < len(cal)].copy()
    Q["d"] = cal[k[k < len(cal)]]
    X = Q.merge(A5, on=["tic", "d"])
    X = X[X["n5"] >= (45 if m == "jp" else 60)]
    t = (30, 100, 200) if m == "jp" else (200, 500, 1000)
    L += [f"### スキャルピング：5分足（直近60日のうち{X['d'].nunique()}日）", "", "中央値。並びは条件を満たす銘柄の上位10", "", "| 条件・並び | 5分の値幅 | 5分の売買代金 | 値幅−往復2ティック | 翌日の値幅 | 寄り→引け | 1日の数 |", "|---|---|---|---|---|---|---|"]

    def row(n, q):
        if len(q):
            L.append(f"| {n} | {q['rg5'].median():.3f}% | {q['tv5'].median():.2f} | {(q['rg5'] - 2 * q['tick']).median():+.3f}% | {q['rng'].median():.1f}% | {q['oc'].mean():+.2f}% | {len(q) / X['d'].nunique():.1f} |")
    row("すべて", X)
    for v in t:
        q = X[(X["tv"] >= v) & (X["adr"] >= 4)].copy()
        row(f"売買代金{v}以上・ADR4以上", q)
        q["a"], q["b"] = q["adr"].clip(upper=8), np.log(q["tv"])
        q["mix"] = q["a"].groupby(q["d"]).rank(pct=True) + q["b"].groupby(q["d"]).rank(pct=True)
        for f in ("adr", "tv", "tv1", "vol", "mix"):
            row(f"　{'ADRと売買代金の順位の和' if f == 'mix' else f} が大きい順の上位10", q[q[f].groupby(q["d"]).rank(ascending=False, method="first") <= 10])
    L.append("")
    v = t[1]
    d = D[(D["rng"] < 60)]
    L += ["長い期間での翌日の値幅（日足、中央値）", "", "| 条件 | " + " | ".join(p[0] for p in P.PER) + " |", "|---|" + "---|" * 4]
    for n, q in (("すべて", d), (f"売買代金{v}以上", d[d["tv"] >= v]), (f"売買代金{v}以上・ADR4以上", d[(d["tv"] >= v) & (d["adr"] >= 4)])):
        L.append(f"| {n} | " + " | ".join(f"{q[q['y'].between(a, b)]['rng'].median():.1f}%" for _, a, b in P.PER) + " |")
    L.append("")


def main():
    L = ["# 目的別「おすすめ」の条件と順番（自動生成）", "", (__doc__ or "").split("\n", 2)[2], ""]
    for m in ("jp", "us"):
        r = P.build(m)
        D, M, tics = r["D"], r["M"], r["tics"]
        mc = P2.enrich(D, m, tics)
        last = pd.concat([D[["tic", "date", "close"]], M[["tic", "date", "close"]]]).sort_values("date").groupby("tic")["close"].last().reindex(range(len(tics))).to_numpy()
        for q in (D, M):
            i = q["tic"].to_numpy().astype(int)
            q["mc"] = mc[i] * q["close"].to_numpy() / last[i]
            q["cr"] = np.nan
        if m == "jp":
            from research_margin3 import load
            S, B = load()
            SP, _ = SC.splits(tics)
            M["av"] = M["tv"] * 1e8 / M["close"]
            M["cr"] = SC.add(M.reset_index(drop=True), tics, S, B, SP)["c1"].to_numpy()
        L += [f"## {'日本株' if m == 'jp' else '米国株'}", ""]
        scalp(m, r, L)
        D = D[(D["oc"].abs() < 50) & (D["ngap"].abs() < 50)]
        M = M[M["mc"] >= (300 if m == "jp" else 10)]
        test(D, "bo", 0, C[m]["day"], 5, L, "デイトレ：前日の高値を超えたら買って引けで売る（%）")
        test(D, "oc", 0, {k: v for k, v in C[m]["day"].items()}, 5, L, "デイトレ：同じ銘柄を、寄りで買って引けで売る（%）")
        test(M, "f120", 6, C[m]["mid"], 10, L, "中期：120営業日（約6か月）持つ（%）")
        test(M, "f250", 12, C[m]["long"], 10, L, "長期：250営業日（約1年）持つ（%）")
        test(M[M["dd250"].notna()], "dd250", 12, {**C[m]["mid"], **{f"長期{k}": v for k, v in C[m]["long"].items()}}, 10, L, "参考：1年の間の、買値からのいちばん大きな下げ（%。勝率は見ない）")
        print(m, flush=True)
    with open(os.path.join(P.OUT, "presets_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
