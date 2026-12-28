"""買残と売残の交差（信用倍率1倍をまたぐ）のあとの成績。

見方A：売残が買残を上回る（売り長）と、買い戻しが入るので良い（松井証券の講座の説明）
見方B：買残が売残を上回ると良い
週ごとの残高（J-Quants ほか、株式分割を直したもの）。値の作り方は margin5・research_cost と同じ：同じ日・同じ売買代金の大きさの銘柄との差。
交差＝4週前と今で大小が入れ替わった。「はっきり」＝1.25倍以上の差がついた側から、反対側へ1.25倍以上。勢いを差し引く方法は research_cost の③と同じ。
出力：research/cross_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cost as K  # noqa: E402

M5, P3, f, fc = K.M5, K.P3, K.f, K.fc


def conds(s, b, s4, b4, sd):
    r, r4 = b / s, b4 / s4
    return {"売残 > 買残（売り長の状態）": r < 1, "買残 > 売残の状態": r >= 1, "倍率0.5倍未満": r < .5,
            "交差：売残が買残を上回った": (r < 1) & (r4 >= 1), "同・はっきり": (r <= .8) & (r4 >= 1.25), "同・売残は1日分未満（「避ける」以外）": (r < 1) & (r4 >= 1) & (sd < 1),
            "交差：買残が売残を上回った": (r >= 1) & (r4 < 1), "同・はっきり ": (r >= 1.25) & (r4 <= .8), "同・売残は1日分未満（「避ける」以外） ": (r >= 1) & (r4 < 1) & (sd < 1)}


def main():
    S, B, X = K.load_px()
    C, V = X["close"], X["volume"]
    A = M5.build(S, B, C, X["open"], V)
    A = A[(A["s"] > 0) & (A["b"] > 0) & (A["s4"] > 0) & (A["b4"] > 0)].reset_index(drop=True)
    si = {c: i for i, c in enumerate(C.columns)}
    i0, jj = C.index.searchsorted(pd.to_datetime(A["d"]), side="right") - 1, A["c"].map(si).to_numpy()
    Cn = C.ffill().to_numpy()
    c0 = Cn[i0, jj]
    F = {"r20": A["r20"], "r60": c0 / Cn[np.maximum(i0 - 60, 0), jj] - 1, "r120": c0 / Cn[np.maximum(i0 - 120, 0), jj] - 1,
         "h52": c0 / C.rolling(252, min_periods=120).max().to_numpy()[i0, jj], "d50": c0 / C.rolling(50, min_periods=40).mean().to_numpy()[i0, jj] - 1}
    Z = pd.DataFrame(F).groupby(A["d"]).rank(pct=True) - .5
    er = pd.Series(np.nan, index=A.index)
    ok = Z.notna().all(axis=1) & A["e60"].notna()
    for _, ix in A[ok].groupby("d").groups.items():
        if len(ix) >= 200:
            z = Z.loc[ix].to_numpy()
            M, y = np.column_stack([np.ones(len(ix)), z, z ** 2]), A.loc[ix, "e60"].to_numpy()
            er.loc[ix] = y - M @ np.linalg.lstsq(M, y, rcond=None)[0]
    A["er"] = er
    R = ["# 買残と売残の交差のあとの成績（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), "", f"売残・買残とも0でない銘柄、のべ{len(A):,}", "", "## 全銘柄", "",
         "| 状態 | 割合 | 20日後 全期間 | 60日後 " + "／".join(q[0] for q in P3[:3]) + " | 全期間 | 似た銘柄に勝った割合 | 勢いを差し引いた60日後 " + "／".join(q[0] for q in P3[:3]) + " | 全期間 |", "|---|---|---|---|---|---|---|---|"]
    for n, m in conds(A["s"], A["b"], A["s4"], A["b4"], A["sd"]).items():
        R.append(f"| {n.strip()} | {m.mean() * 100:.1f}% | {f(M5.st(A, m, 'e20', *P3[3][1:], 4))} | " + "／".join(f(M5.st(A, m, "e60", a, z, 12)) for _, a, z in P3[:3]) + f" | {f(M5.st(A, m, 'e60', *P3[3][1:], 12))} | {A.loc[m & A['e60'].notna(), 'w60'].mean():.0f}% | " + "／".join(f(M5.st(A, m, "er", a, z, 12)) for _, a, z in P3[:3]) + f" | {f(M5.st(A, m, 'er', *P3[3][1:], 12))} |")
    sg = M5.R2.RK.prep(json.load(open(os.path.join(M5.OUT, "rank_trades.json")))["jp"])
    sg = sg[sg["date"] >= "2017-01-20"].reset_index(drop=True)
    x = M5.state_at(S, B, V.rolling(20, min_periods=15).mean(), C.rolling(50, min_periods=40).mean(), C, sg["date"], [t[:-2] for t in sg["tic"]])
    have = (x["s"] > 0) & (x["b"] > 0) & (x["s4"] > 0) & (x["b4"] > 0) & x["sd"].notna()
    yr, y, ret = sg["date"].str[:4].astype(int), sg["yd"] * 100, sg["ret"] * 100
    R += ["", "## A1 の合図（今の売り方。同じ月の合図の平均との差の「あり−なし」、％）", "", "| 状態 | " + " | ".join(q[0] for q in P3) + " | 勝率 あり／なし | 平均 あり／なし |", "|---|" + "---|" * 6]
    for n, m in conds(x["s"], x["b"], x["s4"], x["b4"], x["sd"]).items():
        m = m & have
        if m.sum() < 50:
            continue
        c = [K.cdiff(y[have & (yr >= a) & (yr < z)], m[have & (yr >= a) & (yr < z)], sg["mon"]) for _, a, z in P3]
        p, o = ret[m], ret[have & ~m]
        R.append(f"| {n.strip()} | " + " | ".join(fc(q) for q in c) + f" | {(p > 0).mean() * 100:.0f}%／{(o > 0).mean() * 100:.0f}% | {p.mean():+.1f}%／{o.mean():+.1f}% |")
    open(os.path.join(M5.OUT, "cross_eval.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
