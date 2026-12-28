"""信用の平均建値（買・売）は支持・抵抗として効くか。AVWAP との比べ。

平均建値は cost_est.py の推定（10年分の残高と出来高から。実際の数字とのずれは中央値で買い2.7%・売り2.1%。research/cost3_eval.md）。AVWAP はサイトと同じ自動の起点（前回高値・前回安値）の帯。
値の作り方は margin5・research_cost と同じ：同じ日・同じ売買代金の大きさの銘柄との差。「勢いを差し引いた」も research_cost の③と同じ。
上抜け・下抜け＝4週前と今で、株価と線の上下が入れ替わった。
出力：research/cost2_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cost as K  # noqa: E402
import research_cost3 as K3  # noqa: E402
from research_avwap import avwap_feats  # noqa: E402

M5, P3, f, fc = K.M5, K.P3, K.f, K.fc
G: dict = {}


def av(c):
    """AVWAP の帯の真ん中（高値起点・安値起点）"""
    X = G["X"]
    d = pd.DataFrame({q: X[q][c] for q in ("open", "high", "low", "close", "volume")}).dropna()
    if len(d) < 100:
        return c, None
    try:
        a, b, e, g = avwap_feats(d)
    except Exception:  # noqa: BLE001
        return c, None
    return c, pd.DataFrame({"h": (a + b) / 2, "l": (e + g) / 2}, index=d.index).reindex(X["close"].index, method="ffill").astype("float32")


def conds(Q):
    p, b, s, h, l = (Q[k] for k in ("c", "pb", "ps", "ah", "al"))
    p4, b4, s4, h4, l4 = (Q[k + "4"] for k in ("c", "pb", "ps", "ah", "al"))
    ab, as_, ah, al = p >= b, p >= s, p >= h, p >= l
    T = {"株価が 平均建値（買）より上": ab, "株価が 平均建値（買）より下": p < b, "買い方の含み損10%以上": p <= b * .9, "買い方の含み損20%以上": p <= b * .8, "買い方の含み益10%以上": p >= b * 1.1, "売り方の含み損10%以上": p >= s * 1.1, "平均建値（買）を上抜け": ab & (p4 < b4), "平均建値（買）を下抜け": (p < b) & (p4 >= b4), "平均建値（買）のすぐ上（0〜3%）": ab & (p < b * 1.03), "平均建値（買）のすぐ下（0〜3%）": (p < b) & (p >= b * .97),
         "株価が 平均建値（売）より上": as_, "株価が 平均建値（売）より下": p < s, "平均建値（売）を上抜け": as_ & (p4 < s4), "平均建値（売）を下抜け": (p < s) & (p4 >= s4),
         "買・売の両方より上": ab & as_, "買・売の両方より下": (p < b) & (p < s),
         "株価が AVWAP（高値起点）より上": ah, "株価が AVWAP（高値起点）より下": p < h, "AVWAP（高値起点）を上抜け": ah & (p4 < h4), "株価が AVWAP（安値起点）より上": al, "株価が AVWAP（安値起点）より下": p < l, "AVWAP（安値起点）を下抜け": (p < l) & (p4 >= l4),
         "AVWAP 2本より上 × 平均建値（買）より上": ah & al & ab, "AVWAP 2本より上 × 平均建値（買）より下": ah & al & (p < b), "AVWAP 2本より下 × 平均建値（買）より上": (p < h) & (p < l) & ab, "AVWAP 2本より下 × 平均建値（買）より下": (p < h) & (p < l) & (p < b)}
    ok = Q[["c", "pb", "ps", "ah", "al", "c4", "pb4", "ps4", "ah4", "al4"]].notna().all(axis=1)
    return {k: m & ok for k, m in T.items()}, ok


def main():
    S, B, X = K.load_px()
    C, V = X["close"], X["volume"]
    vol, pw, _ = K.weekly(S, C, X["high"], X["low"], V)
    Eb, Es = K3.estimate(S.index, list(C.columns), vol, pw)
    G["X"] = X
    with Pool(os.cpu_count()) as pool:
        R_ = dict(pool.map(av, list(C.columns), chunksize=16))
    nan = pd.Series(np.nan, index=C.index, dtype="float32")
    AH = np.column_stack([(R_[c]["h"] if R_[c] is not None else nan).to_numpy() for c in C.columns])
    AL = np.column_stack([(R_[c]["l"] if R_[c] is not None else nan).to_numpy() for c in C.columns])
    print("avwap", sum(v is not None for v in R_.values()), flush=True)
    Cn, si = C.ffill().to_numpy(), {c: i for i, c in enumerate(C.columns)}
    ip = C.index.searchsorted(S.index, side="right") - 1

    def state(j, i, k):
        """j＝銘柄、i＝日の番号、k＝信用残の週の番号（どちらも配列）。4週前＝20営業日前・4つ前の週"""
        i4, k4 = np.maximum(i - 20, 0), np.maximum(k - 4, 0)
        g = lambda a, r: a[r, j].astype(float)  # noqa: E731
        Q = pd.DataFrame({"c": g(Cn, i), "pb": g(Eb, k), "ps": g(Es, k), "ah": g(AH, i), "al": g(AL, i), "c4": g(Cn, i4), "pb4": g(Eb, k4), "ps4": g(Es, k4), "ah4": g(AH, i4), "al4": g(AL, i4)})
        Q.loc[~(g(B.to_numpy(), k) > 0), "pb"] = np.nan
        Q.loc[~(g(S.to_numpy(), k) > 0), "ps"] = np.nan
        return Q
    A = M5.build(S, B, C, X["open"], V)
    A = A[A["d"] >= "2017-06-01"].reset_index(drop=True)
    j = A["c"].map(si).to_numpy()
    k = A["d"].map({d: n for n, d in enumerate(S.index)}).to_numpy()
    i = ip[k]
    c0 = Cn[i, j]
    F = {"r20": A["r20"], "r60": c0 / Cn[np.maximum(i - 60, 0), j] - 1, "r120": c0 / Cn[np.maximum(i - 120, 0), j] - 1,
         "h52": c0 / C.rolling(252, min_periods=120).max().to_numpy()[i, j], "d50": c0 / C.rolling(50, min_periods=40).mean().to_numpy()[i, j] - 1}
    Z = pd.DataFrame(F).groupby(A["d"]).rank(pct=True) - .5
    er, ok = pd.Series(np.nan, index=A.index), Z.notna().all(axis=1) & A["e60"].notna()
    for _, ix in A[ok].groupby("d").groups.items():
        if len(ix) >= 200:
            z = Z.loc[ix].to_numpy()
            M, y = np.column_stack([np.ones(len(ix)), z, z ** 2]), A.loc[ix, "e60"].to_numpy()
            er.loc[ix] = y - M @ np.linalg.lstsq(M, y, rcond=None)[0]
    A["er"] = er
    Q = state(j, i, k)
    T, have = conds(Q)
    R = ["# 信用の平均建値（買・売）と AVWAP（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), "", f"のべ{int(have.sum()):,}", "", "## 線どうしの近さ（ずれの中央値）", "",
         "| | 平均建値（買） | 平均建値（売） |", "|---|---|---|"]
    for n, a in (("AVWAP（高値起点）", "ah"), ("AVWAP（安値起点）", "al"), ("平均建値（売）", "ps")):
        R.append(f"| {n} | " + " | ".join("—" if a == b else f"{((Q[a] / Q[b] - 1).abs()[have]).median() * 100:.1f}%・株価の上下が同じ {((Q['c'] >= Q[a]) == (Q['c'] >= Q[b]))[have].mean() * 100:.0f}%" for b in ("pb", "ps")) + " |")
    R += ["", "## 全銘柄", "", "| 状態 | 割合 | 20日後 全期間 | 60日後 " + "／".join(q[0] for q in P3[:3]) + " | 全期間 | 似た銘柄に勝った割合 | 勢いを差し引いた60日後 " + "／".join(q[0] for q in P3[:3]) + " | 全期間 |", "|---|---|---|---|---|---|---|---|"]
    for n, m in T.items():
        R.append(f"| {n} | {m.sum() / have.sum() * 100:.1f}% | {f(M5.st(A, m, 'e20', *P3[3][1:], 4))} | " + "／".join(f(M5.st(A, m, "e60", a, z, 12)) for _, a, z in P3[:3]) + f" | {f(M5.st(A, m, 'e60', *P3[3][1:], 12))} | {A.loc[m & A['e60'].notna(), 'w60'].mean():.0f}% | " + "／".join(f(M5.st(A, m, "er", a, z, 12)) for _, a, z in P3[:3]) + f" | {f(M5.st(A, m, 'er', *P3[3][1:], 12))} |")
    sg = M5.R2.RK.prep(json.load(open(os.path.join(M5.OUT, "rank_trades.json")))["jp"])
    sg = sg[(sg["date"] >= "2017-06-01") & sg["tic"].str[:-2].isin(si)].reset_index(drop=True)
    d = pd.to_datetime(sg["date"])
    k = S.index.searchsorted(d - pd.Timedelta(days=5), side="right") - 1
    T, have = conds(state(sg["tic"].str[:-2].map(si).to_numpy(), C.index.searchsorted(d, side="right") - 1, k))
    yr, y, ret = sg["date"].str[:4].astype(int), sg["yd"] * 100, sg["ret"] * 100
    R += ["", "## A1 の合図（今の売り方。同じ月の合図の平均との差の「あり−なし」、％）", "", "| 状態 | " + " | ".join(q[0] for q in P3) + " | 勝率 あり／なし | 平均 あり／なし |", "|---|" + "---|" * 6]
    for n, m in T.items():
        if m.sum() < 50:
            continue
        c = [K.cdiff(y[have & (yr >= a) & (yr < z)], m[have & (yr >= a) & (yr < z)], sg["mon"]) for _, a, z in P3]
        p, o = ret[m], ret[have & ~m]
        R.append(f"| {n} | " + " | ".join(fc(q) for q in c) + f" | {(p > 0).mean() * 100:.0f}%／{(o > 0).mean() * 100:.0f}% | {p.mean():+.1f}%／{o.mean():+.1f}% |")
    open(os.path.join(M5.OUT, "cost2_eval.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
