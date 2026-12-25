"""信用倍率に、買残・売残の重さには無い情報があるか（10年・J-Quants）。

信用倍率＝買残÷売残＝（買残の日分）÷（売残の日分）。計算の上では2つの重さから決まるが、
「比べ方」や「変わり方」に独自の意味があるかもしれない。そこで、買残の重さ・売残の重さの影響を引いたあとに、倍率の上乗せが残るかを見る。
比べ方（先に決めた）
  全銘柄  週ごとに、60営業日後の成績（同じ日・同じ規模の銘柄との差）を「売残の重さ7段階＋買残の重さ7段階＋倍率の条件」で回帰し、倍率の分だけを取り出す（売残0は倍率が無いので除く）
  A1 の合図・持っているとき  同じ月の平均との差を、同じ段階をそろえて比べる（誤差は月ごとにまとめる）
合格（色やシグナルにしてよい）
  買うとき  全銘柄の上乗せが 2016–20 で|t|≥3、2021–26 で|t|≥2、3期間とも同じ向き、20日後も同じ向き。かつ A1 の合図の上乗せも同じ向きで2標準誤差以上、はっきり逆の期間が無い
  売り      持っているときの上乗せが全期間で−2.5標準誤差以下、3期間とも悪く、残りの損益そのものが全期間でも2023年以降でもマイナス
出力：research/margin7_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_margin5 as M5  # noqa: E402
import research_margin6 as M6  # noqa: E402
import research_rank2 as R2  # noqa: E402
from research_margin3 import load  # noqa: E402
from research_margin4 import dl_all  # noqa: E402
from research_signs import adj_effect  # noqa: E402

P3, P2, f, fc = M5.P3, M5.P2, M5.f, M5.fc
SB, BB = [.1, .2, .3, .6, 1, 3], [.3, .6, 1, 2, 5, 10]


def ctrl(X):
    D = {f"s{i}": (np.searchsorted(SB, X["sd"], side="right") == i).astype(float) for i in range(1, 7)}
    D.update({f"b{i}": (np.searchsorted(BB, X["bd"], side="right") == i).astype(float) for i in range(1, 7)})
    return pd.DataFrame(D, index=X.index)


def conds(X):
    r, r4, up = X["b"] / X["s"], X["b4"] / X["s4"].where(X["s4"] > 0), X["up"]
    q = r / r4.where(r4 > 0)
    c = {"0.5倍未満": r < .5, "0.5〜1倍": (r >= .5) & (r < 1), "1倍未満（売り長）": r < 1, "1〜3倍": (r >= 1) & (r < 3), "3〜10倍": (r >= 3) & (r < 10), "10〜30倍": (r >= 10) & (r < 30), "30倍以上": r >= 30, "10倍以上": r >= 10,
         "その銘柄の1年でいちばん低い側（下位10%）": X["rk"] <= .1, "その銘柄の1年でいちばん高い側（上位10%）": X["rk"] >= .9,
         "4週で半分以下に下がった": q <= .5, "4週で2倍以上に上がった": q >= 2, "4週で1倍を割った": (r < 1) & (r4 >= 1), "4週で1倍を超えた": (r >= 1) & (r4 < 1),
         "踏み上げ候補：1倍未満 × 50日線の上 × 20日+10%以上": (r < 1) & (up == 1) & (X["r20"] >= .1), "買い戻し：1倍未満 × 50日線の上 × 売残が4週で2割以上減": (r < 1) & (up == 1) & (X["s"] <= .8 * X["s4"]),
         "10倍以上 × 50日線の下": (r >= 10) & (up == 0), "10倍以上 × 50日線の上": (r >= 10) & (up == 1)}
    return {k: v.fillna(False).astype(bool) for k, v in c.items()}


def rank52(S, B):
    """その銘柄の直近52週の中での倍率の位置（0＝いちばん低い、1＝いちばん高い）"""
    return (B / S.where(S > 0)).rolling(52, min_periods=40).rank(pct=True)


def weekly(A, Cn, col, ms):
    """週ごとの回帰：条件の係数の列（条件ごと）"""
    out = {k: {} for k in ms}
    y, Z, M = A[col].to_numpy(), Cn.to_numpy(), {k: m.to_numpy() for k, m in ms.items()}
    for d, ix in A.groupby("d").indices.items():
        ix = ix[~np.isnan(y[ix])]
        if len(ix) < 100:
            continue
        X = np.column_stack([np.ones(len(ix)), Z[ix]])
        X = X[:, np.r_[True, X[:, 1:].sum(0) >= 5]]
        Q = np.linalg.svd(X, full_matrices=False)
        U = Q[0][:, Q[1] > 1e-8 * Q[1][0]]
        ry = y[ix] - U @ (U.T @ y[ix])
        for k, m in M.items():
            v = m[ix].astype(float)
            if v.sum() < 5:
                continue
            rv = v - U @ (U.T @ v)
            if rv @ rv > 1:
                out[k][d] = (rv @ ry) / (rv @ rv)
    return {k: pd.Series(v, dtype=float).sort_index() for k, v in out.items()}


def ts(x, a, z, lag):
    x = x[(x.index.year >= a) & (x.index.year < z)] if len(x) else x
    return None if len(x) < 20 else (float(x.mean()), float(M5.nw_t(x.to_numpy(), lag)), len(x))


def adj(y, m, Cn, mon, use):
    if (m & use).sum() < 30:
        return None
    D = Cn[use]
    D = D.loc[:, D.sum() >= 20].assign(m=m[use].astype(int))
    return adj_effect(y[use], D, "m", mon.loc[y[use].index])


def main():
    S, B = load()
    pr = dl_all([f"{c}.T" for c in S.columns])
    C, O, V = (pd.DataFrame({t[:-2]: p[k] for t, p in pr.items() if p is not None and len(p)}).sort_index().astype("float64") for k in ("close", "open", "volume"))
    k = C.index >= "2015-06-01"
    sg = R2.RK.prep(json.load(open(os.path.join(M5.OUT, "rank_trades.json")))["jp"])
    run(S, B, C[k], O[k], V[k], sg[sg["date"] >= "2017-01-20"].reset_index(drop=True))


def state(S, B, AV, MA50, C, RK, dates, codes):
    X = M5.state_at(S, B, AV, MA50, C, dates, codes)
    j = S.index.searchsorted(pd.to_datetime(dates) - pd.Timedelta(days=5), side="right") - 1
    si, R = {c: i for i, c in enumerate(S.columns)}, RK.to_numpy()
    X["rk"] = [R[a, si[c]] if c in si and a >= 0 else np.nan for a, c in zip(j, codes)]
    return X


def run(S, B, C, O, V, sg, save=True):
    cols = [c for c in S.columns if c in C.columns]
    S, B = S[cols].astype(float), B[cols].astype(float)
    A, RK = M5.build(S, B, C, O, V), rank52(S, B)
    AV, MA50 = V.rolling(20, min_periods=15).mean(), C.rolling(50, min_periods=40).mean()
    A = A[A["s"] > 0].reset_index(drop=True)
    wi, si = {d: i for i, d in enumerate(S.index)}, {c: i for i, c in enumerate(S.columns)}
    A["rk"] = RK.to_numpy()[A["d"].map(wi).to_numpy(), A["c"].map(si).to_numpy()]
    ca, Cn = conds(A), ctrl(A)
    w60, w20 = weekly(A, Cn, "e60", ca), weekly(A, Cn, "e20", ca)
    # A1 の合図
    X = state(S, B, AV, MA50, C, RK, sg["date"], [t[:-2] for t in sg["tic"]])
    ux, y, yr, cx, Cx = X["sd"].notna() & (X["s"] > 0), sg["yd"] * 100, sg["date"].str[:4].astype(int), conds(X), ctrl(X)
    # 持っているとき
    idx, ci = C.index, {c: i for i, c in enumerate(C.columns)}
    Ov, rows, dw = O.to_numpy(), [], np.array([d.weekday() for d in idx])
    e0, x0 = idx.searchsorted(pd.to_datetime(sg["ed"])), idx.searchsorted(pd.to_datetime(sg["xd"]))
    for t, a, z, r in zip(sg["tic"], e0, x0, sg["ret"]):
        q = ci.get(t[:-2])
        if q is None or a >= len(idx) or z >= len(idx) or not Ov[a, q] > 0:
            continue
        rows += [(idx[p], t[:-2], ((1 + r) * Ov[a, q] / Ov[p + 1, q] - 1) * 100) for p in range(a + 1, z - 1) if dw[p] == 2 and Ov[p + 1, q] > 0]
    H = pd.DataFrame(rows, columns=["date", "c", "rem"])
    H["rem"] = H["rem"].clip(-50, 100)
    XH = state(S, B, AV, MA50, C, RK, H["date"], list(H["c"]))
    uh, yh, ch, Ch = XH["sd"].notna() & (XH["s"] > 0), H["date"].dt.year, conds(XH), ctrl(XH)
    H["mon"] = H["date"].dt.strftime("%Y-%m")
    H["e"] = H["rem"] - H.groupby("mon")["rem"].transform("mean")
    R = ["# 信用倍率に独自の情報があるか（自動生成）", "", (__doc__ or "").strip(), "", f"データ：{S.index[0].date()}〜{S.index[-1].date()}（{len(S)}週）、売買代金1億円以上・売残あり、{A['c'].nunique():,}銘柄、のべ{len(A):,}。A1 の合図 {int(ux.sum()):,}回、持っている週 のべ{int(uh.sum()):,}", "",
         "## 買うとき", "", "| 信用倍率の条件 | 割合 | そのまま 60日後 " + "／".join(p[0] for p in P3[:3]) + " | 全期間 | **上乗せ**（重さをそろえたあと） " + "／".join(p[0] for p in P3[:3]) + " | 上乗せ 2016–20／2021–26 | 上乗せ 20日後 全期間 | A1 の合図 そのまま | A1 の合図 **上乗せ** " + "／".join(p[0] for p in P3[:3]) + " | 全期間 | 合格 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    zero = Cx * 0
    for k in ca:
        r3 = [M5.st(A, ca[k], "e60", a, z, 12) for _, a, z in P3]
        u3, u2, g2 = [ts(w60[k], a, z, 12) for _, a, z in P3], [ts(w60[k], a, z, 12) for _, a, z in P2], [ts(w20[k], a, z, 4) for _, a, z in P2]
        g = ts(w20[k], 2016, 2027, 4)
        a0 = adj(y, cx[k], zero, sg["mon"], ux)
        a3 = [adj(y, cx[k], Cx, sg["mon"], ux & (yr >= a) & (yr < z)) for _, a, z in P3]
        s = np.sign(u2[0][0]) if u2[0] else 0
        ok = bool(s and all(u3) and all(u2) and all(g2) and abs(u2[0][1]) >= 3 and abs(u2[1][1]) >= 2 and all(np.sign(q[0]) == s for q in u3 + u2 + g2) and a3[3] and s * a3[3]["m"] >= 2 * a3[3]["se"] and all(not q or s * q["m"] > -q["se"] for q in a3[:3]))
        R.append(f"| {k} | {ca[k].mean() * 100:.1f}% | " + "／".join(f(x) for x in r3[:3]) + f" | {f(r3[3])} | " + "／".join(f(x) for x in u3[:3]) + " | " + "／".join(f(x) for x in u2) + f" | {f(g)} | {fc(a0)} | " + "／".join(fc(x) for x in a3[:3]) + f" | {fc(a3[3])} | {'**合格**' if ok else '—'} |")
    R += ["", "## 持っているとき（そこから決済までの残りの損益）", "", "| 信用倍率の条件 | 割合 | そのままの差 | **上乗せ** " + "／".join(p[0] for p in P3[:3]) + " | 全期間 | 残りの損益そのもの 全期間・2023–26 | 売りの合図 |", "|---|---|---|---|---|---|---|"]
    zh = Ch * 0
    for k, m in ch.items():
        a0 = adj(H["e"], m, zh, H["mon"], uh)
        a3 = [adj(H["e"], m, Ch, H["mon"], uh & (yh >= a) & (yh < z)) for _, a, z in P3]
        p, q = H.loc[m & uh, "rem"], H.loc[m & uh & (yh >= 2023), "rem"]
        if len(p) < 30:
            continue
        ok = all(a3) and a3[3]["m"] <= -2.5 * a3[3]["se"] and all(x["m"] < 0 for x in a3[:3]) and p.mean() < 0 and q.mean() < 0
        R.append(f"| {k} | {m[uh].mean() * 100:.1f}% | {fc(a0)} | " + "／".join(fc(x) for x in a3[:3]) + f" | {fc(a3[3])} | {p.mean():+.1f}%・{q.mean():+.1f}% | {'**なる**' if ok else 'ならない'} |")
    # いまの判定（重さ）の中で、倍率の帯による違い
    va, vx, bands = M6.verdict(A), M6.verdict(X), ["1倍未満（売り長）", "1〜3倍", "3〜10倍", "10倍以上"]
    R += ["", "## いまの判定の中で、倍率の帯ごとに違うか（同じ判定のほかの銘柄との差）", "", "| いまの判定 | 倍率 | その判定の中の割合 | 60日後の差 " + "／".join(p[0] for p in P3[:3]) + " | 全期間 | A1 の合図（同じ月・同じ判定の中） " + "／".join(p[0] for p in P3[:3]) + " | 全期間 |", "|---|---|---|---|---|---|---|"]
    for v in ("ok", "nm", "wk", "ng"):
        b, bx = va == v, ux & (vx == v)
        for k in bands:
            m = ca[k] & b
            e = [M5.st(A, m, "e60", a, z, 12, base=b) for _, a, z in P3]
            c = [adj(y, cx[k], zero, sg["mon"], bx & (yr >= a) & (yr < z)) for _, a, z in P3]
            R.append(f"| {M6.NAME[v]} | {k} | {m.sum() / max(1, b.sum()) * 100:.0f}% | " + "／".join(f(x) for x in e[:3]) + f" | {f(e[3])} | " + "／".join(fc(x) for x in c[:3]) + f" | {fc(c[3])} |")
    if save:
        open(os.path.join(M5.OUT, "margin7_eval.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
