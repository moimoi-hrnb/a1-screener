"""信用の平均建値と含み損益（評価損益率）の検証。

きっかけ：松井証券の講座（信用で買った人の平均建値・評価損益率が分かると、上値の重さや投げ売りの近さが読める、という見方）。
JPX は 2026-09-28 から銘柄ごとの信用残の「金額」（建てたときの値段の合計）も公表するので、金額÷株数＝平均建値が計算できる。ただし実際の数字は約3か月分しかない。
① 推定：10年分の週ごとの残高（J-Quants）と出来高から平均建値を推定する。毎週、残高の一部が入れ替わる（入れ替わる割合＝1−exp(−k×その週の出来高÷残高)）とし、
   新しい建玉はその週の出来高加重の値段、減る分は今の平均から抜けるとする。k は 2026年10月の実際の数字に合わせ、12月の実際の数字で確かめる
② 全銘柄：含み損益の区分ごとに、その後の値動き（同じ日・同じ売買代金の大きさの銘柄との差。値の作り方は margin5 と同じ）
③ 株価の勢いだけで説明できないか：同じ日の中で 20日・60日・120日の騰落率、52週高値からの位置、50日線からの離れの影響を差し引いて、含み損益に何か残るか
④ A1 の合図（今の売り方）
出力：research/cost_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_margin5 as M5  # noqa: E402
import splits  # noqa: E402
from research_margin3 import load_adj  # noqa: E402
from research_margin4 import dl_all  # noqa: E402
from research_signs import cdiff  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P3 = M5.P3
f, fc = M5.f, M5.fc


def weekly(S, C, H, L, V):
    """申込日の週（前の申込日の次の日〜申込日）の出来高と、出来高加重の値段"""
    T = ((H + L + C) / 3).fillna(C)
    cv, cp = V.fillna(0).cumsum(), (T * V).fillna(0).cumsum()
    i = C.index.searchsorted(S.index, side="right") - 1
    a, b = cv.iloc[i].to_numpy(), cp.iloc[i].to_numpy()
    vol, amt = np.diff(a, axis=0, prepend=np.nan), np.diff(b, axis=0, prepend=np.nan)
    c = C.ffill().iloc[i].to_numpy()
    with np.errstate(all="ignore"):
        p = np.where(vol > 0, amt / vol, c)
    return np.nan_to_num(vol), p, c


def cost(B, vol, p, k, win=0.0):
    """推定の平均建値。win：含み益の建玉ほど早く抜ける度合い（0＝同じ割合で抜ける）"""
    B = np.nan_to_num(B)
    c = np.where(np.isnan(p[0]), np.nan, p[0])
    out = np.full(B.shape, np.nan)
    pb = B[0]
    for t in range(1, len(B)):
        b = B[t]
        with np.errstate(all="ignore"):
            tau = 1 - np.exp(-k * vol[t] / np.where(pb > 0, pb, np.nan))
        tau = np.nan_to_num(tau, nan=1.0)
        d = b - pb
        n = np.maximum(tau * pb, 0) + np.maximum(d, 0)          # 新しい建玉
        n = np.minimum(np.maximum(n, d), b)
        keep = b - n
        with np.errstate(all="ignore"):
            c0 = np.where(np.isnan(c), p[t], c)
            if win:   # 抜けた分は平均より安い建玉（含み益）に寄る → 残りの平均は少し上がる
                c0 = c0 * (1 + win * tau * np.minimum(np.abs(p[t] / c0 - 1), .5))
            c = np.where(b > 0, (keep * c0 + n * p[t]) / b, np.nan)
        out[t] = c
        pb = b
    return out


def real():
    """実際の平均建値（今の株数にそろえる）：{申込日: DataFrame(ps, pb)}"""
    days = {}
    for fn in ("margin_hist_jp.json", "margin_jp.json"):
        d = json.load(open(os.path.join(ROOT, "data", fn), encoding="utf-8"))["days"]
        for k, r in d.items():
            q = {c: v[4:6] for c, v in r.items() if len(v) >= 6 and (v[4] or v[5])}
            if len(q) > 500:
                days[k] = pd.DataFrame(q, index=["ps", "pb"], dtype=float).T
    sp = splits.read()
    for k, d in days.items():
        F = splits.factor([k], d.index, sp).iloc[0]
        days[k] = d.div(F, axis=0)
    return days


def load_px(start="2015-06-01"):
    S, B = load_adj()
    pr = dl_all([f"{c}.T" for c in S.columns])
    X = {q: pd.DataFrame({t[:-2]: p[q] for t, p in pr.items() if p is not None and len(p)}).sort_index().astype("float64") for q in ("open", "high", "low", "close", "volume")}
    k = X["close"].index >= start
    X = {q: v[k] for q, v in X.items()}
    cols = [c for c in S.columns if c in X["close"].columns]
    return S[cols].fillna(0).astype(float), B[cols].fillna(0).astype(float), {q: v[cols] for q, v in X.items()}


BIN = [-np.inf, -30, -20, -10, -5, 0, 5, 10, 20, np.inf]
LAB = ["−30%以下", "−30〜−20%", "−20〜−10%", "−10〜−5%", "−5〜0%", "0〜+5%", "+5〜+10%", "+10〜+20%", "+20%以上"]


def main():
    S, B, X = load_px()
    C, V = X["close"], X["volume"]
    vol, p, cw = weekly(S, C, X["high"], X["low"], V)
    R = ["# 信用の平均建値と含み損益の検証（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    RD = real()
    print("real days", {k: len(v) for k, v in RD.items()}, flush=True)
    R += [f"実際の平均建値がある申込日：{len(RD)}日（{min(RD)}〜{max(RD)}）", ""]
    tv = (C * V).rolling(20, min_periods=15).mean()

    def err(E, side, days):
        """推定と実際のずれ。推定は、その申込日以前でいちばん近い週（6日以内）"""
        z = []
        for k in days:
            d = pd.Timestamp(k)
            j = S.index.searchsorted(d, side="right") - 1
            if (d - S.index[j]).days > 6:
                continue
            i = C.index.searchsorted(d, side="right") - 1
            q = pd.DataFrame({"r": RD[k][side].reindex(S.columns), "e": E[j], "c": C.ffill().iloc[i], "tv": tv.iloc[i], "n": (B if side == "pb" else S).iloc[j]})
            q = q[(q["tv"] >= 1e8) & q["r"].gt(0) & q["e"].gt(0) & (q["n"] > 0)]
            q["d"] = k
            z.append(q)
        z = pd.concat(z)
        z["pr"], z["pe"] = (z["c"] / z["r"] - 1) * 100, (z["c"] / z["e"] - 1) * 100
        return z
    oct_, dec_ = [k for k in RD if k < "2026-11-15"], [k for k in RD if k >= "2026-11-15"]
    fitd, chk = (oct_, dec_) if oct_ and dec_ else (list(RD)[: len(RD) // 2], list(RD)[len(RD) // 2:])
    E, best = {}, {}
    R += ["## ① 推定の精度", "", "| 残高 | k | 含み益の抜けやすさ | 合わせた日：評価損益率のずれの中央値・相関 | 確かめた日：ずれの中央値・相関・向き（含み益か損か）の一致 |", "|---|---|---|---|---|"]
    for side, Q in (("pb", B), ("ps", S)):
        res = []
        for k in (.0003, .0006, .001, .0015, .002, .003, .005, .01, .02, .05):
            for w in (0., .3, .6):
                e = cost(Q.to_numpy(), vol, p, k, w)
                z = err(e, side, fitd)
                res.append(((z["pr"] - z["pe"]).abs().median(), k, w, z["pr"].corr(z["pe"], method="spearman")))
        res.sort()
        best[side] = res[0]
        E[side] = cost(Q.to_numpy(), vol, p, res[0][1], res[0][2])
        z = err(E[side], side, chk)
        R.append(f"| {'買い' if side == 'pb' else '売り'} | {res[0][1]} | {res[0][2]} | {res[0][0]:.1f}%・{res[0][3]:.2f} | {(z['pr'] - z['pe']).abs().median():.1f}%・{z['pr'].corr(z['pe'], method='spearman'):.2f}・{((z['pr'] > 0) == (z['pe'] > 0)).mean() * 100:.0f}% |")
        if side == "pb":
            r_ = z["pr"]
            R0 = f"実際の買いの評価損益率（確かめた日、売買代金1億円以上）：中央値 {r_.median():+.1f}%、下位10% {r_.quantile(.1):+.1f}%、上位10% {r_.quantile(.9):+.1f}%、−20%以下の銘柄 {(r_ <= -20).mean() * 100:.0f}%"
            for q_, n_ in (("r60", 60), ("r20", 20)):
                z[q_] = np.nan
            i = C.index.searchsorted(pd.Timestamp(chk[-1]), side="right") - 1
            zz = z[z["d"] == chk[-1]]
            R0 += "。" + "、".join(f"{n_}日の騰落率との順位相関 {zz['pr'].corr((C.ffill().iloc[i] / C.ffill().iloc[i - n_] - 1).reindex(zz.index), method='spearman'):.2f}" for n_ in (20, 60, 120))
    R += ["", R0, ""]
    print("\n".join(R[-8:]), flush=True)

    # ② 全銘柄
    A = M5.build(S, B, C, X["open"], V)
    si, ki = {c: i for i, c in enumerate(S.columns)}, {d: i for i, d in enumerate(S.index)}
    jj, kk = A["c"].map(si).to_numpy(), A["d"].map(ki).to_numpy()
    ip = C.index.searchsorted(S.index, side="right") - 1
    Cn = C.ffill().to_numpy()
    i0 = ip[kk]
    c0 = Cn[i0, jj]
    A["pl"], A["ps"] = (c0 / E["pb"][kk, jj] - 1) * 100, (1 - c0 / E["ps"][kk, jj]) * 100   # ps：売っている人の損益（プラス＝売り方の含み益）
    A.loc[A["b"] <= 0, "pl"] = np.nan
    A.loc[A["s"] <= 0, "ps"] = np.nan
    for n in (60, 120):
        A[f"r{n}"] = c0 / Cn[np.maximum(i0 - n, 0), jj] - 1
    hi = C.rolling(252, min_periods=120).max().to_numpy()
    m50 = C.rolling(50, min_periods=40).mean().to_numpy()
    A["h52"], A["d50"] = c0 / hi[i0, jj], c0 / m50[i0, jj] - 1
    A["_j"], A["_k"] = jj, kk
    A = A[A["d"] >= "2017-06-01"].reset_index(drop=True)
    jj, kk = A["_j"].to_numpy(), A["_k"].to_numpy()

    def tab(col, title, base=None):
        R.extend([f"### {title}", "", "| 区分 | 割合 | 20日後 全期間 | 60日後 " + "／".join(q[0] for q in P3[:3]) + " | 60日後 全期間 | 似た銘柄に勝った割合 |", "|---|---|---|---|---|---|"])
        x = A[col].where(base) if base is not None else A[col]
        cut = pd.cut(x, BIN, labels=LAB)
        for l_ in LAB:
            m = cut == l_
            if m.sum() < 500:
                continue
            R.append(f"| {l_} | {m.sum() / x.notna().sum() * 100:.0f}% | {f(M5.st(A, m, 'e20', *P3[3][1:], 4))} | " + "／".join(f(M5.st(A, m, "e60", a, z, 12)) for _, a, z in P3[:3]) + f" | {f(M5.st(A, m, 'e60', *P3[3][1:], 12))} | {A.loc[m & A['e60'].notna(), 'w60'].mean():.0f}% |")
        R.append("")
    R += ["## ② 全銘柄（推定の含み損益とその後）", ""]
    tab("pl", "信用で買っている人の含み損益")
    tab("pl", "同・買残が重い銘柄だけ（出来高の3日分以上）", A["bd"] >= 3)
    tab("ps", "信用で売っている人の含み損益（マイナス＝踏まれている）")
    tab("ps", "同・売残が重い銘柄だけ（出来高の1日分以上）", A["sd"] >= 1)

    # ③ 勢いを差し引く
    F = ["r20", "r60", "r120", "h52", "d50"]
    Z = A[A[F + ["e60", "pl"]].notna().all(axis=1)].copy()
    g = Z.groupby("d")
    for q in F + ["pl", "ps", "bd"]:
        Z["z_" + q] = g[q].rank(pct=True) - .5
    Z["z_plbd"] = Z["z_pl"] * Z["z_bd"]
    R += ["## ③ 株価の勢いを差し引いたあとに残る効果（毎週の回帰の係数の平均。順位の下から上までで何%違うか。NW の t 値）", "", "| 項目 | " + " | ".join(q[0] for q in P3) + " |", "|---|" + "---|" * 4]

    def fm(cols):
        o = {}
        for d, q in Z.groupby("d"):
            q = q.dropna(subset=cols)
            if len(q) < 200:
                continue
            M = np.column_stack([np.ones(len(q))] + [q[c] for c in cols] + [q[c] ** 2 for c in cols[:len(F)]])
            o[d] = np.linalg.lstsq(M, q["e60"].to_numpy(), rcond=None)[0][1:1 + len(cols)]
        return pd.DataFrame(o, index=cols).T
    zf = ["z_" + q for q in F]
    for name, cols in (("買いの含み損益だけ", ["z_pl"]), ("買いの含み損益（勢いを差し引く）", zf + ["z_pl"]), ("買いの含み損益×買残の重さ（勢いを差し引く）", zf + ["z_pl", "z_bd", "z_plbd"]), ("売りの含み損益（勢いを差し引く）", zf + ["z_ps"])):
        b = fm(cols)[cols[-1]]
        c = []
        for _, a, z in P3:
            v = b[(b.index.year >= a) & (b.index.year < z)]
            c.append(f"{v.mean():+.2f}（t{M5.nw_t(v.to_numpy(), 12):+.1f}）")
        R.append(f"| {name} | " + " | ".join(c) + " |")
    R.append("")

    # ③-2 見方を1つずつ。er＝勢い（③の5つ）を毎週の回帰で差し引いた残り
    er = pd.Series(np.nan, index=A.index)
    for d, q in Z.groupby("d"):
        if len(q) >= 200:
            M = np.column_stack([np.ones(len(q))] + [q["z_" + c] for c in F] + [q["z_" + c] ** 2 for c in F])
            y_ = q["e60"].to_numpy()
            er.loc[q.index] = y_ - M @ np.linalg.lstsq(M, y_, rcond=None)[0]
    A["er"] = er
    Eb, Es, Bn, Sn = E["pb"], E["ps"], B.to_numpy(), S.to_numpy()
    k4 = np.maximum(kk - 4, 0)
    with np.errstate(all="ignore"):
        dc, db, ds = Eb[kk, jj] / Eb[k4, jj] - 1, Bn[kk, jj] / Bn[k4, jj] - 1, Sn[kk, jj] / Sn[k4, jj] - 1
        PL = (Cn[ip] / Eb - 1) * 100
    worst = pd.DataFrame(PL).rolling(13, min_periods=6).min().shift(1).to_numpy()[kk, jj]
    prev = PL[k4, jj]
    ng = (A["sd"] >= 1) | (A["bd"] >= 5)
    T = {"買い方の含み損 10%以上": A["pl"] <= -10, "買い方の含み損 20%以上": A["pl"] <= -20,
         "含み損10%以上 × 買残1日分以上": (A["pl"] <= -10) & (A["bd"] >= 1), "含み損10%以上 × 買残2日分以上": (A["pl"] <= -10) & (A["bd"] >= 2), "含み損10%以上 × 買残3日分以上": (A["pl"] <= -10) & (A["bd"] >= 3),
         "含み損10%以上 × 買残1日分未満": (A["pl"] <= -10) & (A["bd"] < 1),
         "「避ける」以外で、含み損10%以上": ~ng & (A["pl"] <= -10), "「避ける」以外で、含み損10%以上 × 買残2〜5日分": ~ng & (A["pl"] <= -10) & (A["bd"] >= 2), "「避ける」以外で、含み損20%以上": ~ng & (A["pl"] <= -20),
         "「避ける」で、含み損10%以上": ng & (A["pl"] <= -10), "「避ける」で、含み損10%未満か含み益": ng & (A["pl"] > -10), "「避ける」で、買残5日分以上 × 含み益": (A["bd"] >= 5) & (A["pl"] > 0),
         "買い下がり（4週で平均建値3%以上低下 × 買残が増）": pd.Series((dc <= -.03) & (db > 0), index=A.index), "損切りが進む（4週で平均建値3%以上低下 × 買残が10%以上減）": pd.Series((dc <= -.03) & (db <= -.1), index=A.index),
         "含み損が消えた（13週のうちに10%以上の含み損 → いま0%以上、4週前はマイナス）": pd.Series((worst <= -10) & (A["pl"].to_numpy() >= 0) & (prev < 0), index=A.index),
         "同・買残1日分以上": pd.Series((worst <= -10) & (A["pl"].to_numpy() >= 0) & (prev < 0), index=A.index) & (A["bd"] >= 1),
         "売り方の含み損10%以上": A["ps"] <= -10, "売り方の含み損10%以上 × 売残1日分以上": (A["ps"] <= -10) & (A["sd"] >= 1), "売り方の含み損10%以上 × 売残が4週で増": (A["ps"] <= -10) & pd.Series(ds > .1, index=A.index) & (A["sd"] >= .1),
         "売り長 × 売り方の含み損10%以上": (A["ps"] <= -10) & (A["b"] < A["s"])}
    R += ["## ③-2 見方を1つずつ（全銘柄）", "", "| 見方 | 割合 | 20日後 全期間 | 60日後 " + "／".join(q[0] for q in P3[:3]) + " | 全期間 | 勝った割合 | 勢いを差し引いた60日後 " + "／".join(q[0] for q in P3[:3]) + " | 全期間 |", "|---|---|---|---|---|---|---|---|"]
    for n_, m in T.items():
        m = m.fillna(False).astype(bool)
        R.append(f"| {n_} | {m.mean() * 100:.1f}% | {f(M5.st(A, m, 'e20', *P3[3][1:], 4))} | " + "／".join(f(M5.st(A, m, "e60", a, z, 12)) for _, a, z in P3[:3]) + f" | {f(M5.st(A, m, 'e60', *P3[3][1:], 12))} | {A.loc[m & A['e60'].notna(), 'w60'].mean():.0f}% | " + "／".join(f(M5.st(A, m, "er", a, z, 12)) for _, a, z in P3[:3]) + f" | {f(M5.st(A, m, 'er', *P3[3][1:], 12))} |")
    R.append("")

    # ④ A1
    sg = M5.R2.RK.prep(json.load(open(os.path.join(M5.OUT, "rank_trades.json")))["jp"])
    sg = sg[sg["date"] >= "2017-06-01"].reset_index(drop=True)
    j = S.index.searchsorted(pd.to_datetime(sg["date"]) - pd.Timedelta(days=5), side="right") - 1
    ci = np.array([si.get(t[:-2], -1) for t in sg["tic"]])
    pp = C.index.searchsorted(pd.to_datetime(sg["date"]), side="right") - 1
    ok = (ci >= 0) & (j >= 0)
    px = np.where(ok, Cn[pp, ci], np.nan)
    pl = pd.Series(np.where(ok & (B.to_numpy()[j, ci] > 0), (px / E["pb"][j, ci] - 1) * 100, np.nan))
    ps = pd.Series(np.where(ok & (S.to_numpy()[j, ci] > 0), (1 - px / E["ps"][j, ci]) * 100, np.nan))
    yr, y, ret = sg["date"].str[:4].astype(int), sg["yd"] * 100, sg["ret"] * 100
    for nm, x, bins, labs in (("信用で買っている人の含み損益（合図の日）", pl, [-np.inf, -10, 0, 5, 10, 20, np.inf], ["−10%以下", "−10〜0%", "0〜+5%", "+5〜+10%", "+10〜+20%", "+20%以上"]),
                              ("信用で売っている人の含み損益（合図の日。マイナス＝踏まれている）", ps, [-np.inf, -20, -10, -5, 0, np.inf], ["−20%以下", "−20〜−10%", "−10〜−5%", "−5〜0%", "0%以上"])):
        R += [f"## ④ A1 の合図：{nm}", "", "| 区分 | " + " | ".join(q[0] for q in P3) + " | 勝率 あり／なし | 平均 あり／なし |", "|---|" + "---|" * 6]
        have, cut = x.notna(), pd.cut(x, bins, labels=labs)
        for l_ in labs:
            m = (cut == l_) & have
            if m.sum() < 50:
                continue
            c = [cdiff(y[have & (yr >= a) & (yr < z)], m[have & (yr >= a) & (yr < z)], sg["mon"]) for _, a, z in P3]
            q, o = ret[m], ret[have & ~m]
            R.append(f"| {l_} | " + " | ".join(fc(z) for z in c) + f" | {(q > 0).mean() * 100:.0f}%／{(o > 0).mean() * 100:.0f}% | {q.mean():+.1f}%／{o.mean():+.1f}% |")
        R.append("")
    open(os.path.join(M5.OUT, "cost_eval.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
