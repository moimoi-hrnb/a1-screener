"""信用の「需給が良い状態（追い風）」はあるか。見つけるための検証（合格したら research_margin6・サイトの mgV に入れる）。

きっかけ：margin6 の「ふつう」（売残0.1〜0.3日分くらい・買残5日分未満）が3期間とも良かった。後から見つけたものなので、次の順で疑う。
① 条件を 2016–20年だけで選び、2021–26年で答え合わせ（60営業日後、20営業日後）
② 値動きの勢い（20・60・120日の騰落、52週高値からの位置、50日線からの離れ）・値動きの荒さ・売買代金の大きさを差し引いた後（差し引き1）、さらに貸借銘柄かどうかも差し引いた後（差し引き2）でも残るか
③ 同じ銘柄の中で、その状態の時期はほかの時期より良いか（チャートの背景色は「時期」を示すため）
④ A1 の合図（決済まで、同じ月の合図の平均との差）
⑤ 条件の数字を少し動かしても同じか
合格（先に決めた）：①の答え合わせで t≥2、②の差し引き2で全期間 t≥2 かつ3期間ともプラス、③がプラス（t≥2）、④が全期間で2標準誤差以上プラスではっきり逆の期間が無い
値の作り方は margin5 と同じ。出力：research/margin7_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cost as K  # noqa: E402
import research_cost3 as K3  # noqa: E402

M5, P3, f, fc = K.M5, K.P3, K.f, K.fc
P2 = M5.P2


def grid(X):
    """試す条件。{(売残の下, 上, 買残の下, 上, 追加): 条件}"""
    sd, bd = X["sd"], X["bd"]
    ex = {"": True, "買い方が含み益": X["pl"] >= 0, "売り方が含み損5%以上": X["ps"] <= -.05, "買残が4週で減": X["b"] < X["b4"], "売残が4週で増": X["s"] > X["s4"], "50日線の上": X["up"] == 1}
    out = {}
    for lo, hi, bl, bh in itertools.product((0, .03, .05, .1, .15, .2), (.2, .3, .5, .7, 1.), (0, .3, .5, 1.), (1., 2., 3., 5.)):
        if lo >= hi or bl >= bh:
            continue
        m = (sd > lo if lo == 0 else sd >= lo) & (sd < hi) & (bd >= bl) & (bd < bh)
        for n, e in ex.items():
            if n and (lo, hi, bl) not in ((.1, .3, 0), (.05, .3, 0), (.1, .5, 0), (0, .3, 0)):
                continue
            out[(lo, hi, bl, bh, n)] = m & e
    return out


def nm(k):
    lo, hi, bl, bh, n = k
    return f"売残{lo:g}〜{hi:g}日分・買残{bl:g}〜{bh:g}日分" + (f"・{n}" if n else "")


def resid(A, Z, extra=None):
    er = pd.Series(np.nan, index=A.index)
    ok = Z.notna().all(axis=1) & A["e60"].notna()
    for _, ix in A[ok].groupby("d").groups.items():
        if len(ix) >= 200:
            z = Z.loc[ix].to_numpy()
            M = [np.ones(len(ix)), z, z ** 2] + ([extra.loc[ix].to_numpy()] if extra is not None else [])
            M, y = np.column_stack(M), A.loc[ix, "e60"].to_numpy()
            er.loc[ix] = y - M @ np.linalg.lstsq(M, y, rcond=None)[0]
    return er


def main():
    S, B, X = K.load_px()
    C, V, O = X["close"], X["volume"], X["open"]
    vol, pw, _ = K.weekly(S, C, X["high"], X["low"], V)
    Eb, Es = K3.estimate(S.index, list(C.columns), vol, pw)
    Q, _ = K3.raw()
    LN = (Q["sS"].reindex(index=S.index, columns=C.columns).fillna(0) > 0).rolling(12, min_periods=1).max().to_numpy()   # 12週のうちに制度信用の売りがある＝貸借銘柄
    Cn, si = C.ffill().to_numpy(), {c: i for i, c in enumerate(C.columns)}
    ip = C.index.searchsorted(S.index, side="right") - 1
    A = M5.build(S, B, C, O, V)
    j, k = A["c"].map(si).to_numpy(), A["d"].map({d: n for n, d in enumerate(S.index)}).to_numpy()
    i = ip[k]
    c0 = Cn[i, j]
    A["pl"], A["ps"], A["ln"] = c0 / Eb[k, j] - 1, 1 - c0 / Es[k, j], LN[k, j]
    sd20 = C.pct_change(fill_method=None).rolling(20, min_periods=15).std().to_numpy()[i, j]
    F = {"r20": A["r20"], "r60": c0 / Cn[np.maximum(i - 60, 0), j] - 1, "r120": c0 / Cn[np.maximum(i - 120, 0), j] - 1, "h52": c0 / C.rolling(252, min_periods=120).max().to_numpy()[i, j],
         "d50": c0 / C.rolling(50, min_periods=40).mean().to_numpy()[i, j] - 1, "sd": sd20, "tv": A["tv"]}
    Z = pd.DataFrame(F).groupby(A["d"]).rank(pct=True) - .5
    A["er"], A["er2"] = resid(A, Z), resid(A, Z, A[["ln"]])
    # ③ 同じ銘柄の中：銘柄ごとの平均を引く（26週以上ある銘柄）
    n = A.groupby("c")["er"].transform("count")
    A["fe"] = (A["er"] - A.groupby("c")["er"].transform("mean")).where(n >= 26)
    G = grid(A)
    print("points", len(A), "grid", len(G), flush=True)
    R = ["# 信用の「需給が良い状態」を探す（自動生成）", "", (__doc__ or "").split("値の作り方")[0].strip(), "",
         f"データ：{S.index[0].date()}〜{S.index[-1].date()}（{len(S)}週）、売買代金1億円以上、のべ{len(A):,}。貸借銘柄 {A['ln'].mean() * 100:.0f}%", ""]
    st = lambda m, col, p, lag=12: M5.st(A, m, col, p[1], p[2], lag)  # noqa: E731
    # A1
    sg = M5.R2.RK.prep(json.load(open(os.path.join(M5.OUT, "rank_trades.json")))["jp"])
    sg = sg[sg["date"] >= "2017-01-20"].reset_index(drop=True)
    codes = [t[:-2] for t in sg["tic"]]
    AV, MA50 = V.rolling(20, min_periods=15).mean(), C.rolling(50, min_periods=40).mean()
    Xs = M5.state_at(S, B, AV, MA50, C, sg["date"], codes)
    kk = S.index.searchsorted(pd.to_datetime(sg["date"]) - pd.Timedelta(days=5), side="right") - 1
    pp = C.index.searchsorted(pd.to_datetime(sg["date"]), side="right") - 1
    g = lambda a, r: np.array([a[x, si[c]] if c in si and x >= 0 else np.nan for x, c in zip(r, codes)], float)  # noqa: E731
    cs = g(Cn, pp)
    Xs["pl"], Xs["ps"], Xs["ln"] = cs / g(Eb, kk) - 1, 1 - cs / g(Es, kk), g(LN, kk)
    have = Xs["sd"].notna() & (Xs["s"] + Xs["b"] > 0)
    GX = grid(Xs)
    yr, y, ret = sg["date"].str[:4].astype(int), sg["yd"] * 100, sg["ret"] * 100

    def a1(mx, base=None):
        h = have if base is None else have & base
        out = []
        for _, a, z in P3:
            q = h & (yr >= a) & (yr < z)
            out.append(K.cdiff(y[q], mx[q], sg["mon"]))
        return out

    def row(n, m, mx):
        m = m.fillna(False).astype(bool)
        e, r2, fe, ca = [st(m, "e60", p) for p in P3], [st(m, "er2", p) for p in P3], [st(m, "fe", p) for p in P3], a1(mx)
        e2 = st(m, "e60", P2[1])
        ok = bool(e2 and e2[1] >= 2 and all(r2) and r2[3][1] >= 2 and all(x[0] > 0 for x in r2[:3]) and fe[3] and fe[3][1] >= 2 and ca[3] and ca[3]["m"] >= 2 * ca[3]["se"] and all(not x or x["m"] > -x["se"] for x in ca[:3]))
        p, q = ret[have & mx], ret[have & ~mx]
        w = A.loc[m & A["w60"].notna(), "w60"].mean()
        return f"| {n} | {m.mean() * 100:.1f}% | " + "／".join(f(x) for x in e[:3]) + f" | {f(e[3])} | {f(st(m, 'e20', P3[3], 4))} | {w:.0f}% | {f(st(m, 'er', P3[3]))} | " + "／".join(f(x) for x in r2[:3]) + f" | {f(r2[3])} | " + "／".join(f(x) for x in fe[:3]) + f" | {f(fe[3])} | " + "／".join(fc(x) for x in ca[:3]) + f" | {fc(ca[3])} | " + (f"{(p > 0).mean() * 100:.0f}%／{(q > 0).mean() * 100:.0f}%・{p.mean():+.1f}%／{q.mean():+.1f}%" if len(p) > 30 else "—") + f" | {'**合格**' if ok else '—'} |", ok
    H = ["| 条件 | 割合 | 60日後 2016–19／2020–22／2023–26 | 全期間 | 20日後 | 勝った割合 | 差し引き1 全期間 | 差し引き2 3期間 | 全期間 | 同じ銘柄の中 3期間 | 全期間 | A1 3期間 | 全期間 | A1 勝率・平均 あり／なし | 合格 |", "|" + "---|" * 15]
    # ① 2016–20 で選ぶ
    sel = []
    for key, m in G.items():
        m = m.fillna(False).astype(bool)
        if m.mean() < .03:
            continue
        a = st(m, "er2", P2[0])
        b = st(m, "e60", P2[0])
        if a and b:
            sel.append((min(a[1], b[1]), key))
    sel.sort(key=lambda z: -z[0])
    R += [f"## ① 2016–20年だけで選んだ上位（{len(sel)}通りから、差し引き2と素の差の t の小さいほうが大きい順）", "", "| 条件 | 割合 | 2016–20 素／差し引き2 | 答え合わせ 2021–26 素／差し引き2 |", "|---|---|---|---|"]
    for v, key in sel[:20]:
        m = G[key].fillna(False).astype(bool)
        R.append(f"| {nm(key)} | {m.mean() * 100:.0f}% | {f(st(m, 'e60', P2[0]))}／{f(st(m, 'er2', P2[0]))} | {f(st(m, 'e60', P2[1]))}／{f(st(m, 'er2', P2[1]))} |")
    pos = [k for _, k in sel if (z := st(G[k].fillna(False).astype(bool), "er2", P2[1])) and z[0] > 0]
    R += ["", f"全{len(sel)}通りのうち、答え合わせ（差し引き2）でもプラス：{len(pos)}", ""]
    # ②〜④
    ng = lambda D: (D["sd"] >= 1) | (D["bd"] >= 5)  # noqa: E731
    okd = lambda D: (D["sd"] > 0) & (D["sd"] < .1) & (D["bd"] < 1)  # noqa: E731
    nmd = lambda D: ~ng(D) & ~okd(D) & ~((D["sd"] >= .3) | (D["sd"] == 0))  # noqa: E731
    base = [("いまの「ふつう」のうち良かった部分（margin6 の nm）", nmd(A), nmd(Xs)),
            ("├ 売残0.1〜0.3日分・買残1日分未満", G[(.1, .3, 0, 1., "")], GX[(.1, .3, 0, 1., "")]), ("├ 売残0.1〜0.3日分・買残1〜5日分", G[(.1, .3, 1., 5., "")], GX[(.1, .3, 1., 5., "")]),
            ("└ 売残0.1日分未満・買残1〜5日分", (A["sd"] > 0) & (A["sd"] < .1) & (A["bd"] >= 1) & (A["bd"] < 5), (Xs["sd"] > 0) & (Xs["sd"] < .1) & (Xs["bd"] >= 1) & (Xs["bd"] < 5)),
            ("貸借銘柄だけ：margin6 の nm", nmd(A) & (A["ln"] == 1), nmd(Xs) & (Xs["ln"] == 1)), ("貸借銘柄（それだけ）", A["ln"] == 1, Xs["ln"] == 1),
            ("参考：旧 追い風", okd(A), okd(Xs)), ("参考：避ける", ng(A), ng(Xs))]
    R += ["## ②〜④ 主な条件", ""] + H + [row(*b)[0] for b in base]
    R += ["", "2016–20年で選んだ上位5つ", ""] + H + [row(nm(k), G[k], GX[k])[0] for _, k in sel[:5]]
    # ⑤
    R += ["", "## ⑤ 数字を動かす（買残の下限なし・追加なし。60日後 全期間 素／差し引き2／A1 全期間）", "", "| 売残 | " + " | ".join(f"買残{b:g}日分未満" for b in (1., 2., 3., 5.)) + " |", "|---|" + "---|" * 4]
    for lo, hi in itertools.product((0, .05, .1, .15, .2), (.3, .5, .7, 1.)):
        L = []
        for bh in (1., 2., 3., 5.):
            k = (lo, hi, 0, bh, "")
            m = G[k].fillna(False).astype(bool)
            L.append(f"{f(st(m, 'e60', P3[3]))}／{f(st(m, 'er2', P3[3]))}／{fc(a1(GX[k])[3])}")
        R.append(f"| {lo:g}〜{hi:g} | " + " | ".join(L) + " |")
    R += ["", "追加の条件（売残0.1〜0.3日分・買残5日分未満に足す）", ""] + H + [row(n or "（足さない）", G[(.1, .3, 0, 5., n)], GX[(.1, .3, 0, 5., n)])[0] for n in ("", "買い方が含み益", "売り方が含み損5%以上", "買残が4週で減", "売残が4週で増", "50日線の上")]
    open(os.path.join(M5.OUT, "margin7_eval.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
