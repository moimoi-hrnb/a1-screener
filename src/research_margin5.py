"""信用残の段に出す「信用の判定」を決める検証（J-Quants で過去10年、JPX の実際の数字＝株探と同じ）。

margin4 は1つずつのサインを調べた。ここでは「結局、買ってよいのか・避けるのか・持ち株はどうするのか」を決めるため、次の3つを確かめる。
値の作り方は margin4 と同じ：申込日の3営業日後の終値から（公表後）。同じ日・同じ売買代金の大きさ（5段階）の銘柄の平均との差。週を1点とし、期間の重なりは Newey-West で補正
① 状態の段階：売残の重さ（売残÷20日平均出来高）と、組み合わせ
   組み合わせは 2016–20年で |t|≥3（60営業日後）のものを選び、2021–26年で同じ向き・|t|≥2、かつ20営業日後も両方の期間で同じ向きなら合格
   合格しても、土台（売残の重さだけの段階）の中での差が 2021–26年に |t|≥2 で無ければ「上乗せなし」とする
② 買うとき：A1 の合図の日の状態（同じ月の合図の平均との差、決済まで）
③ 持っているとき：A1 で買った銘柄を持っている間の、毎週の状態ごとの「そこから決済までの残りの損益」。同じ月に持っていたほかの銘柄の平均との差と、残りの損益そのもの
   売りの合図にする基準（先に決めた）：残りの損益の差が誤差の2.5倍以上マイナス、3期間とも同じ向き、かつ残りの損益そのものがマイナス（持ち続けるより手放したほうが得）
注意：上場廃止の銘柄はほぼ入っていない
出力：research/margin5_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_rank2 as R2  # noqa: E402
from research_margin3 import load_adj  # noqa: E402
from research_margin4 import dl_all, nw_t  # noqa: E402
from research_signs import cdiff  # noqa: E402

OUT = R2.OUT
P3 = [("2016–19", 2016, 2020), ("2020–22", 2020, 2023), ("2023–26", 2023, 2027), ("全期間", 2016, 2027)]
P2 = [("2016–20", 2016, 2021), ("2021–26", 2021, 2027)]


def dims(X):
    """分け方。それぞれ {名前: 条件}"""
    sd, bd, up = X["sd"], X["bd"], X["up"]
    ratio = X["b"] / X["s"].where(X["s"] > 0)
    s4, b4 = X["s"] / X["s4"].where(X["s4"] > 0), X["b"] / X["b4"].where(X["b4"] > 0)
    return {
        "売残": {"売残0": sd == 0, "売残0.1日未満": (sd > 0) & (sd < .1), "売残0.1〜0.3日": (sd >= .1) & (sd < .3), "売残0.3〜1日": (sd >= .3) & (sd < 1), "売残1〜3日": (sd >= 1) & (sd < 3), "売残3日以上": sd >= 3},
        "買残": {"買残1日未満": bd < 1, "買残1〜5日": (bd >= 1) & (bd < 5), "買残5〜10日": (bd >= 5) & (bd < 10), "買残10日以上": bd >= 10},
        "売残の4週": {"売残1.5倍以上に増": s4 >= 1.5, "売残3割以上減": s4 <= .7},
        "買残の4週": {"買残1.5倍以上に増": b4 >= 1.5, "買残3割以上減": b4 <= .7},
        "倍率": {"倍率1未満": ratio < 1, "倍率1〜3": (ratio >= 1) & (ratio < 3), "倍率3〜10": (ratio >= 3) & (ratio < 10), "倍率10以上": ratio >= 10},
        "50日線": {"50日線の上": up == 1, "50日線の下": up == 0},
        "20日の騰落": {"20日+15%以上": X["r20"] >= .15, "20日−10%以下": X["r20"] <= -.10},
    }


LEVEL = ["売残0", "売残0.3日未満", "売残0.3〜1日", "売残1〜3日", "売残3日以上"]


def level(X):
    sd = X["sd"]
    return np.select([sd == 0, sd < .3, sd < 1, sd < 3, sd >= 3], [0, 1, 2, 3, 4], -1)


def build(S, B, C, O, V):
    AV = V.rolling(20, min_periods=15).mean()
    TV = (C * V).rolling(20, min_periods=15).mean()
    MA50 = C.rolling(50, min_periods=40).mean()
    idx, recs = C.index, []
    for k, d in enumerate(S.index):
        i0 = idx.searchsorted(d, side="right") - 1
        pos = i0 + 3
        if i0 < 25 or k < 4 or pos >= len(idx):
            continue
        df = pd.DataFrame({"s": S.iloc[k], "b": B.iloc[k], "s4": S.iloc[k - 4], "b4": B.iloc[k - 4], "av": AV.iloc[i0], "tv": TV.iloc[i0],
                           "up": (C.iloc[i0] > MA50.iloc[i0]).astype(float).where(MA50.iloc[i0].notna()), "r20": C.iloc[i0] / C.iloc[i0 - 20] - 1})
        for h in (20, 60):
            df[f"x{h}"] = C.iloc[pos + h] / C.iloc[pos] - 1 if pos + h < len(idx) else np.nan
        df = df.dropna(subset=["s", "b", "av", "tv"])
        df = df[(df["av"] > 0) & (df["tv"] >= 1e8) & (df["b"] + df["s"] > 0)]
        if len(df) < 50:
            continue
        df["d"], df["pos"] = d, pos
        recs.append(df.reset_index(names="c"))
    A = pd.concat(recs, ignore_index=True)
    A["sd"], A["bd"], A["y"] = A["s"] / A["av"], A["b"] / A["av"], A["d"].dt.year
    A["tq"] = A.groupby("d")["tv"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
    for h in (20, 60):
        x = A[f"x{h}"].clip(-.9, 3)
        A[f"raw{h}"] = x * 100
        e = x - x.groupby([A["d"], A["tq"]]).transform("mean")
        A[f"e{h}"] = e * 100
        w = (x > x.groupby([A["d"], A["tq"]]).transform("median")).astype(float).where(x.notna())
        A[f"w{h}"] = w * 100
    return A


def st(A, m, col, a, z, lag, base=None):
    """週ごとの平均（base があれば base の中の平均との差）→ 平均と NW の誤差"""
    s = (A["y"] >= a) & (A["y"] < z) & A[col].notna()
    g = A[s & m].groupby("d")[col].agg(["mean", "count"])
    x = g["mean"][g["count"] >= 5]
    if base is not None:
        o = A[s & base & ~m].groupby("d")[col].agg(["mean", "count"])
        x = (x - o["mean"][o["count"] >= 5]).dropna()
    if len(x) < 20:
        return None
    t = nw_t(x.to_numpy(), lag)
    return float(x.mean()), float(t), int((s & m).sum())


def f(z, sg=True):
    return "—" if z is None else f"{z[0]:+.2f}（t{z[1]:+.1f}）" if sg else f"{z[0]:.0f}%"


def part1(A):
    L = ["## ① 売残の重さの段階（全銘柄）", "", "| 状態 | 割合 | 20日後 2016–19／2020–22／2023–26 | 60日後 2016–19／2020–22／2023–26 | 60日後 全期間 | 似た銘柄に勝った割合（60日後）全期間・2023–26 | 60日後の騰落そのもの 全期間・2023–26 | 上がった割合 |", "|---|---|---|---|---|---|---|---|"]
    lv = pd.Series(level(A), index=A.index)
    A["lv"] = lv
    for i, nm in enumerate(LEVEL):
        m = lv == i
        r = A[m & A["raw60"].notna()]
        L.append(f"| {nm} | {m.mean() * 100:.1f}% | " + "／".join(f(st(A, m, 'e20', a, z, 4)) for _, a, z in P3[:3]) + " | " + "／".join(f(st(A, m, 'e60', a, z, 12)) for _, a, z in P3[:3]) + f" | {f(st(A, m, 'e60', 2016, 2027, 12))} | {r['w60'].mean():.0f}%・{r.loc[r['y'] >= 2023, 'w60'].mean():.0f}% | {r['raw60'].mean():+.1f}%・{r.loc[r['y'] >= 2023, 'raw60'].mean():+.1f}% | {(r['raw60'] > 0).mean() * 100:.0f}% |")
    D = dims(A)
    items = [(dn, n, m.fillna(False).astype(bool)) for dn, q in D.items() for n, m in q.items()]
    cand = [((a[1],), a[2]) for a in items]
    cand += [((a[1], b[1]), a[2] & b[2]) for a, b in itertools.combinations(items, 2) if a[0] != b[0]]
    byn = {n: (dn, m) for dn, n, m in items}
    cand += [((a, b, c), byn[a][1] & byn[b][1] & byn[c][1]) for a in D["売残"] for b in D["買残"] for c in list(D["50日線"]) + list(D["売残の4週"]) + list(D["買残の4週"])]
    n1 = n2 = 0
    res = []
    for nm, m in cand:
        if m.sum() < 2000:
            continue
        e = [st(A, m, "e60", a, z, 12) for _, a, z in P2]
        g = [st(A, m, "e20", a, z, 4) for _, a, z in P2]
        if not all(e) or not all(g):
            continue
        n1 += 1
        if abs(e[0][1]) < 3:
            continue
        n2 += 1
        sg = np.sign(e[0][0])
        if np.sign(e[1][0]) != sg or abs(e[1][1]) < 2 or any(np.sign(x[0]) != sg for x in g):
            continue
        # 土台（売残の重さだけの段階）の中での差：同じ段階のほかの銘柄と比べる
        ls = A.loc[m, "lv"].value_counts(normalize=True)
        k = ls.index[0]
        ad = [st(A, m & (lv == k), "e60", a, z, 12, base=(lv == k)) for _, a, z in P2] if ls.iloc[0] < .999 or m.sum() < (lv == k).sum() * .98 else None
        r3 = [st(A, m, "e60", a, z, 12) for _, a, z in P3]
        res.append((r3[-1][0], nm, m, r3, LEVEL[k], ad))
    res.sort(key=lambda r: r[0])
    L += ["", f"### 組み合わせ（試した {n1}、2016–20 で選ばれた {n2}、答え合わせも合格 {len(res)}）", "", "| 組み合わせ | 割合 | 60日後 2016–19／2020–22／2023–26 | 全期間 | いちばん多い段階 | その段階の中での上乗せ 2016–20／2021–26 | 上乗せ |", "|---|---|---|---|---|---|---|"]
    show = res if len(res) <= 44 else res[:22] + res[-22:]
    for v, nm, m, r3, k, ad in show:
        ok = ad and all(ad) and np.sign(ad[0][0]) == np.sign(ad[1][0]) == np.sign(v) and abs(ad[1][1]) >= 2 and abs(ad[0][1]) >= 2
        L.append(f"| {' × '.join(nm)} | {m.mean() * 100:.1f}% | " + "／".join(f(x) for x in r3[:3]) + f" | {f(r3[3])} | {k} | {'—' if not ad else '／'.join(f(x) for x in ad)} | {'**あり**' if ok else 'なし'} |")
    return L + [""], res, lv


def state_at(S, B, AV, MA50, C, sg_dates, codes, pub=5):
    """その日の前に公表済みの信用残で、状態の材料を集める"""
    wk, idx = S.index, C.index
    si, ci = {c: i for i, c in enumerate(S.columns)}, {c: i for i, c in enumerate(C.columns)}
    Sv, Bv, Av, Mv, Cv = S.to_numpy(), B.to_numpy(), AV.to_numpy(), MA50.to_numpy(), C.to_numpy()
    F = {k: np.full(len(codes), np.nan) for k in ("s", "b", "s4", "b4", "av", "up", "r20")}
    jj = wk.searchsorted(pd.to_datetime(sg_dates) - pd.Timedelta(days=pub), side="right") - 1
    pp = idx.searchsorted(pd.to_datetime(sg_dates), side="right") - 1
    for i, (c, j, p) in enumerate(zip(codes, jj, pp)):
        if c not in si or c not in ci or j < 4 or p < 25:
            continue
        a, q = si[c], ci[c]
        F["s"][i], F["b"][i], F["s4"][i], F["b4"][i], F["av"][i] = Sv[j, a], Bv[j, a], Sv[j - 4, a], Bv[j - 4, a], Av[p, q]
        F["r20"][i] = Cv[p, q] / Cv[p - 20, q] - 1
        F["up"][i] = np.nan if not Mv[p, q] == Mv[p, q] else float(Cv[p, q] > Mv[p, q])
    X = pd.DataFrame(F)
    X["sd"], X["bd"] = X["s"] / X["av"].where(X["av"] > 0), X["b"] / X["av"].where(X["av"] > 0)
    return X


def fc(c):
    return "—" if not c else f"{c['m']:+.1f}±{c['se']:.1f}（{c['n']}）"


def main():
    S, B = load_adj()
    pr = dl_all([f"{c}.T" for c in S.columns])
    C, O, V = (pd.DataFrame({t[:-2]: p[k] for t, p in pr.items() if p is not None and len(p)}).sort_index().astype("float64") for k in ("close", "open", "volume"))
    k = C.index >= "2015-06-01"
    sg = R2.RK.prep(json.load(open(os.path.join(OUT, "rank_trades.json")))["jp"])
    run(S, B, C[k], O[k], V[k], sg[sg["date"] >= "2017-01-20"].reset_index(drop=True))


def run(S, B, C, O, V, sg, save=True):
    cols = [c for c in S.columns if c in C.columns]
    S, B = S[cols].astype(float), B[cols].astype(float)
    A = build(S, B, C, O, V)
    print("points", len(A), flush=True)
    R = ["# 信用の判定を決める検証（10年・J-Quants、自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), "",
         f"データ：申込日 {S.index[0].date()}〜{S.index[-1].date()}（{len(S)}週）、売買代金の20日平均1億円以上、{A['c'].nunique():,}銘柄、のべ{len(A):,}", ""]
    L, res, _ = part1(A)
    R += L
    AV, MA50 = V.rolling(20, min_periods=15).mean(), C.rolling(50, min_periods=40).mean()
    # ② 買うとき
    X = state_at(S, B, AV, MA50, C, sg["date"], [t[:-2] for t in sg["tic"]])
    have = X["sd"].notna() & (X["s"] + X["b"] > 0)
    lv = pd.Series(level(X), index=X.index).where(have, -1)
    yr = sg["date"].str[:4].astype(int)
    names = [(LEVEL[i], lv == i) for i in range(5)]
    dx = {n: m.fillna(False).astype(bool) for q in dims(X).values() for n, m in q.items()}
    names += [(n, m & have) for n, m in dx.items() if not n.startswith("売残") or "4週" in n or "増" in n or "減" in n]
    top = [r for r in res if len(r[1]) > 1]
    for r in top[:8] + top[-8:]:
        m = have.copy()
        for n in r[1]:
            m &= dx[n]
        names.append((" × ".join(r[1]), m))
    R += ["## ② 買うとき：A1 の合図の日の状態（同じ月の合図の平均との差の「あり−なし」、％）", "", "| 状態 | 割合 | " + " | ".join(p[0] for p in P3) + " | 勝率 あり／なし | 平均 あり／なし | 2023–26 の平均 あり |", "|---|---|" + "---|" * 7]
    y, ret = sg["yd"] * 100, sg["ret"] * 100
    seen = set()
    for n, m in names:
        if n in seen:
            continue
        seen.add(n)
        c = [cdiff(y[have & (yr >= a) & (yr < z)], m[have & (yr >= a) & (yr < z)], sg["mon"]) for _, a, z in P3]
        p, q = ret[have & m], ret[have & ~m]
        if len(p) >= 30:
            R.append(f"| {n} | {m[have].mean() * 100:.1f}% | " + " | ".join(fc(x) for x in c) + f" | {(p > 0).mean() * 100:.0f}%／{(q > 0).mean() * 100:.0f}% | {p.mean():+.1f}%／{q.mean():+.1f}% | {ret[have & m & (yr >= 2023)].mean():+.1f}% |")
    # ③ 持っているとき
    idx, ci = C.index, {c: i for i, c in enumerate(C.columns)}
    Cv, Ov = C.to_numpy(), O.to_numpy()
    rows = []
    e0, x0 = idx.searchsorted(pd.to_datetime(sg["ed"])), idx.searchsorted(pd.to_datetime(sg["xd"]))
    dw = np.array([d.weekday() for d in idx])
    for i, (t, a, z, r) in enumerate(zip(sg["tic"], e0, x0, sg["ret"])):
        q = ci.get(t[:-2])
        if q is None or a >= len(idx) or z >= len(idx) or not Ov[a, q] > 0:
            continue
        for p in range(a + 1, z - 1):
            if dw[p] == 2 and Ov[p + 1, q] > 0:   # 水曜（火曜の夕方までに前の週末の残高が公表済み）。翌朝の寄りで手放すと考える
                rows.append((i, idx[p], t[:-2], ((1 + r) * Ov[a, q] / Ov[p + 1, q] - 1) * 100, (Ov[p + 1, q] / Ov[a, q] - 1) * 100))
    H = pd.DataFrame(rows, columns=["i", "date", "c", "rem", "now"])
    H["rem"] = H["rem"].clip(-50, 100)
    X = state_at(S, B, AV, MA50, C, H["date"], list(H["c"]))
    have = X["sd"].notna() & (X["s"] + X["b"] > 0)
    H["mon"] = H["date"].dt.strftime("%Y-%m")
    H["e"] = H["rem"] - H.groupby("mon")["rem"].transform("mean")
    lvb = state_at(S, B, AV, MA50, C, sg["date"], [t[:-2] for t in sg["tic"]])["sd"].to_numpy()[H["i"]]   # 買ったときの重さ
    lv = pd.Series(level(X), index=X.index).where(have, -1)
    yy = H["date"].dt.year
    dx = {n: m.fillna(False).astype(bool) for q in dims(X).values() for n, m in q.items()}
    N = [(LEVEL[i], lv == i) for i in range(5)] + [("売残1日以上（重い）", lv >= 3), ("持ってから重くなった（買ったときは1日未満）", (lv >= 3) & (lvb < 1)), ("売残1日以上で、含み益", (lv >= 3) & (H["now"] > 0)), ("売残1日以上で、含み損", (lv >= 3) & (H["now"] <= 0)),
                                                       ("売残1.5倍以上に増（0.3日以上）", dx["売残1.5倍以上に増"] & (X["sd"] >= .3)), ("買残10日以上", dx["買残10日以上"]), ("買残5日以上 × 50日線の下（しこり）", (X["bd"] >= 5) & dx["50日線の下"]), ("買残1.5倍以上に増 × 20日+15%以上", dx["買残1.5倍以上に増"] & dx["20日+15%以上"]), ("倍率1未満", dx["倍率1未満"]), ("比べる用：50日線の下", dx["50日線の下"])]
    R += ["", f"## ③ 持っているとき：そこから決済までの残りの損益（A1 で買った銘柄、のべ{int(have.sum()):,}週）", "", "| 状態 | 割合 | 差 " + " | 差 ".join(p[0] for p in P3) + " | 残りの損益そのもの 全期間・2023–26 | プラスの割合 | 売りの合図 |", "|---|---|" + "---|" * 7]
    for n, m in N:
        m = m & have
        c = [cdiff(H["e"][have & (yy >= a) & (yy < z)], m[have & (yy >= a) & (yy < z)], H["mon"]) for _, a, z in P3]
        p = H.loc[m, "rem"]
        if len(p) < 30:
            continue
        good = all(c) and c[3]["m"] <= -2.5 * c[3]["se"] and all(x["m"] < 0 for x in c[:3]) and p.mean() < 0
        R.append(f"| {n} | {m[have].mean() * 100:.1f}% | " + " | ".join(fc(x) for x in c) + f" | {p.mean():+.1f}%・{H.loc[m & (yy >= 2023), 'rem'].mean():+.1f}% | {(p > 0).mean() * 100:.0f}% | {'**なる**' if good else 'ならない'} |")
    if save:
        open(os.path.join(OUT, "margin5_eval.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
