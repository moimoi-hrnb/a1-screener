"""B24（Simple Volume Plus）に B2（Trading Value Pro）を統合すると、成績の見分けが良くなるか。日本株。

翌日の寄りで買い、同じ日の全銘柄の平均との差（%）。売買代金の20日平均1億円以上、2008〜26年
① 統合の上限：B24 が見ている数字だけ／B2 の数字を全部足す で、それぞれ機械学習（木の集まり）に覚えさせ、覚えさせていない後の期間で比べる。
   〜2014年で覚えて2015–19、〜2019年で2020–22、〜2022年で2023–26（答えが重なる最後の60営業日は使わない）
   毎日の点数の上位1割−下位1割、下位3%（避けたい日）の成績。「統合−B24だけ」を月ごとのかたまりの誤差で測る
   合格（先に決めた）：上位1割−下位1割の「統合−B24だけ」が、覚えさせていない全期間で誤差の2.5倍以上プラス、かつ3期間とも プラス
   B2 には値段の位置（60日の範囲のどこか、新高値）も入っているので、「B24＋値段の位置だけ」とも比べ、売買代金の情報の上乗せを分ける
② 注意の絞り込み：B24 の注意（▼▼・▼・極端に少ない・細り）が出た日を B2 の状態で分け、あり−なし。2008–19 で誤差の2.5倍以上のものを選び、2020–26 で同じ向き・2倍以上なら合格
③ A1 の合図の日：B2 の状態の あり−なし（同じ月の合図の平均との差、決済まで）。全期間で2.5倍以上、4期間のうち測れる期間が全部同じ向きなら合格
④ 寄らずS高：+14%以上で高値引けした日（S高のおよその代わり）の翌日。その銘柄の過去の平均（3回以上）が、次の回を言い当てるか
偶然の合格：でたらめな株価で流すと、②は70通りに1つ、③は23通りに1つが合格した。1つや2つの合格は偶然でも出る
注意：上場廃止の銘柄はほぼ入っていない。日次回転率（発行株数が要る）は昔の株数が無いので調べていない
出力：research/tover6_summary.md
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_signs as SG  # noqa: E402
import research_tover as T1  # noqa: E402
import research_tover3 as T3  # noqa: E402
import research_volume as RV  # noqa: E402

FOLD = [("2015–19", 2015, 2020), ("2020–22", 2020, 2023), ("2023–26", 2023, 2027)]
A1P = [("2008–14", 2008, 2015), ("2015–19", 2015, 2020), ("2020–22", 2020, 2023), ("2023–26", 2023, 2027), ("全期間", 2008, 2027)]


def feats(C, O, H, L, V):
    P = C.shift(1)
    ch = C / P - 1
    rg = (H - L).where(H > L)
    tv = (H + L + C) / 3 * V.fillna(0)
    v50 = V.rolling(50, min_periods=30).mean()
    b24 = {"出来高の倍率": np.log(V / v50), "騰落": ch, "引けの位置": (C - L) / rg, "細り": V.rolling(20, min_periods=12).mean() / V.rolling(120, min_periods=72).mean()}
    z = V.fillna(0)
    b24["上げの比べ"] = np.log1p(V / z.where(ch < 0, 0).rolling(10).max().shift(1).replace(0, np.nan))
    b24["下げの比べ"] = np.log1p(V / z.where(ch > 0, 0).rolling(10).max().shift(1).replace(0, np.nan))
    b24["1年の最大との比"] = V / V.rolling(252, min_periods=250).max().shift(1)
    s20, s60 = tv.rolling(20).mean(), tv.rolling(60).mean()
    lg = np.log(tv.where(tv > 0))
    med = lg.rolling(60).median()
    sd = ((lg - med).abs().rolling(60).median() * 1.4826).shift(1).replace(0, np.nan)
    lr = np.log(C / P)
    bf = T3.ncdf(lr / lr.rolling(60).std(ddof=0))
    t50 = tv.rolling(50).sum()
    net = (tv * (2 * bf - 1)).fillna(0).rolling(50).sum() / t50
    ud = np.log((tv.where(ch > 0, 0).rolling(50).sum() + 1) / (tv.where(ch < 0, 0).rolling(50).sum() + 1)).clip(-3, 3)
    sl = (-2 * s20.shift(4) - s20.shift(3) + s20.shift(1) + 2 * s20) / 10 / s20
    dep = (tv / (ch.abs() * 100).clip(lower=.05)).rolling(20).median()
    rv = tv / s20.shift(1)
    hot = (rv >= np.exp(sd)).astype("int8").rolling(10).sum()
    b2 = {"平常比": np.log(rv.where(rv > 0)), "平常比の異常さ": (lg - med.shift(1)) / sd, "買いの割合": bf, "50日の資金の向き": net, "上げ下げの売買代金の比": ud, "20日平均の傾き": sl,
          "20日平均÷60日平均": s20 / s60, "1%動かす額の変化": np.log(dep / dep.shift(20)), "活況の日数": hot, "売買代金の大きさ": np.log(s20.where(s20 > 0))}
    hi, lo = H.rolling(60).max(), L.rolling(60).min()
    px = {"60日の範囲の位置": (C - lo) / (hi - lo).where(hi > lo), "60日の新高値": C / C.rolling(60).max().shift(1)}
    return b24, b2, px


def states(F2, Fp):
    f = {**F2, **Fp}
    return {"50日の資金がプラス": f["50日の資金の向き"] > 0, "上げ下げの比 1.25以上": f["上げ下げの売買代金の比"] >= np.log(1.25), "上げ下げの比 0.8以下": f["上げ下げの売買代金の比"] <= np.log(.8),
            "20日平均が上向き": f["20日平均の傾き"] >= 0, "20日平均が60日平均より上": f["20日平均÷60日平均"] > 1, "1%動かす額が増えた": f["1%動かす額の変化"] > 0, "活況が10日に3日以上": f["活況の日数"] >= 3,
            "大口流入以上": f["平常比の異常さ"] >= 1.75, "買い優勢": f["買いの割合"] >= .55, "売り優勢": f["買いの割合"] <= .45, "高値圏（75%以上）": f["60日の範囲の位置"] >= .75, "安値圏（45%以下）": f["60日の範囲の位置"] <= .45}


def two(g, o, mm):
    """あり−なし と、月ごとのかたまりの誤差（両方を1本の回帰で）"""
    if len(g[0]) < 100 or len(o[0]) < 100:
        return None
    a, b = g[0].mean(), o[0].mean()
    n = max(g[1].max(), o[1].max()) + 1
    u = np.bincount(g[1], weights=g[0] - a, minlength=n) / len(g[0]) - np.bincount(o[1], weights=o[0] - b, minlength=n) / len(o[0])
    v = u @ u + sum(2 * (1 - k / 4) * (u[k:] @ u[:-k]) for k in (1, 2, 3))
    return a - b, np.sqrt(max(v, 1e-18))


def ml(X, t, names, h=20):
    from sklearn.ensemble import HistGradientBoostingRegressor as HG
    y, w, v = t.y[h]
    rng = np.random.default_rng(11)
    ncol = {k: i for i, k in enumerate(X[1])}
    M = X[0]
    P = {k: np.full(len(y), np.nan, "float32") for k in names}
    for nm, a, b in FOLD:
        fst = t.di[t.yy >= a].min()
        tr = np.nonzero(v & (t.di < fst - 60))[0]
        if len(tr) > 1000000:
            tr = np.sort(rng.choice(tr, 1000000, replace=False))
        te = np.nonzero(v & (t.yy >= a) & (t.yy < b))[0]
        for k, cs in names.items():
            c = [ncol[x] for x in cs]
            for seed in (1, 2):
                m = HG(max_iter=150, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=2000, l2_regularization=10, random_state=seed, early_stopping=False, max_features=.6)
                m.fit(M[np.ix_(tr, c)], np.clip(y[tr], -30, 30))
                q = m.predict(M[np.ix_(te, c)]) / 2
                P[k][te] = q if seed == 1 else P[k][te] + q
        print(nm, "done", flush=True)
    ok = np.isfinite(P[next(iter(names))])
    out = {}
    for k in names:
        r = pd.Series(P[k][ok]).groupby(t.di[ok]).rank(pct=True).to_numpy()
        d = pd.DataFrame({"d": t.di[ok], "y": y[ok], "w": w[ok], "r": r})
        g = d.groupby("d")
        nn = g.size()
        tp, bt, b3 = (d[c].groupby("d").agg({"y": "mean", "w": "mean"}) for c in (d.r > .9, d.r <= .1, d.r <= .03))
        ic = d.assign(q=d.y).groupby("d")[["r", "q"]].apply(lambda z: z.r.corr(z.q.rank()))
        out[k] = pd.DataFrame({"spread": tp.y - bt.y, "top": tp.y, "bot": bt.y, "b3": b3.y, "b3w": b3.w, "ic": ic * 100})[nn >= 50]
    day = pd.DataFrame({"yy": pd.Series(t.yy[ok]).groupby(t.di[ok]).first(), "mm": pd.Series(t.mm[ok]).groupby(t.di[ok]).first()})
    return out, day


def main():
    from research_margin4 import dl_all
    import research_rank2 as R2
    df = R2.RK.prep(json.load(open(os.path.join(RV.OUT, "rank_trades.json")))["jp"])
    df = df[df["date"] >= "2008-01-01"].reset_index(drop=True)
    u = pd.read_csv(os.path.join(RV.ROOT, "data", "universe_jp.csv"), dtype=str).dropna(subset=["code"]).drop_duplicates("code")
    run(dl_all(sorted(set(u["code"] + ".T") | set(df["tic"]))), df)


def run(px, df, floor=1e8, save=True):
    C, O, H, L, V = (x.astype("float64") for x in RV.frames(px))
    print(C.shape, flush=True)
    ok = np.array(((C * V).rolling(20, min_periods=14).mean() >= floor) & V.notna() & C.rolling(200, min_periods=150).mean().notna() & C.shift(1).notna() & (C.index.year >= 2008)[:, None])
    t = T1.Test(C, O, ok)
    b24, b2, pxf = feats(C, O, H, L, V)
    S = states(b2, pxf)
    A = T1.marks(C, O, H, L, V)
    cols = list(b24) + list(b2) + list(pxf)
    M = np.column_stack([{**b24, **b2, **pxf}[k].replace([np.inf, -np.inf], np.nan).to_numpy()[ok].astype("float32") for k in cols])
    k24, k2, kp = list(b24), list(b2), list(pxf)
    del b24, b2, pxf
    names = {"B24だけ": k24, "B24＋値段の位置": k24 + kp, "B24＋B2の売買代金": k24 + k2, "統合（全部）": cols, "B2だけ": k2 + kp}
    R = ["# B24 と B2 の統合の確かめ（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    f = lambda z: "—" if z is None else f"{z[0]:+.2f}±{z[1]:.2f}"  # noqa: E731
    PF = FOLD + [("覚えさせていない全期間", 2015, 2027)]
    for h in (20, 60):
        out, day = ml((M, cols), t, names, h)
        R += [f"## ① 統合の上限・{h}営業日後", "", "| 見る数字 | 期間 | 上位1割−下位1割 | 上位1割 | 下位1割 | 下位3%（避けたい日） | 下位3%の勝率の差 | 順位の相関×100 |", "|---|---|---|---|---|---|---|---|"]
        for k, o in out.items():
            for nm, a, b in PF:
                q = o[(day.yy >= a) & (day.yy < b)].dropna()
                R.append(f"| {k} | {nm} | " + " | ".join(f(RV.stat(q[c].to_numpy(), day.mm[q.index].to_numpy())) for c in ("spread", "top", "bot", "b3", "b3w", "ic")) + " |")
        R += ["", f"### 差（{h}営業日後）", "", "| 比べ方 | 期間 | 上位1割−下位1割 | 下位3% | 順位の相関×100 |", "|---|---|---|---|---|"]
        for x, z in (("統合（全部）", "B24だけ"), ("B24＋値段の位置", "B24だけ"), ("B24＋B2の売買代金", "B24だけ"), ("統合（全部）", "B24＋値段の位置")):
            dd, res = (out[x] - out[z]).dropna(), []
            for nm, a, b in PF:
                q = dd[(day.yy >= a) & (day.yy < b)]
                s = [RV.stat(q[c].to_numpy(), day.mm[q.index].to_numpy()) for c in ("spread", "b3", "ic")]
                res.append(s[0])
                R.append(f"| {x} − {z} | {nm} | " + " | ".join(f(i) for i in s) + " |")
            good = all(res) and res[-1][0] >= 2.5 * res[-1][1] and all(i[0] > 0 for i in res[:-1])
            R.append(f"| {x} − {z} | 判定 | {'**合格**' if good else '合格しない'} | | |")
        R.append("")
    # ②
    R += ["## ② 注意の絞り込み（あり−なし、％）", "", "| 注意 | B2 の状態 | 日数 | 2008–19（選ぶ） | 2020–26（答え合わせ） | 判定 |", "|---|---|---|---|---|---|"]
    ntry = npick = npass = 0
    for h in (20, 60):
        y, _, v = t.y[h]
        for k in ("▼▼ 飛びつき", "▼ 弱い形", "極端に少ない", "細り"):
            m = A[k].to_numpy()[ok] & v
            for sk, sm in S.items():
                g = sm.to_numpy()[ok]
                e, l = (two((y[m & g & p], t.mm[m & g & p]), (y[m & ~g & p], t.mm[m & ~g & p]), None) for p in (t.yy < 2020, t.yy >= 2020))
                if not e or not l:
                    continue
                ntry += 1
                if abs(e[0]) < 2.5 * e[1]:
                    continue
                npick += 1
                good = np.sign(e[0]) == np.sign(l[0]) and abs(l[0]) >= 2 * l[1]
                npass += good
                R.append(f"| {k}（{h}日） | {sk} | {int((m & g).sum()):,} | {f(e)} | {f(l)} | {'**合格**' if good else '合格しない'} |")
    R += ["", f"試した組み合わせ {ntry}、2008–19 で選ばれた {npick}、答え合わせも合格 {npass}（表は選ばれたものだけ）", ""]
    # ③
    pos = C.index.searchsorted(pd.to_datetime(df["date"]), side="right") - 1
    ci = {c: i for i, c in enumerate(C.columns)}
    j = np.array([ci.get(x, -1) for x in df["tic"]])
    gd = (pos >= 260) & (j >= 0)
    yd, yr = df["yd"].astype(float) * 100, df["date"].str[:4].astype(int)
    B = T3.b2(C, H, L, V, 1e9)
    J = {**S, **{k: B[k] for k in B if k.startswith("判断") or k in ("吸収", "ブレイク", "細り高値")}}
    R += ["## ③ A1 の合図の日（あり−なし、％、カッコは回数）", "", "| B2 の状態 | " + " | ".join(p[0] for p in A1P) + " | 判定 |", "|---|" + "---|" * 6]
    for k, m in J.items():
        z = np.zeros(len(df), bool)
        z[gd] = m.to_numpy()[pos[gd], j[gd]]
        c = []
        for _, a, b in A1P:
            q = ((yr >= a) & (yr < b)).to_numpy() & gd & yd.notna().to_numpy()
            c.append(SG.cdiff(yd[q], pd.Series(z[q], index=yd[q].index), df["mon"]))
        al, pr = c[-1], [x for x in c[:-1] if x]
        good = al and abs(al["m"]) >= 2.5 * al["se"] and len(pr) >= 3 and all(np.sign(x["m"]) == np.sign(al["m"]) for x in pr)
        R.append(f"| {k} | " + " | ".join("—" if not x else f"{x['m']:+.1f}±{x['se']:.1f}（{x['n']}）" for x in c) + f" | {'**合格**' if good else '合格しない'} |")
    # ④
    ch = C / C.shift(1) - 1
    lu = ((ch >= .14) & (C >= H * .9999)).to_numpy() & np.array((C * V).rolling(20, min_periods=14).mean() >= 1e7)
    ov, dy = (O.shift(-1) / C - 1).to_numpy() * 100, (C.shift(-1) / O.shift(-1) - 1).to_numpy() * 100
    ev = []
    for jj in range(C.shape[1]):
        ii = np.nonzero(lu[:, jj] & np.isfinite(ov[:, jj]) & np.isfinite(dy[:, jj]))[0]
        for n, i in enumerate(ii):
            pr = ii[:n]
            pr = pr[pr >= i - 2450]
            ev.append((C.index[i].year, (C.index[i].year - 2000) * 12 + C.index[i].month, np.clip(ov[i, jj], -40, 40), np.clip(dy[i, jj], -40, 40), len(pr), np.clip(ov[pr, jj], -40, 40).mean() if len(pr) else np.nan, np.clip(dy[pr, jj], -40, 40).mean() if len(pr) else np.nan))
    E = pd.DataFrame(ev, columns=["yr", "mm", "ov", "dy", "n", "po", "pd"])
    R += ["", "## ④ 寄らずS高（+14%以上で高値引けした日の翌日）", "", "| 期間 | 回数 | 引け→翌朝の寄り | プラスの割合 | 翌日の寄り→引け | プラスの割合 | 過去の平均がプラスの銘柄−マイナスの銘柄（夜間） | 同（日中） |", "|---|---|---|---|---|---|---|---|"]
    for nm, a, b in A1P:
        q = E[(E.yr >= a) & (E.yr < b)]
        k = q[q.n >= 3]
        if len(q) < 100:
            continue
        s = [two((k[c][k[p] > 0].to_numpy(), k.mm[k[p] > 0].to_numpy()), (k[c][k[p] <= 0].to_numpy(), k.mm[k[p] <= 0].to_numpy()), None) for c, p in (("ov", "po"), ("dy", "pd"))]
        R.append(f"| {nm} | {len(q):,} | {f(RV.stat(q.ov.to_numpy(), q.mm.to_numpy()))} | {(q.ov > 0).mean() * 100:.0f}% | {f(RV.stat(q.dy.to_numpy(), q.mm.to_numpy()))} | {(q.dy > 0).mean() * 100:.0f}% | {f(s[0])} | {f(s[1])} |")
    if save:
        open(os.path.join(RV.OUT, "tover6_summary.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
