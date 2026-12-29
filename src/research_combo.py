"""A1 の買いシグナル × 信用（追い風・色なし・避ける）で、ほかのどの要素が成績を分けるか。

使う合図：research/rank_trades.json の日本株、2017-01-20〜。サイトと同じく時価総額1000億円未満で★なしは先に除く。決済まで、費用込み。
値：同じ月の合図の平均との差（％、−50〜+100％で頭打ち）の、要素あり − なし。誤差は同じ月をひとかたまり
要素は検証の前に決めた。相場全体・業種・株価の形・過熱・大きさ・信用の中身
手順（試す数が多いので、たまたまを拾わないようにする）
① 信用の色ごとに、要素を1つずつ。前半（2017–21）で |t|≥2、後半（2022–26）で同じ向き・|t|≥2、3期間（17–19／20–22／23–26）ではっきり逆が無いものを合格
② 「たまたま」の物差し：損益を同じ月の中ででたらめに入れ替えて300回。全期間の |t| の最大がどこまで出るか（95%点）。それを超えたものは特に確か
③ 信用と関係ない要素は、2008–16年（信用の色が分からない時代）でも同じ向きかを見る
④ 2つの組み合わせを、前半だけで選び、後半で答え合わせ。選んだ全部の後半の成績も出す（当たりだけを見せない）
出力：research/combo_eval.md（集計した数字だけ）。合図ごとの表は build/jq/combo.pkl（公開しない）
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

M5, ROOT = K.M5, K.ROOT
PKL = os.path.join(ROOT, "build", "jq", "combo.pkl")
H1, H2, ALL = (2017, 2022), (2022, 2027), (2017, 2027)
P3 = [("2017–19", 2017, 2020), ("2020–22", 2020, 2023), ("2023–26", 2023, 2027)]


def feats():
    import research_cost3 as K3
    import research_strength2 as S2
    S, B, X = K.load_px("2006-06-01")
    O, H, L, C, V = (X[k] for k in ("open", "high", "low", "close", "volume"))
    sg = M5.R2.RK.prep(json.load(open(os.path.join(M5.OUT, "rank_trades.json")))["jp"])
    sg = sg[(sg["date"] >= "2008-01-01") & sg["tic"].str[:-2].isin(C.columns)].drop_duplicates(["tic", "date"]).reset_index(drop=True)
    av = pd.DataFrame(json.load(open(os.path.join(M5.OUT, "avwap_trades.json")))["jp"]).drop_duplicates(["tic", "date"])[["tic", "date", "hp", "lp", "ext"]]
    sg = sg.merge(av, on=["tic", "date"], how="left")
    codes = sg["tic"].str[:-2]
    j = C.columns.get_indexer(codes)
    p = C.index.searchsorted(pd.to_datetime(sg["date"]), side="right") - 1
    at = lambda D, k=0: np.where(p - k >= 0, D.to_numpy()[np.maximum(p - k, 0), j], np.nan)  # noqa: E731
    ma = lambda n: C.rolling(n, min_periods=int(n * .8)).mean()  # noqa: E731
    m21, m50, m200, sd21 = C.ewm(span=21, min_periods=15).mean(), ma(50), ma(200), None
    dev = C / m21 - 1
    dm, ds = dev.rolling(120, min_periods=60).mean(), dev.rolling(120, min_periods=60).std()
    TV = C * V
    tv20 = TV.rolling(20, min_periods=15).mean()
    c = at(C)
    d = sg.assign(d25=c / at(ma(25)) - 1, r5=c / at(C, 5) - 1, r20=c / at(C, 20) - 1, r60=c / at(C, 60) - 1, r120=c / at(C, 120) - 1, h52=c / at(C.rolling(252, min_periods=120).max()), u50=c > at(m50), u200=c > at(m200), tmpl=(c > at(m50)) & (at(m50) > at(m200)),
                  z21=(at(dev) - at(dm)) / at(ds), clv=(c - at(L)) / (at(H) - at(L)), gap=at(O) / at(C, 1) - 1, body=c > at(O), wick=(at(H) - np.maximum(c, at(O))) / (at(H) - at(L)), tv=at(tv20) / 1e8, tvr=at(TV) / at(tv20, 1), sd=at(C.pct_change(fill_method=None).rolling(20, min_periods=15).std()) * 100,
                  dry=at(V.rolling(5).mean()) / at(V.rolling(50, min_periods=40).mean()), base=at(H.rolling(40).max(), 1) / at(L.rolling(40).min(), 1) - 1)
    mt = TV.sum(axis=1)
    att = (tv20 / TV.rolling(120, min_periods=84).mean()).div(mt.rolling(20).mean() / mt.rolling(120).mean(), axis=0) - 1
    d["att"] = at(att)
    br = ((C > m200).sum(axis=1) / m200.notna().sum(axis=1)).to_numpy()
    br50 = ((C > m50).sum(axis=1) / m50.notna().sum(axis=1)).to_numpy()
    d["br"], d["br50"] = br[p], br50[p]
    d["same"] = d.groupby("date")["tic"].transform("size")
    # 業種・テーマの強さ（3か月）
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    CT = C.rename(columns=lambda x: x + ".T")
    sec = {f"{a}.T": [s] for a, s in zip(uni["code"], uni["sector"].fillna("")) if s}
    thm: dict = {}
    for th in json.load(open(os.path.join(ROOT, "data", "themes_jp.json"), encoding="utf-8"))["themes"]:
        for m in th.get("members", []):
            thm.setdefault(f"{m['code']}.T", []).append(th["name"])
    d["sec3"] = S2.S1.at_signal(S2.ranks3(CT, sec), d, p, sec)
    d["th3"] = S2.ranks3(CT, thm, loo_df=d, pos=p)
    d["inth"] = d["tic"].isin(thm)
    d["seg"] = codes.map(dict(zip(uni["code"], uni["seg"]))).to_numpy()
    d["sector"] = codes.map(dict(zip(uni["code"], uni["sector"]))).to_numpy()
    # 信用
    vol, pw, _ = K.weekly(S, C, H, L, V)
    Eb, Es = K3.estimate(S.index, list(C.columns), vol, pw)
    AV = V.rolling(20, min_periods=15).mean()
    Y = M5.state_at(S, B, AV, C.rolling(50, min_periods=40).mean(), C, d["date"], list(codes))
    kk = S.index.searchsorted(pd.to_datetime(d["date"]) - pd.Timedelta(days=5), side="right") - 1
    g = lambda a: np.where(kk >= 0, a[np.maximum(kk, 0), j], np.nan)  # noqa: E731
    for k in ("s", "b", "s4", "b4"):
        d["m_" + k] = Y[k].to_numpy()
    d["sdy"], d["bdy"], d["pl"], d["ps"] = Y["sd"].to_numpy(), Y["bd"].to_numpy(), c / g(Eb) - 1, 1 - c / g(Es)
    os.makedirs(os.path.dirname(PKL), exist_ok=True)
    d.to_pickle(PKL)
    print("feats", len(d), d["sdy"].notna().sum(), flush=True)
    return d


def factors(d):
    """要素 {名前: (条件, 信用の要素か)}。値が無い合図は「なし」に入れず除く"""
    F = {}

    def a(n, col, cond, cr=False):
        v = d[col] if isinstance(col, str) else col
        F[n] = (cond.where(v.notna()).astype(float), cr)
    for n, col, lo, hi in [("上げ 2%未満", "up", None, 2), ("上げ 5%以上", "up", 5, None), ("上げ 8%以上", "up", 8, None), ("出来高 1.5倍未満", "vol", None, 1.5), ("出来高 2倍以上", "vol", 2, None), ("出来高 3倍以上", "vol", 3, None), ("出来高 5倍以上", "vol", 5, None),
                           ("RS 80未満", "rs", None, 80), ("RS 95以上", "rs", 95, None), ("ADR 2%未満", "adr", None, 2), ("ADR 2〜3.5%", "adr", 2, 3.5), ("ADR 5%以上", "adr", 5, None), ("ATR倍 4未満", "atrx", None, 4), ("ATR倍 6以上", "atrx", 6, None), ("ATR倍 8以上", "atrx", 8, None),
                           ("25日線から+8%以内", "d25", None, .08), ("25日線から+15%以上", "d25", .15, None), ("25日線から+20%以上", "d25", .2, None), ("5日で+10%以上", "r5", .1, None), ("20日で+5%以下", "r20", None, .05), ("20日で+20%以上", "r20", .2, None), ("20日で+30%以上", "r20", .3, None),
                           ("60日で+30%以上", "r60", .3, None), ("60日で+10%以下", "r60", None, .1), ("120日で+50%以上", "r120", .5, None), ("52週高値の5%以内", "h52", .95, None), ("52週高値から15%以上下", "h52", None, .85), ("乖離率 +2σ以上", "z21", 2, None),
                           ("引けが値幅の下半分", "clv", None, .5), ("引けが値幅の上10%", "clv", .9, None), ("上ヒゲが値幅の3割以上", "wick", .3, None), ("寄りの窓 +2%以上", "gap", .02, None), ("売買代金 100億円以上", "tv", 100, None), ("売買代金 20億円未満", "tv", None, 20),
                           ("売買代金が普段の3倍以上", "tvr", 3, None), ("直前の40日の値幅 15%以内", "base", None, .15), ("直前の40日の値幅 40%以上", "base", .4, None), ("時価総額 1兆円以上", "mcap", 10000, None), ("時価総額 2000億円未満", "mcap", None, 2000),
                           ("強い業種（3か月の上位40%）", "sec3", .6, None), ("弱い業種（下位40%）", "sec3", None, .4), ("強いテーマ（自分を除き上位40%）", "th3", .6, None), ("同じ日の合図 10以上", "same", 10, None), ("同じ日の合図 3以下", "same", None, 3.5),
                           ("相場：200日線の上の銘柄 60%以上", "br", .6, None), ("相場：200日線の上の銘柄 40%未満", "br", None, .4), ("相場：50日線の上の銘柄 70%以上", "br50", .7, None)]:
        c = pd.Series(True, index=d.index)
        if lo is not None:
            c &= d[col] >= lo
        if hi is not None:
            c &= d[col] < hi
        a(n, col, c)
    a("陰線", "clv", ~d["body"].astype(bool))
    a("週足 Stage2 でない", "wst", d["wst"] != 2)
    a("月足パラボリック 下向き", "mpA", d["mpA"] == 0)
    a("月足パラボリック 13か月以上", "mpA", d["mpA"] >= 13)
    a("月足の雲 下向き", "mpB", d["mpB"] == 0)
    a("月足が上向きでない（両方下）", "mpA", (d["mpA"] == 0) & (d["mpB"] <= 0))
    a("★", "mpA", d["star"].fillna(False).astype(bool))
    a("50日線＞200日線の上でない", "h52", ~d["tmpl"].astype(bool))
    a("200日線の下", "h52", ~d["u200"].astype(bool))
    a("注目が先（売買代金は増・株価はまだ）", "att", (d["att"] > 0) & (d["r20"] < .1))
    a("AVWAP 高値起点の上でない", "hp", d["hp"] != "上")
    a("AVWAP 安値起点の上でない", "lp", d["lp"] != "上")
    a("テーマに入っている", "tic", d["inth"])
    a("プライム以外", "seg", d["seg"] != "プライム")
    R = d["m_b"] / d["m_s"].where(d["m_s"] > 0)
    for n, v, c in [("売残 0", d["sdy"], d["sdy"] == 0), ("売残 0.3〜1日分", d["sdy"], d["sdy"].between(.3, 1, inclusive="left")), ("売残 1日分以上", d["sdy"], d["sdy"] >= 1), ("売残 2日分以上", d["sdy"], d["sdy"] >= 2), ("売残 3日分以上", d["sdy"], d["sdy"] >= 3),
                    ("買残 0.5日分未満", d["bdy"], d["bdy"] < .5), ("買残 1〜5日分", d["bdy"], d["bdy"].between(1, 5, inclusive="left")), ("買残 2日分以上", d["bdy"], d["bdy"] >= 2), ("買残 5日分以上", d["bdy"], d["bdy"] >= 5), ("倍率 1倍未満", R, R < 1), ("倍率 0.5倍未満", R, R < .5), ("倍率 5倍以上", R, R >= 5),
                    ("売残が4週で1.5倍以上", d["m_s4"], d["m_s"] >= 1.5 * d["m_s4"]), ("売残が4週で3割以上減", d["m_s4"], d["m_s"] <= .7 * d["m_s4"]), ("買残が4週で1.5倍以上", d["m_b4"], d["m_b"] >= 1.5 * d["m_b4"]), ("買残が4週で3割以上減", d["m_b4"], d["m_b"] <= .7 * d["m_b4"]),
                    ("買い方の含み損 5%以上", d["pl"], d["pl"] <= -.05), ("買い方の含み益 10%以上", d["pl"], d["pl"] >= .1), ("買い方の含み益 20%以上", d["pl"], d["pl"] >= .2), ("売り方の含み損 10%以上", d["ps"], d["ps"] <= -.1), ("売り方の含み損 20%以上", d["ps"], d["ps"] <= -.2), ("売り方が含み益", d["ps"], d["ps"] > 0)]:
        a(n, v, c, True)
    return F


def tstat(M, y, mon):
    """列ごとに y を 0/1 の列へ回帰した差と、月ごとのかたまりの t。M：n×k（NaN は除く）"""
    if len(y) == 0:
        z = np.full(M.shape[1], np.nan)
        return z, z, np.zeros(M.shape[1])
    ok = np.isfinite(M)
    m = np.where(ok, M, 0)
    n, n1 = ok.sum(0), m.sum(0)
    with np.errstate(all="ignore"):
        s1, s = (m * y[:, None]).sum(0), (ok * y[:, None]).sum(0)
        b1, b0 = s1 / n1, (s - s1) / (n - n1)
        e = np.where(ok, y[:, None] - np.where(m > 0, b1, b0), 0)
        w = m / n1 - (ok - m) / (n - n1)
        u = np.zeros((mon.max() + 1, M.shape[1]))
        np.add.at(u, mon, e * w)
        se = np.sqrt((u ** 2).sum(0))
        d = b1 - b0
        bad = (n1 < 25) | (n - n1 < 25)
    return np.where(bad, np.nan, d), np.where(bad, np.nan, d / se), n1


def main():
    d = pd.read_pickle(PKL) if os.path.exists(PKL) and "--rebuild" not in sys.argv else feats()
    d = d[~((d["mcap"] < 1000) & ~d["star"].fillna(False).astype(bool))].reset_index(drop=True)
    d["yr"], d["r"] = d["date"].str[:4].astype(int), d["ret"] * 100
    rw = d["r"].clip(-50, 100)
    d["y"] = rw - rw.groupby(d["mon"]).transform("mean")
    sd, bd = d["sdy"], d["bdy"]
    have = sd.notna() & (d["m_s"] + d["m_b"] > 0) & (d["date"] >= "2017-01-20")
    d["cr"] = np.where(~have, "", np.where((sd >= 1) | (bd >= 5), "ng", np.where((sd >= .1) & (sd < .2) & (bd >= .5), "ok", np.where((sd >= .3) | (sd == 0), "wk", "nm"))))
    F = factors(d)
    names = list(F)
    M = np.column_stack([F[n][0].to_numpy() for n in names])
    y, mon = d["y"].to_numpy(), pd.factorize(d["mon"])[0]
    span = lambda a, b: ((d["yr"] >= a) & (d["yr"] < b)).to_numpy()  # noqa: E731
    G = {"すべて（信用の色を問わない）": d["cr"] != "", "赤（避ける）": d["cr"] == "ng", "緑（追い風）": d["cr"] == "ok", "色なし": d["cr"].isin(["nm", "wk"])}
    G = {k: v.to_numpy() for k, v in G.items()}
    R = ["# A1 の買いシグナル × 信用 × ほかの要素（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    desc = lambda m: f"{m.sum():,}回・平均{d['r'][m].mean():+.1f}%・真ん中{d['r'][m].median():+.1f}%・勝{(d['r'][m] > 0).mean() * 100:.0f}%・−8%以下{(d['r'][m] <= -8).mean() * 100:.0f}%" if m.sum() >= 20 else f"{m.sum()}回"  # noqa: E731
    R += ["## 信用の色ごとの成績", "", "| 色 | 全期間 | " + " | ".join(p[0] for p in P3) + " |", "|---|---|---|---|---|"]
    for k, g in list(G.items()) + [("├ 色なし・売残0.3日分未満", (d["cr"] == "nm").to_numpy()), ("└ 色なし・売残0.3〜1日分か0", (d["cr"] == "wk").to_numpy())]:
        R.append(f"| {k} | {desc(g)} | " + " | ".join(desc(g & span(a, b)) for _, a, b in P3) + " |")
    old = (d["yr"] < 2017).to_numpy()
    ob, ot, on = tstat(M[old], y[old], mon[old])
    rng = np.random.default_rng(7)
    f1 = lambda b, t: "—" if not np.isfinite(t) else f"{b:+.1f}（t{t:+.1f}）"  # noqa: E731
    PASS = {}
    for gn, g in G.items():
        b, t, n1 = tstat(M[g], y[g], mon[g])
        h = [tstat(M[g & span(*s)], y[g & span(*s)], mon[g & span(*s)]) for s in (H1, H2)]
        q = [tstat(M[g & span(a, z)], y[g & span(a, z)], mon[g & span(a, z)]) for _, a, z in P3]
        # でたらめ：同じ月・同じ色の中で損益を入れ替える
        yg, mg, Mg, mx = y[g], mon[g], M[g], []
        od = np.argsort(mg, kind="stable")
        for _ in range(int(os.environ.get("NPERM", "300"))):
            rd = np.lexsort((rng.random(len(yg)), mg))
            yp = np.empty_like(yg)
            yp[od] = yg[rd]
            mx.append(np.nanmax(np.abs(tstat(Mg, yp, mg)[1])))
        th = np.quantile(mx, .95)
        R += ["", f"## {gn}：要素を1つずつ（{g.sum():,}回、{np.isfinite(t).sum()}要素。でたらめでも出る |t| の最大の95%点＝{th:.1f}）", "", "| 要素 | あり の成績 | なし の成績 | 差 全期間 | 前半17–21 | 後半22–26 | " + "／".join(p[0] for p in P3) + " | 参考 2008–16（色を問わない） | 判定 |", "|---|---|---|---|---|---|---|---|---|"]
        rows = []
        for i, n in enumerate(names):
            if not np.isfinite(t[i]):
                continue
            t1, t2, sg = h[0][1][i], h[1][1][i], np.sign(b[i])
            three = [(q[k][0][i], q[k][1][i]) for k in range(3)]
            clear = all(not np.isfinite(x[1]) or not (np.sign(x[0]) == -sg and abs(x[1]) > 1) for x in three)
            ps = bool(np.isfinite(t1) and np.isfinite(t2) and np.sign(t1) == np.sign(t2) == sg and min(abs(t1), abs(t2)) >= 2 and clear)
            sm = bool(np.isfinite(t1) and np.isfinite(t2) and np.sign(t1) == np.sign(t2) == sg and min(abs(t1), abs(t2)) >= 1 and abs(t[i]) >= 2 and clear)
            v = ("**合格**" if ps else "惜しい" if sm else "—") + ("・特に確か" if abs(t[i]) >= th else "")
            m = np.nan_to_num(M[:, i]) > 0
            z = np.isfinite(M[:, i]) & ~m
            if ps:
                PASS.setdefault(gn, []).append(n)
            rows.append((-abs(t[i]) - (100 if ps else 50 if sm else 0), f"| {n} | {desc(g & m)} | {desc(g & z)} | {f1(b[i], t[i])} | {f1(h[0][0][i], t1)} | {f1(h[1][0][i], t2)} | " + "／".join(f1(*x) for x in three) + f" | {f1(ob[i], ot[i]) if not F[n][1] else '（信用）'} | {v} |"))
        rows.sort(key=lambda x: x[0])
        R += [r for _, r in rows[:32]]
    # ④ 組み合わせ
    for gn, g in G.items():
        mn = 40 if g.sum() < 1000 else 80 if g.sum() < 3000 else 200
        g1, g2 = g & span(*H1), g & span(*H2)
        MB = np.nan_to_num(M) > 0
        # 「あり」と「なし」の両方を使う
        cols = [(n, MB[:, i]) for i, n in enumerate(names)] + [("×" + n, np.isfinite(M[:, i]) & ~MB[:, i]) for i, n in enumerate(names)]
        prs = [(a, b) for a, b in itertools.combinations(range(len(cols)), 2) if a % len(names) != b % len(names)]
        res = []
        for s in range(0, len(prs), 600):
            q = prs[s:s + 600]
            Z = np.column_stack([cols[a][1] & cols[b][1] for a, b in q]).astype(float)
            b1, t1, n1 = tstat(Z[g1], y[g1], mon[g1])
            b2, t2, n2 = tstat(Z[g2], y[g2], mon[g2])
            for k, (a, b) in enumerate(q):
                if n1[k] >= mn and n2[k] >= mn and np.isfinite(t1[k]) and np.isfinite(t2[k]):
                    res.append((t1[k], b1[k], t2[k], b2[k], int(n1[k]), int(n2[k]), a, b))
        res = pd.DataFrame(res, columns=["t1", "b1", "t2", "b2", "n1", "n2", "a", "b"])
        R += ["", f"## {gn}：2つの組み合わせ（{len(res):,}通り、前半・後半とも{mn}回以上。「×」＝その要素に当てはまらない）", ""]
        if len(res) < 50:
            R.append("回数が足りず、調べられない")
            continue
        for lab, sgn in (("良い", 1), ("悪い", -1)):
            s = res[res["t1"] * sgn >= 2.5]
            R += [f"### {lab}組み合わせ：前半で t≥2.5 は {len(s)}通り。うち後半も同じ向き {(s['t2'] * sgn > 0).mean() * 100 if len(s) else 0:.0f}%（でたらめなら約50%）、後半の差の平均 {s['b2'].mean() if len(s) else 0:+.1f}%（前半 {s['b1'].mean() if len(s) else 0:+.1f}%）", "",
                  "| 組み合わせ（前半で選んだ上位12） | 前半 | 後半（答え合わせ） | 全期間の成績 |", "|---|---|---|---|"]
            for r in s.reindex((s["t1"] * sgn).sort_values(ascending=False).index).head(12).itertuples():
                R.append(f"| {cols[r.a][0]} ＋ {cols[r.b][0]} | {f1(r.b1, r.t1)} {r.n1}回 | {f1(r.b2, r.t2)} {r.n2}回 | {desc(g & cols[r.a][1] & cols[r.b][1])} |")
            R.append("")
            both = s[s["t2"] * sgn >= 2]
            R += [f"後半も t≥2：{len(both)}通り。前半と後半の弱いほうが大きい順", "", "| 組み合わせ | 前半 | 後半 | 全期間の成績 |", "|---|---|---|---|"]
            k = (np.minimum(both["t1"] * sgn, both["t2"] * sgn)).sort_values(ascending=False).index if len(both) else []
            for r in both.reindex(k).head(12).itertuples():
                R.append(f"| {cols[r.a][0]} ＋ {cols[r.b][0]} | {f1(r.b1, r.t1)} {r.n1}回 | {f1(r.b2, r.t2)} {r.n2}回 | {desc(g & cols[r.a][1] & cols[r.b][1])} |")
            R.append("")
    R += ["## 合格した要素", ""] + [f"- {k}：{'、'.join(v)}" for k, v in PASS.items()]
    open(os.path.join(M5.OUT, "combo_eval.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
