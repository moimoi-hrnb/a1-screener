"""空売り残高の「注意」（0.5%以上の報告の合計が発行済み株式数の4%以上）を入れると、成績がどう変わるか。

形・区切り・合格の条件は計算の前に固定（4%は research/jq_short_eval.md の区切りのまま。良く見える数字に動かさない）。
データ：取り込みずみの J-Quants（2016年12月〜2026年12月、上場廃止を含む）。その日の夕方までに公表された報告だけを使い、翌営業日の寄りで買う。
① A1 の買う候補（判定4の最初の日、+25%の利確・−25%の損切り・60営業日、費用0.2%）：全部／注意を外す／注意だけ。上場廃止を含む全銘柄
② サイトの「おすすめ」（デイトレ・スイング・中期・長期。スキャルピングは値幅で選ぶので向きを見ない）：今の条件／注意も外す／注意だけ。今も上場している銘柄だけ・費用なし（スイングだけ費用込み）
③ 今ある信用の「避ける」（売残1日分以上か買残5日分以上）と重なっているだけではないか：「避ける」でない銘柄の中で比べる
④ 値動きの大きさ・直近の騰落・会社の大きさ・信用の「避ける」をそろえても弱いか（同じ日の中での回帰）
⑤ 区切りを動かしたとき・年ごと
差＝同じ日の対象銘柄の平均との差（％）。t は日ごとに合計し、保有期間の重なりを Newey–West で直す。
合格（印を出してよい）：③の60営業日後で、全期間 |t|≥2.5 かつ 2018–21・2022–26 とも同じ向きで |t|≥1.5
合格（おすすめの条件に入れてよい）：②で、注意だけ − それ以外 が全期間 |t|≥2 かつ 2018–21・2022–26 とも同じ向き
出力：research/short2_eval.md・docs/data/short_verdict.json（集計した数字だけ）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_jq as Q  # noqa: E402

G, PER = Q.G, Q.PER
CUT = 4.0


def margin_ng():
    """信用の「避ける」：公表日の時点の残高（今の株数に直す）÷ 20日平均の出来高"""
    m = Q.read("/markets/margin-interest", ["PubDate", "Date", "Code", "ShrtVol", "LongVol"])
    if "PubDate" not in m:
        m["PubDate"] = m["Date"]
    ix, codes = G["ix"], {c: i for i, c in enumerate(G["codes"])}
    m = m[m["Code"].isin(codes)].copy()
    a, p = ix.searchsorted(pd.to_datetime(m["Date"])), ix.searchsorted(pd.to_datetime(m["PubDate"].fillna(m["Date"])))
    c = m["Code"].map(codes).to_numpy()
    F = G["W"]["AdjFactor"].fillna(1.0)
    adj = F.iloc[::-1].cumprod().iloc[::-1].shift(-1).fillna(1.0).to_numpy()
    ok = (a < len(ix)) & (p < len(ix))
    R = {}
    for k in ("ShrtVol", "LongVol"):
        x = np.full((len(ix), len(codes)), np.nan)
        x[p[ok], c[ok]] = pd.to_numeric(m[k], errors="coerce").to_numpy(float)[ok] / adj[a[ok], c[ok]]
        R[k] = pd.DataFrame(x).ffill(limit=15).to_numpy()
    av = G["W"]["Vo"].fillna(0).rolling(20, min_periods=15).mean().to_numpy()
    with np.errstate(all="ignore"):
        sd, bd = R["ShrtVol"] / av, R["LongVol"] / av
    print("margin 対象の割合", round(float(np.isfinite(sd[-20:]).mean()), 3), "避ける", round(float(np.nanmean(((sd >= 1) | (bd >= 5))[-20:][np.isfinite(sd[-20:])])), 3), flush=True)
    return np.isfinite(sd) & np.isfinite(bd), (sd >= 1) | (bd >= 5)


def st(q, col="ret"):
    r = q[col].dropna()
    return f"{r.mean():+.2f}%・勝{(r > 0).mean() * 100:.0f}%・真ん中{r.median():+.1f}%（{len(r):,}回）" if len(r) >= 30 else f"—（{len(r)}）"


def head(L, *c):
    L += ["| " + " | ".join(c) + " |", "|---" * len(c) + "|"]


def gap(q, y, lag, flag="w"):
    """同じ日の中での 注意 − それ以外 と t"""
    q = q[q[y].notna()]
    m = q[flag].astype(float)
    n = int(m.sum())
    if n < 30 or n > len(q) - 30:
        return None
    a, b = m - m.groupby(q["date"]).transform("mean"), q[y] - q.groupby("date")[y].transform("mean")
    s2 = (a * a).sum()
    if s2 <= 0:
        return None
    be = (a * b).sum() / s2
    e = (a * (b - be * a)).groupby(q["date"]).sum().to_numpy()
    v = (e ** 2).sum() + 2 * sum((1 - i / (lag + 1)) * (e[i:] * e[:-i]).sum() for i in range(1, lag + 1) if i < len(e))
    return be, be / (max(v, 1e-12) ** .5 / s2), n


gt = lambda z: "—" if z is None else f"{z[0]:+.2f}（t{z[1]:+.1f}・{z[2]:,}）"  # noqa: E731


def main():
    Q.panel()
    out, Q.out = Q.out, lambda f, L: None   # study1 は合図を作るためだけに使う（結果の md は書き直さない）
    Q.study1()
    Q.out = out
    T, nrep = Q.shorts()
    have, ng = margin_ng()
    ix, W = G["ix"], G["W"]
    L = ["# 空売り残高の「注意」を入れたときの成績（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), "", f"報告 {nrep:,} 件。最後の日 {ix[-1].date()}", ""]
    js = {"asof": str(ix[-1].date()), "cut": CUT, "a1": {}, "rec": {}}
    # ① A1
    S = G["S"].copy()
    S["w"], S["have"], S["ng"] = T[S["d"], S["c"]] >= CUT, have[S["d"], S["c"]], ng[S["d"], S["c"]]
    S["date"] = ix.strftime("%Y-%m").to_numpy()[S["d"]]   # ①の差は同じ月の合図どうし（1日の数が少ないため）
    L += ["## ① A1 の買う候補（1回あたり・費用を引いたあと）", ""]
    head(L, "組", *[p[0] for p in PER])
    S2 = S[S["have"] & ~S["ng"]]
    for k, n, q in (("all", "全部（今のまま）", S), ("ex", "注意を外す", S[~S["w"]]), ("w", "注意だけ", S[S["w"]]), ("s_all", "信用「避ける」を外す", S2), ("s_ex", "　さらに注意も外す", S2[~S2["w"]]), ("s_w", "　その中の注意だけ", S2[S2["w"]])):
        L.append(f"| {n} | " + " | ".join(st(q[q["y"].between(a, b)]) for _, a, b in PER) + " |")
        js["a1"][k] = [[round(float(z["ret"].mean()), 2), round(float((z["ret"] > 0).mean() * 100)), len(z)] if len(z) else None for z in (q[q["y"].between(a, b)] for _, a, b in PER)]
    for n, q in (("差：注意 − それ以外（同じ月の合図どうし）", S), ("差：信用「避ける」を外したあと", S2)):
        L.append(f"| {n} | " + " | ".join(gt(gap(q[q["y"].between(a, b)], "ret", 3)) for _, a, b in PER) + " |")
    L += ["", "25%の損切りに当たった割合・大きく負けた割合", ""]
    head(L, "組", *[p[0] for p in PER])
    for n, q in (("注意でない", S[~S["w"]]), ("注意", S[S["w"]])):
        L.append(f"| {n} | " + " | ".join(f"損切り{(z['ret'] <= -25).mean() * 100:.0f}%・−10%以下{(z['ret'] <= -10).mean() * 100:.0f}%・+20%以上{(z['ret'] >= 20).mean() * 100:.0f}%" if len(z) else "—" for z in (q[q["y"].between(a, b)] for _, a, b in PER)) + " |")
    js["stop"] = {k: [round(float((q[q["y"].between(a, b)]["ret"] <= -25).mean() * 100)) for _, a, b in PER] for k, q in (("w", S[S["w"]]), ("ex", S[~S["w"]]))}
    # ③④⑤ 全銘柄（5営業日おき）
    dd, cc = np.where(G["el"].to_numpy())
    k = (dd % 5 == 0) & (dd >= 260)
    z = Q.ev(dd[k], cc[k])
    z["s"], z["have"], z["ng"] = T[z["d"], z["c"]], have[z["d"], z["c"]], ng[z["d"], z["c"]]
    z["date"], z["w"] = z["d"], z["s"] >= CUT
    L += ["", "## ③ 信用の「避ける」と重なっているだけではないか（全銘柄）", "", f"注意のうち、信用が「避ける」でもある割合 {(z[z['w'] & z['have']]['ng']).mean() * 100:.0f}%（注意でない銘柄では {(z[~z['w'] & z['have']]['ng']).mean() * 100:.0f}%）", ""]
    a, b = z[z["have"] & ~z["ng"]], z[z["have"] & z["ng"]]
    rows = [("注意（全部）", z[z["w"]]), ("「避ける」でない × 注意", a[a["w"]]), ("「避ける」でない × 注意でない", a[~a["w"]]), ("「避ける」 × 注意", b[b["w"]]), ("「避ける」 × 注意でない", b[~b["w"]])]
    Q.table(L, "平均との差", rows)
    ok = bool(Q.ok(a[a["w"]], 60) and a[a["w"]]["x60"].mean() < 0)
    js["pass"] = ok
    v = a[a["w"]]
    js["u60"] = [[round(float(q["x60"].mean()), 1), round(float((q["f60"].dropna() > 0).mean() * 100))] for q in (v[v["y"].between(p, r)] for _, p, r in PER)]
    v = z[z["w"]]
    js["all60"] = [round(float(v[v["y"].between(p, r)]["x60"].mean()), 1) for _, p, r in PER]
    L += [f"印を出してよいか：{'**合格**' if ok else '不合格'}", "", "## ④ 似た銘柄にそろえたとき（同じ日の中での回帰の係数、％）", ""]
    C = W["C"].ffill()
    Hh, Ll = W["H"], W["L"]
    X = {"値幅": ((Hh / Ll - 1).rolling(20, min_periods=15).mean() * 100).to_numpy(), "20日騰落": (C / C.shift(20) - 1).to_numpy(), "120日騰落": (C / C.shift(120) - 1).to_numpy(), "大きさ": np.log(G["mc"]).to_numpy(), "売買代金": np.log(W["Va"].rolling(20, min_periods=15).mean()).to_numpy()}
    for n, x in X.items():
        z[n] = x[z["d"], z["c"]]
        r = z.groupby("d")[n].rank(pct=True)
        z[n] = r - r.groupby(z["d"]).transform("mean")
    h = z[z["have"]].dropna(subset=list(X)).copy()
    h["w1"], h["n1"] = h["w"].astype(float), h["ng"].astype(float)
    head(L, "期間", *[p[0] for p in PER])
    for hz in (20, 60):
        for n, xs in (("そろえない", ["w1"]), ("値幅・騰落・大きさ・売買代金・「避ける」をそろえる", ["w1", "n1", *X])):
            r = []
            for _, p, e in PER:
                q = h[h["y"].between(p, e) & h[f"x{hz}"].notna()]
                M = q[xs].sub(q.groupby("d")[xs].transform("mean")).to_numpy(float)
                y = (q[f"x{hz}"] - q.groupby("d")[f"x{hz}"].transform("mean")).to_numpy(float)
                iv = np.linalg.pinv(M.T @ M)
                be = iv @ M.T @ y
                u = pd.DataFrame(M * (y - M @ be)[:, None]).groupby(q["d"].to_numpy()).sum()
                U = u.to_numpy()
                lag = hz // 5
                Z = U.T @ U + sum((1 - i / (lag + 1)) * (U[i:].T @ U[:-i] + U[:-i].T @ U[i:]) for i in range(1, lag + 1))
                r.append(f"{be[0]:+.2f}（t{be[0] / (iv @ Z @ iv)[0, 0] ** .5:+.1f}）")
            L.append(f"| {hz}営業日後・{n} | " + " | ".join(r) + " |")
    L += ["", "## ⑤ 区切りを動かしたとき（「避ける」でない銘柄、60営業日後の差）", ""]
    head(L, "合計", *[p[0] for p in PER], "合格")
    for c in (1, 2, 3, 4, 5, 6, 8):
        q = a[a["s"] >= c]
        L.append(f"| {c}%以上 | " + " | ".join(Q.cell(q[q["y"].between(p, r)], 60) for _, p, r in PER) + f" | {Q.ok(q, 60)} |")
    L += ["", "年ごと（注意の全銘柄、60営業日後の差・％）", ""]
    ys = sorted(z["y"].unique())
    head(L, "", *[str(y) for y in ys])
    L.append("| 注意の全銘柄 | " + " | ".join(f"{z[z['w'] & (z['y'] == y)]['x60'].mean():+.1f}" for y in ys) + " |")
    L.append("| 注意 ×「避ける」でない | " + " | ".join(f"{a[a['w'] & (a['y'] == y)]['x60'].mean():+.1f}" for y in ys) + " |")
    L.append("| A1 の候補：注意（1回あたり） | " + " | ".join(f"{q['ret'].mean():+.1f}（{len(q)}）" if len(q) else "—" for q in (S[S["w"] & (S["y"] == y)] for y in ys)) + " |")
    L.append("| A1 の候補：注意でない（1回あたり） | " + " | ".join(f"{S[~S['w'] & (S['y'] == y)]['ret'].mean():+.1f}" for y in ys) + " |")
    now = (T[-1] >= CUT) & G["li"].iloc[-1].to_numpy()
    L += ["", f"いま注意に当てはまる銘柄：{int(now.sum())}（うち売買代金1億円以上 {int((now & (W['Va'].fillna(0).rolling(20).mean().iloc[-1] >= 1e8).to_numpy()).sum())}）", ""]
    # ② おすすめ
    try:
        presets(L, js, T)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        L += ["## ② 計算できなかった", "", type(e).__name__]
    Q.out("short2_eval.md", L)
    json.dump(js, open(os.path.join(Q.ROOT, "docs", "data", "short_verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))


def presets(L, js, T):
    import research_combo as C1
    import research_presets2 as R2
    import research_purpose as P
    import research_purpose2 as P2
    import research_splitcheck as SC
    from research_margin3 import load
    ix, ci = G["ix"], {c[:4]: i for i, c in enumerate(G["codes"]) if c[4:] in ("0", "")}

    def tag(q, tic):
        d = ix.searchsorted(pd.to_datetime(q["date"]), side="right") - 1
        c = pd.Series(tic, index=q.index).str[:-2].map(ci)
        q = q[c.notna().to_numpy()].copy()
        k = c.notna().to_numpy()
        q["w"] = T[d[k], c[c.notna()].astype(int).to_numpy()] >= CUT
        return q
    L += ["## ② サイトの「おすすめ」に注意を足したら", ""]
    r = P.build("jp")
    D, M, tics = r["D"], r["M"], np.array(r["tics"])
    mc = P2.enrich(D, "jp", list(tics))
    last = pd.concat([D[["tic", "date", "close"]], M[["tic", "date", "close"]]]).sort_values("date").groupby("tic")["close"].last().reindex(range(len(tics))).to_numpy()
    M["mc"] = mc[M["tic"].to_numpy().astype(int)] * M["close"].to_numpy() / last[M["tic"].to_numpy().astype(int)]
    B = load()
    SP, _ = SC.splits(list(tics))
    D = D[(D["oc"].abs() < 50) & (D["ngap"].abs() < 50) & (D["date"] >= "2018-01-01")]
    M = M[(M["mc"] >= 300) & (M["date"] >= "2018-01-01")]
    D, M = (R2.prep(q, list(tics), *B, SP) for q in (D, M))
    D, M = (tag(q, tics[q["tic"].to_numpy().astype(int)]) for q in (D, M))
    d = pd.read_pickle(C1.PKL) if os.path.exists(C1.PKL) else C1.feats()
    d["star"] = d["star"].fillna(False).astype(bool)
    d = d[~((d["mcap"] < 1000) & ~d["star"]) & (d["date"] >= "2018-01-01")].reset_index(drop=True)
    sd, bd = d["sdy"], d["bdy"]
    p = d["star"].astype(int) + (d["sec3"] >= .6) + ((sd >= .1) & (sd < .2) & (bd >= .5)) - ((sd >= .3) | (sd == 0)).astype(int) - (d["sec3"] < .4).astype(int) - (d["d25"] >= .15).astype(int) - ((d["mpA"] == 0) & (d["mpB"] <= 0)).astype(int)
    k = ((d["mpA"].fillna(0) > 0) | (d["mpB"].fillna(0) > 0)) & (d["adr"] < 8) & ~(d["atrx"] >= 10) & (d["up"] < 10) & ~(d["vol"] >= 5) & sd.notna() & ~((sd >= 1) | (bd >= 5)) & (p >= 0)
    d["ret"], d["y"] = d["ret"] * 100, d["date"].str[:4].astype(int)
    sw = tag(d[k], d.loc[k, "tic"])
    sw["date"] = sw["date"].str[:7]
    for key, n, q, y, lag in (("sw", "スイング（決済まで）", sw, "ret", 3), ("dy", "デイトレ（1日）", D.query(R2.DAY), "bo", 0), ("md", "中期（約6か月）", M.query(R2.MID + " and adr >= .6 and not ng"), "f120", 6), ("lg", "長期（約1年）", M.query(R2.LONG + " and adr >= .6 and not ng"), "f250", 12)):
        L += [f"**{n}**", ""]
        head(L, "組", *[x[0] for x in PER])
        q = q[q[y].notna()].copy()
        if key != "sw":
            a, b = np.nanpercentile(q[y], [.1, 99.7])
            q[y] = q[y].clip(a, b)
        for m, w in (("今の条件", q), ("注意も外す", q[~q["w"]]), ("外れる銘柄（注意だけ）", q[q["w"]])):
            L.append(f"| {m} | " + " | ".join(st(w[w["y"].between(a, b)], y) for _, a, b in PER) + " |")
        g = [gap(q[q["y"].between(a, b)], y, lag) for _, a, b in PER]
        ok = bool(all(g[:3]) and abs(g[0][1]) >= 2 and len({np.sign(v[0]) for v in g[:3]}) == 1 and g[0][0] < 0)
        L += [f"| 差：注意 − それ以外 | " + " | ".join(gt(v) for v in g) + " |", "", f"条件に入れてよいか：{'**合格**' if ok else '不合格'}", ""]
        js["rec"][key] = {"pass": bool(ok), "base": round(float(q[y].mean()), 2), "ex": round(float(q[~q["w"]][y].mean()), 2), "w": round(float(q[q["w"]][y].mean()), 2) if q["w"].any() else None, "n": len(q), "nw": int(q["w"].sum())}


if __name__ == "__main__":
    main()
