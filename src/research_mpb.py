"""Momentum Pullback（強く上げた銘柄の押し目。src/mompb.py）の検証。形と区切りは計算の前に固定。

- 元：oratnek さんの公開の条件（2026-12-15）。時価総額10億ドル以上、出来高の50日平均100万株以上、ADR 4〜15%、不動産を除く、RS（1週・1か月・3か月・6か月）97以上、
  52週高値から25%以内、21日の指数平均から1 ADR 以内（下も含む）
- RS の4つの組み合わせ方は画像から決められないので、「すべて」「どれか1つ」「6か月だけ」「3か月と6か月」を並べる。投稿の日（12/15）の銘柄と突き合わせて選ぶ（成績では選ばない）
- 米国株：Yahoo（今も上場している時価総額10億ドル以上の銘柄だけ。時価総額は今の値なので、成績は良く見えやすい）。日本株：取り込みずみの J-Quants（上場廃止を含む。時価総額はその日の値で300億円以上、売買代金の50日平均5億円以上）
- 翌日の寄りで買い、5・20・60営業日後の引けまで。差＝同じ日の「時価総額・出来高の条件を満たす全銘柄」の平均との差（％）。t は日ごとの合計で、保有期間の重なりを Newey–West で直す
合格：全期間 |t|≥2.5 かつ 前半・後半とも同じ向きで |t|≥1.5
出力：research/mpb_eval.md
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mompb as M  # noqa: E402
import research_jq as J  # noqa: E402

ROOT = J.ROOT
HZ = (5, 20, 60)


def us_panel():
    import run as RUN
    body = {"columns": ["name", "sector", "industry", "market_cap_basic"], "filter": [{"left": "exchange", "operation": "in_range", "right": ["NYSE", "NASDAQ", "AMEX"]},
            {"left": "type", "operation": "in_range", "right": ["stock", "dr"]}, {"left": "market_cap_basic", "operation": "egreater", "right": 1e9}, {"left": "is_primary", "operation": "equal", "right": True}], "range": [0, 6000]}
    r = requests.post("https://scanner.tradingview.com/america/scan", json=body, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    u = {str(x["d"][0]).replace(".", "-"): (x["d"][1], x["d"][2] or "") for x in r.json()["data"]}
    u = {k: v for k, v in u.items() if "Real Estate" not in v[1]}
    px = RUN.download(list(u) + ["SPY"], period="max")
    px = {k: d[~d.index.duplicated()] for k, d in px.items() if d is not None and len(d) > 150}
    W = {n: pd.DataFrame({k: d[n] for k, d in px.items()}).sort_index().loc["2004-01-01":].astype("float64") for n in ("open", "high", "low", "close", "volume")}
    spy = W["close"].pop("SPY")
    for n in ("open", "high", "low", "volume"):
        W[n].pop("SPY")
    ix = spy.dropna().index
    W = {n: w.reindex(ix) for n, w in W.items()}
    ok = W["volume"].rolling(50, min_periods=40).mean() >= 1e6
    return W, ok, spy.reindex(ix)


def jp_panel():
    J.panel()
    G = J.G
    W = {n: G["W"][k] for n, k in (("open", "O"), ("high", "H"), ("low", "L"), ("close", "C"), ("volume", "Vo"))}
    m = J.read("/equities/master", ["Date", "Code", "S33"])
    re_ = set(m[m["S33"] == "8050"]["Code"])
    ok = (G["W"]["Va"].fillna(0).rolling(50).mean() >= 5e8) & (G["mc"] >= 3e10) & G["li"]
    for c in ok.columns:
        if c in re_:
            ok[c] = False
    return W, ok, None


def study(m, W, ok, spy, PER, L):
    C, H, Lo = W["close"], W["high"], W["low"]
    ret, adr, hi, ed = M.feats(C.ffill(limit=5), H, Lo)
    R = {k: M.rank(x, ok) for k, x in ret.items()}
    B = M.base(adr, hi, ed) & ok
    A97 = {k: r >= M.RS for k, r in R.items()}
    P = {"すべて97以上": A97["w1"] & A97["m1"] & A97["m3"] & A97["m6"], "どれか1つが97以上": A97["w1"] | A97["m1"] | A97["m3"] | A97["m6"], "6か月だけ97以上": A97["m6"], "3か月と6か月が97以上": A97["m3"] & A97["m6"]}
    if m == "us":
        d = pd.Timestamp("2026-12-15")
        print("12/15", {n: sorted(C.columns[(B & q).loc[d]])[:40] for n, q in P.items()})
        for t in ("CDNA", "LFST"):
            if t in C:
                print(t, {k: round(float(R[k].loc[d, t]), 1) for k in R}, "adr", round(float(adr.loc[d, t]), 2), "hi", round(float(hi.loc[d, t]), 3), "ed", round(float(ed.loc[d, t]), 2), "vol50", float(W["volume"][t].rolling(50).mean().loc[d]) / 1e6)
        for lab, n in (("w1", 5), ("m1", 21), ("m3", 63), ("m6", 126)):   # 別の読み方：その銘柄の SPY 比の線が、過去 n 日の中で何番目か
            rl = C.div(spy, axis=0)
            own = rl.iloc[-(n + 40):].rolling(n).rank(pct=True) * 100
            print("own", lab, {t: round(float(own.loc[d, t]), 1) for t in ("CDNA", "LFST") if t in C})
    cl = C.ffill()
    e = W["open"].shift(-1)
    ix = C.index
    F, X = {}, {}
    for k in HZ:
        f = ((cl.shift(-k) / e - 1) * 100).where(ok)
        f[(f > 400) | (f < -97)] = np.nan
        a, b = np.nanpercentile(f.to_numpy(), [.1, 99.9])
        F[k] = f.clip(a, b)
        X[k] = F[k].sub(F[k].mean(axis=1), axis=0)

    def ev(q):
        di, ci = np.where(q.to_numpy())
        z = pd.DataFrame({"d": di, "y": ix.year.to_numpy()[di]})
        for k in HZ:
            z[f"x{k}"], z[f"f{k}"] = X[k].to_numpy()[di, ci], F[k].to_numpy()[di, ci]
        return z
    far = (adr >= 4) & (adr <= 15) & (hi >= .75) & (ed > 1) & ok
    m6 = A97["m6"]
    rows = [(f"Momentum Pullback：{n}", ev(B & q)) for n, q in P.items()]
    rows += [("　6か月だけ・はじめて入った日だけ", ev((B & m6) & ~(B & m6).shift(1, fill_value=False).rolling(10, min_periods=1).max().astype(bool))),
             ("比べ：6か月97以上で、21日平均から1 ADR より上（追いかけ）", ev(far & m6)), ("比べ：6か月97以上すべて", ev(m6 & ok)),
             ("比べ：RS を問わず、残りの条件だけ", ev(B)), ("6か月だけ・21日平均より上", ev(B & m6 & (ed >= 0))), ("6か月だけ・21日平均より下", ev(B & m6 & (ed < 0))),
             ("6か月だけ・50日平均より上", ev(B & m6 & (cl > cl.rolling(50).mean())))]
    old, J.PER = J.PER, PER
    L += [f"## {'米国株' if m == 'us' else '日本株'}", "", f"対象（最後の日）{int(ok.iloc[-3].sum()):,} 銘柄。1日あたりの銘柄数の平均：" + "、".join(f"{n} {float((B & q).loc[str(PER[0][1]):].sum(axis=1).mean()):.1f}" for n, q in P.items()), ""]
    rows = [(n, z[(z["y"] >= PER[0][1])]) for n, z in rows]
    J.table(L, "成績", rows, HZ)
    J.PER = old


def main():
    L = ["# Momentum Pullback（強く上げた銘柄の押し目）の検証（自動生成）", "", (__doc__ or "").split("合格：")[0].strip(), ""]
    W, ok, spy = us_panel()
    study("us", W, ok, spy, [("全期間", 2006, 2026), ("2006–15", 2006, 2015), ("2016–26", 2016, 2026), ("2020–26", 2020, 2026), ("2023–26", 2023, 2026)], L)
    W, ok, spy = jp_panel()
    study("jp", W, ok, None, [("全期間", 2018, 2026), ("2018–21", 2018, 2021), ("2022–26", 2022, 2026), ("2024–26", 2024, 2026)], L)
    J.out("mpb_eval.md", L)


def match():
    """投稿の銘柄（CDNA・LFST の2つだけ）と、いちばん合う読み方を探す。成績は見ない"""
    W, ok, spy = us_panel()
    W = {k: v.iloc[-420:] for k, v in W.items()}
    ok, spy = ok.iloc[-420:], spy.iloc[-420:]
    C = W["close"].ffill(limit=5)
    ret, adr, hi, ed = M.feats(C, W["high"], W["low"])
    B = M.base(adr, hi, ed) & ok
    al = C.notna()
    rl = C.div(spy, axis=0)
    D = {"全銘柄の中の順位": {k: M.rank(x, al) for k, x in ret.items()}, "自分の過去の中の位置": {k: rl.rolling(n).rank(pct=True) * 100 for k, n in M.SPAN.items()},
         "自分の過去の中の位置（最小〜最大）": {k: (rl - rl.rolling(n).min()) / (rl.rolling(n).max() - rl.rolling(n).min()) * 100 for k, n in M.SPAN.items()}}
    for d in ("2026-12-11", "2026-12-14", "2026-12-15"):
        t = pd.Timestamp(d)
        for nm, R in D.items():
            Z = {k: R[k].loc[t] >= 97 for k in R}
            b = B.loc[t]
            for c, q in (("すべて", Z["w1"] & Z["m1"] & Z["m3"] & Z["m6"]), ("どれか", Z["w1"] | Z["m1"] | Z["m3"] | Z["m6"]), ("1か月・3か月・6か月", Z["m1"] & Z["m3"] & Z["m6"]), ("3か月・6か月", Z["m3"] & Z["m6"]), ("6か月", Z["m6"])):
                x = sorted(C.columns[b & q])
                print("MATCH", d, nm, c, len(x), "CDNA" in x, "LFST" in x, x[:14])
        for k in ("CDNA", "LFST"):
            print("VAL", d, k, {n: {a: round(float(R[a].loc[t, k])) for a in R} for n, R in D.items()}, "ed", round(float(ed.loc[t, k]), 2), "adr", round(float(adr.loc[t, k]), 2))


if __name__ == "__main__":
    match() if "--match" in sys.argv else main()
