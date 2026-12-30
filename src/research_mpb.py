"""Momentum Pullback（強く上げた銘柄の押し目。src/mompb.py）の検証。形と区切りは計算の前に固定。

- 元：oratnek さんの公開の条件（2026-12-15）。時価総額10億ドル以上、出来高の50日平均100万株以上、ADR 4〜15%、不動産を除く、RS（1週・1か月・3か月・6か月）97以上、
  52週高値から25%以内、21日の指数平均から1 ADR 以内（下も含む）
- RS の読み方は投稿の画像だけでは決まらないので、投稿の銘柄（CDNA・LFST の2つ。米国 12/14 の引け）と突き合わせて決めた（成績は見ていない）：
  「全銘柄の中の順位」では、4つすべて→0銘柄、どれか1つ→29銘柄で LFST が入らない。「自分の過去の中の位置（SPY 比）」で4つすべて→9銘柄で、2つとも入る。後のほうを使う（残り7銘柄の違いは、ADR などの細かい計算の差と思われる）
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
    t = J.read("/indices/bars/daily/topix", ["Date", "C"]).drop_duplicates("Date").set_index("Date")["C"]
    t.index = pd.to_datetime(t.index)
    return W, ok, t.sort_index().reindex(W["close"].index).ffill()


def study(m, W, ok, ixc, PER, L):
    C, H, Lo = W["close"].ffill(limit=5), W["high"], W["low"]
    rs, adr, hi, ed = M.feats(C, H, Lo, ixc)
    S = M.strong(rs) & ok
    B = M.near(adr, hi, ed) & ok
    B25 = M.near(adr, hi, ed, 2.5) & ok
    Q = S & B
    dc = Q.sum(axis=1)
    print("DBG", m, "2026-12", {str(k.date()): int(v) for k, v in dc.loc["2026-12"].items()}, flush=True)
    print("DBG", m, "年ごとの平均", dc.groupby(dc.index.year).mean().round(2).to_dict())
    print("DBG", m, "多い日", {str(k.date()): int(v) for k, v in dc.nlargest(15).items()})
    for y in ("2024", "2026-11", "2026-12"):
        print("DBG", m, y, {n: round(float(x.loc[y].sum(axis=1).mean()), 1) for n, x in dict(ok=ok, 強い=S, 近い=B, 四=Q, w1=(rs["w1"] >= 97) & ok, m1=(rs["m1"] >= 97) & ok, m3=(rs["m3"] >= 97) & ok, m6=(rs["m6"] >= 97) & ok).items()}, "指数の欠け", int(ixc.loc[y].isna().sum()))
    print("DBG", m, "指数の1日の変化の大きい日", (ixc / ixc.shift(1) - 1).abs().nlargest(8).round(3).rename(lambda k: str(k.date())).to_dict(), flush=True)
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
        return z[z["y"] >= PER[0][1]]
    a4 = (adr >= 4) & (adr <= 15) & (hi >= .75) & ok
    m200, m50 = cl.rolling(200, min_periods=150).mean(), cl.rolling(50).mean()
    rows = [("Momentum Pullback（投稿の条件すべて）", ev(Q)), ("　はじめて入った日だけ（10日以内の2回目を除く）", ev(Q & ~Q.shift(1, fill_value=False).rolling(10, min_periods=1).max().astype(bool))),
            ("　21日平均より上", ev(Q & (ed >= 0))), ("　21日平均より下", ev(Q & (ed < 0))), ("　200日線の上", ev(Q & (cl > m200))), ("　200日線の下", ev(Q & (cl < m200))),
            ("　50日線の上", ev(Q & (cl > m50))),
            ("比べ：RS は同じで、21日平均から1 ADR より上（追いかけ）", ev(S & a4 & (ed > 1))), ("比べ：RS を問わず、押し目の条件だけ", ev(B)), ("比べ：押し目を問わず、RS と ADR と高値の近さだけ", ev(S & a4)),
            ("ADR を2.5%以上にゆるめる", ev(S & B25))]
    old, J.PER = J.PER, PER
    n = Q.loc[str(PER[0][1]):].sum(axis=1)
    L += [f"## {'米国株' if m == 'us' else '日本株'}", "", f"対象（最後の日）{int(ok.iloc[-3].sum()):,} 銘柄。Momentum Pullback は1日あたり平均 {n.mean():.1f} 銘柄（2023年〜 {n.loc['2023':].mean():.1f}）、1つも無い日 {(n == 0).mean() * 100:.0f}%。", ""]
    J.table(L, "成績", rows, HZ)
    J.PER = old


def main():
    L = ["# Momentum Pullback（強く上げた銘柄の押し目）の検証（自動生成）", "", (__doc__ or "").split("合格：")[0].strip(), ""]
    W, ok, spy = us_panel()
    study("us", W, ok, spy, [("全期間", 2006, 2026), ("2006–15", 2006, 2015), ("2016–26", 2016, 2026), ("2020–26", 2020, 2026), ("2023–26", 2023, 2026)], L)
    W, ok, spy = jp_panel()
    study("jp", W, ok, spy, [("全期間", 2018, 2026), ("2018–21", 2018, 2021), ("2022–26", 2022, 2026), ("2024–26", 2024, 2026)], L)
    J.out("mpb_eval.md", L)


if __name__ == "__main__":
    main()
