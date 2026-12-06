"""検証：トップダウン（業種・テーマの強さ、資金の流れ、流動性）で銘柄を絞ると、A1 の成績は良くなるか（日本株）。

考え方：指数 → 業種・テーマ（どこに資金が向かっているか）→ 個別銘柄、の順に見る。
- 業種：東証33業種（data/universe_jp.csv の sector）
- テーマ（細かい業種）：TradingView の industry（約100区分。自分で値動きから計算する。外部サイトのデータは使わない）
- 業種・テーマの指標（合図の日の終値まで。先読みなし）。メンバーは等ウェイト、5銘柄未満の日は使わない
  RS3M：メンバーの63日騰落率の中央値 − TOPIX（1306）の63日騰落率 → その日の全業種での順位（0〜1、1が最強）
  RS1M：同じく21日
  ブレッドス：メンバーのうち50日線の上にいる割合
  資金流入：売買代金（終値×出来高）の合計の20日平均 ÷ 120日平均（1より大きいほど資金が増えている）
- 個別：売買代金の20日平均（円）
合図：research/rank_trades.json の日本株（判定4の最初の日、2000〜2026）
(1) 指標の5分位ごとの1回の損益（同じ月の平均との差・対数平均）を全期間／2008–19／2020–26 で
(2) 運用：今のサイト（★が先、ADR% 2.5に近い順、時価総額1000億未満の★なしは見送り）に、業種・テーマ・流動性の絞り込みや並び替えを足す。
    10銘柄・20銘柄、25%をランダムに外して30通り（全方式で同じ外し方）。選ぶのは 2008–19、確かめるのは 2020–26。
出力：research/sector_summary.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cloud as RC  # noqa: E402
import research_rank2 as R2  # noqa: E402

ROOT = R2.ROOT
OUT = R2.OUT
RUNS = int(os.environ.get("RUNS", "30"))
PER3 = [("2000–26", 2000, 2027), ("2008–19", 2008, 2020), ("2020–26", 2020, 2027)]


def tv_industry() -> dict:
    body = {"columns": ["name", "industry"],
            "filter": [{"left": "exchange", "operation": "equal", "right": "TSE"},
                       {"left": "type", "operation": "equal", "right": "stock"}],
            "range": [0, 6000], "options": {"lang": "ja"}}
    r = requests.post("https://scanner.tradingview.com/japan/scan", json=body, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return {str(x["d"][0]): (x["d"][1] or "") for x in r.json().get("data", [])}


def group_metrics(C, V, gmap, bench):
    """C, V：日付×銘柄。gmap：銘柄→グループ。返り値：指標名→日付×グループ。"""
    cols = [c for c in C.columns if gmap.get(c)]
    g = pd.Series({c: gmap[c] for c in cols})
    C, V = C[cols], V[cols]
    out = {}
    valid = C.notna()
    cnt = valid.T.groupby(g).sum().T
    ok = cnt >= 5
    for nm, n in (("RS3M", 63), ("RS1M", 21)):
        r = C / C.shift(n) - 1
        med = r.T.groupby(g).median().T
        b = bench / bench.shift(n) - 1
        rel = med.sub(b.reindex(med.index), axis=0).where(ok)
        out[nm] = rel.rank(axis=1, pct=True)
    ma = C.rolling(50, min_periods=50).mean()
    above = (C > ma).where(ma.notna())
    out["ブレッドス"] = above.T.groupby(g).mean().T.where(ok)
    tv = (C * V).fillna(0)
    gs = tv.T.groupby(g).sum().T
    out["資金流入"] = (gs.rolling(20).mean() / gs.rolling(120).mean()).where(ok).replace([np.inf, -np.inf], np.nan)
    return out


def main():
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    print("signals", len(df), flush=True)
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    sec = {f"{c}.T": s for c, s in zip(uni["code"], uni["sector"].fillna(""))}
    try:
        ind = {f"{c}.T": v for c, v in tv_industry().items()}
    except Exception as e:  # noqa: BLE001
        print("industry failed", e, file=sys.stderr)
        ind = {}
    print("sectors", len(set(sec.values())), "industries", len(set(ind.values())), flush=True)

    tick = sorted(set(sec) | set(df["tic"]))
    prices = RC.dl(tick)
    bench = RC.dl(["1306.T"])["1306.T"]["close"]
    print("downloaded", len(prices), flush=True)
    s0 = pd.Timestamp("1999-06-01")
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    C = C[C.index >= s0].astype("float32")
    V = pd.DataFrame({t: p["volume"] for t, p in prices.items()}).reindex(C.index).astype("float32")
    bench = bench.reindex(C.index).ffill()
    M = {"業種": group_metrics(C, V, sec, bench)}
    if ind:
        M["テーマ"] = group_metrics(C, V, ind, bench)
    liq = (C * V).rolling(20, min_periods=10).mean()
    print("metrics done", flush=True)

    # 合図の日の値を引く
    dts = pd.to_datetime(df["date"])
    pos = C.index.get_indexer(dts)
    feats = {}
    for gk, mm in M.items():
        gmap = sec if gk == "業種" else ind
        for mk, X in mm.items():
            gi = X.columns.get_indexer([gmap.get(t, "") for t in df["tic"]])
            v = np.full(len(df), np.nan)
            okm = (pos >= 0) & (gi >= 0)
            v[okm] = X.to_numpy()[pos[okm], gi[okm]]
            feats[f"{gk}{mk}"] = v
    li = liq.columns.get_indexer(df["tic"])
    v = np.full(len(df), np.nan)
    okm = (pos >= 0) & (li >= 0)
    v[okm] = liq.to_numpy()[pos[okm], li[okm]]
    feats["個別売買代金（億円）"] = v / 1e8
    for k, v in feats.items():
        df[k] = v
    del C, V, liq

    lr = np.log1p(df["ret"].clip(-0.99, None))
    L = ["# トップダウン（業種・テーマ・資金・流動性）で絞ると良くなるか：日本株（自動生成）", "",
         f"合図 {len(df)} 回。業種＝東証33業種、テーマ＝TradingView の industry（{len(set(ind.values()))}区分）。値はすべて合図の日の終値まで。", "",
         "## (1) 指標の5分位ごとの1回の損益：同じ月の平均との差（％）／対数平均（％、複利で効く値）／回数", ""]
    for k in feats:
        x = df[k]
        q = pd.qcut(x.rank(method="first"), 5, labels=["Q1（低）", "Q2", "Q3", "Q4", "Q5（高）"])
        L += [f"#### {k}（区切り：{', '.join(f'{v:.2f}' for v in x.quantile([.2, .4, .6, .8]))}）", "",
              "| 5分位 | " + " | ".join(p[0] for p in PER3) + " |", "|---|" + "---|" * len(PER3)]
        for b in ["Q1（低）", "Q2", "Q3", "Q4", "Q5（高）"]:
            cells = []
            for _, a, z in PER3:
                m = (q == b) & (df["y"] >= a) & (df["y"] < z)
                cells.append(f"{df.loc[m, 'yd'].mean() * 100:+.1f}／{lr[m].mean() * 100:+.1f}／{int(m.sum())}")
            L.append(f"| {b} | " + " | ".join(cells) + " |")
        na = x.isna().sum()
        L += [f"（値なし {na} 回）", ""]
    open(os.path.join(OUT, "sector_summary.md"), "w").write("\n".join(L))

    # (2) 運用
    def rk(k):  # その日の合図どうしでなく、指標の値そのもの（業種の順位は全業種での順位）
        return df[k].to_numpy()
    adr = -np.abs(df["adr"].astype(float).to_numpy() - 2.5)
    adr = np.nan_to_num(adr, nan=-99)
    base_keep = np.ones(len(df), bool)
    V3 = rk("業種RS3M"); T3 = rk("テーマRS3M") if "テーマRS3M" in df else np.full(len(df), np.nan)
    FL = rk("業種資金流入"); BR = rk("業種ブレッドス"); LQ = rk("個別売買代金（億円）")
    nz = lambda a, d: np.where(np.isnan(a), d, a)  # noqa: E731
    variants = {
        "今のサイト（ADR% 2.5に近い順）": (adr, base_keep),
        "業種RS 下位20%を除く": (adr, nz(V3, 1) > 0.2),
        "業種RS 下位40%を除く": (adr, nz(V3, 1) > 0.4),
        "業種RS 上位40%だけ": (adr, nz(V3, 0) > 0.6),
        "テーマRS 下位20%を除く": (adr, nz(T3, 1) > 0.2),
        "テーマRS 下位40%を除く": (adr, nz(T3, 1) > 0.4),
        "テーマRS 上位40%だけ": (adr, nz(T3, 0) > 0.6),
        "業種ブレッドス50%以上だけ": (adr, nz(BR, 1) >= 0.5),
        "業種の資金流入1以上だけ": (adr, nz(FL, 1) >= 1.0),
        "売買代金1億円以上だけ": (adr, nz(LQ, 0) >= 1),
        "売買代金3億円以上だけ": (adr, nz(LQ, 0) >= 3),
        "売買代金10億円以上だけ": (adr, nz(LQ, 0) >= 10),
        "並び：業種RSの強い順": (nz(V3, 0), base_keep),
        "並び：テーマRSの強い順": (nz(T3, 0), base_keep),
        "並び：ADR%の区分→業種RS": (np.round(adr * 2) * 10 + nz(V3, 0), base_keep),
        "ランダム": (np.random.default_rng(5).random(len(df)), base_keep),
    }
    for k, (_, kp) in variants.items():
        print(k, "kept", round(float(kp.mean()) * 100, 1), "%", flush=True)
    RC_dl = RC.dl
    RC.dl = lambda tickers, adjusted=False: {t: prices[t] for t in tickers if t in prices}  # 落としたものを使い回す
    P = R2.portfolio_setup(df)
    RC.dl = RC_dl
    T = P["T"]
    assert len(T) == len(df)
    PER = R2.PER
    base_k = "今のサイト（ADR% 2.5に近い順）"
    for slots in (10, 20):
        rng = np.random.default_rng(41)
        acc = {k: [] for k in variants}
        for r in range(RUNS):
            drop = rng.random(len(T)) >= 0.25
            for k, (key, kp) in variants.items():
                acc[k].append(R2.metrics(P["cal"], R2.sim(P, drop & kp, np.asarray(key, float), slots)))
            print("slots", slots, "run", r, flush=True)
        base, rnd = acc[base_k], acc["ランダム"]
        L += [f"## (2) 運用 {slots}銘柄（年率％±標準誤差／最大の落ち込み％、{RUNS}通り）", "",
              "| 方式 | 残る合図 | " + " | ".join(p[0] for p in PER) + " | 今との差 作る期間 | 今との差 確かめる期間 | ランダムとの差 全期間 | 今に勝った年 |",
              "|---|---|" + "---|" * (len(PER) + 4)]
        for k in variants:
            cells = []
            for pn, *_ in PER:
                c = np.array([m[pn][0] for m in acc[k]]); d = np.array([m[pn][1] for m in acc[k]])
                cells.append(f"{c.mean():.1f}±{c.std(ddof=1) / np.sqrt(RUNS):.1f}／{d.mean():.0f}")
            dd = []
            for ref, pn in ((base, "2008–19（作る期間）"), (base, "2020–26（確かめる期間）"), (rnd, "2008–26")):
                x = np.array([acc[k][i][pn][0] - ref[i][pn][0] for i in range(RUNS)])
                dd.append(f"{x.mean():+.2f}±{x.std(ddof=1) / np.sqrt(RUNS):.2f}")
            wins = sum(1 for Y in range(2008, 2027) if np.mean([m[Y][0] for m in acc[k]]) > np.mean([m[Y][0] for m in base]))
            L.append(f"| {k} | {variants[k][1].mean() * 100:.0f}% | " + " | ".join(cells) + " | " + " | ".join(dd) + f" | {wins}/19 |")
        L += ["", f"単年の損益％（{slots}銘柄）", "| 方式 | " + " | ".join(str(Y) for Y in range(2008, 2027)) + " |", "|---|" + "---|" * 19]
        for k in variants:
            L.append(f"| {k} | " + " | ".join(f"{np.mean([m[Y][0] for m in acc[k]]):+.0f}" for Y in range(2008, 2027)) + " |")
        L.append("")
        open(os.path.join(OUT, "sector_summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
