"""検証：リーダー銘柄・先導銘柄に出た A1 の合図は成績が良いか（日本株）。

グループ：東証33業種（data/universe_jp.csv の sector）と、細かい業種（TradingView の industry）。
値はすべて合図の日の終値まで（先読みなし）。グループは5銘柄以上の日だけ。
- 業種内の強さ：その銘柄の63日騰落率の、同じグループの中での順位（0〜1、1が最強）
- 業種内の売買代金：売買代金20日平均の、同じグループの中での順位（0〜1）
- リーダー：業種内の強さ 上位20% かつ 業種内の売買代金 上位50%（＝資金が集まっていて一番強い）
- 先導度：その銘柄の「252日高値への近さ（終値÷252日高値）」− グループの中央値。
          プラスが大きいほど、グループより先に高値を取りに行っている（先導）
- 先導：先導度 上位20%（グループ内）かつ 21日以内に252日高値を更新
- 業種の強さ：グループの63日騰落率の中央値の、全グループでの順位（v70 の業種列と同じ）
合図：research/rank_trades.json の日本株（判定4の最初の日）
(1) 指標の5分位ごとの1回の損益（同じ月の平均との差／対数平均）を 全期間・2008–19・2020–26
(2) 運用：v70 のサイト（業種 上位40%か★、ADR% 2.5に近い順）を基準に、リーダー・先導で絞る／先に並べる。
    10・20銘柄、25%をランダムに外して30通り。2020–26 を重視（ユーザーの方針）、2008–19 も並べて示す。
出力：research/leader_summary.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cloud as RC  # noqa: E402
import research_rank2 as R2  # noqa: E402
import research_sector as RS  # noqa: E402

ROOT = R2.ROOT
OUT = R2.OUT
RUNS = int(os.environ.get("RUNS", "30"))
PER3 = RS.PER3


def within(X: pd.DataFrame, g: pd.Series, ok: pd.DataFrame) -> pd.DataFrame:
    """日付×銘柄 X を、グループ内の順位（0〜1）に。"""
    R = X.T.groupby(g).rank(pct=True).T
    gi = g.reindex(X.columns)
    okc = ok.reindex(columns=sorted(set(gi.dropna()))).fillna(False)
    mask = pd.DataFrame({c: okc[gi[c]] for c in X.columns if gi.get(c) in okc.columns}).reindex(columns=X.columns).fillna(False)
    return R.where(mask)


def main():
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    print("signals", len(df), flush=True)
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    sec = {f"{c}.T": s for c, s in zip(uni["code"], uni["sector"].fillna("")) if s}
    try:
        ind = {f"{c}.T": v for c, v in RS.tv_industry().items() if v}
    except Exception as e:  # noqa: BLE001
        print("industry failed", e, file=sys.stderr)
        ind = {}
    tick = sorted(set(sec) | set(df["tic"]))
    prices = RC.dl(tick)
    print("downloaded", len(prices), flush=True)
    s0 = pd.Timestamp("1999-06-01")
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    C = C[C.index >= s0].astype("float32")
    V = pd.DataFrame({t: p["volume"] for t, p in prices.items()}).reindex(C.index).astype("float32")

    dts = pd.to_datetime(df["date"])
    sd = sorted(set(C.index[C.index.get_indexer(dts[dts.isin(C.index)])]))
    r63 = (C / C.shift(63) - 1)
    tv20 = (C * V).rolling(20, min_periods=10).mean()
    hi = C.rolling(252, min_periods=200).max()
    near = C / hi
    newhi = (C >= hi * 0.9999).astype("float32").rolling(21, min_periods=1).max().where(hi.notna())
    # 合図の日だけに絞って計算（メモリと時間の節約）
    r63s, tvs, nears, nhs = r63.loc[sd], tv20.loc[sd], near.loc[sd], newhi.loc[sd]
    del r63, tv20, hi, near, newhi
    feats = {}
    pos = pd.Index(sd).get_indexer(dts)
    ci = C.columns.get_indexer(df["tic"])
    okm = (pos >= 0) & (ci >= 0)

    def pick(X):
        v = np.full(len(df), np.nan)
        v[okm] = X.to_numpy()[pos[okm], ci[okm]]
        return v
    for gk, gmap in (("業種", sec), ("細業種", ind)):
        if not gmap:
            continue
        cols = [c for c in C.columns if c in gmap]
        g = pd.Series({c: gmap[c] for c in cols})
        cnt = r63s[cols].notna().T.groupby(g).sum().T
        ok = cnt >= 5
        X = within(r63s[cols], g, ok).reindex(columns=C.columns)
        feats[f"{gk}内の強さ"] = pick(X)
        X = within(tvs[cols], g, ok).reindex(columns=C.columns)
        feats[f"{gk}内の売買代金"] = pick(X)
        med = nears[cols].T.groupby(g).median().T
        lead = nears[cols] - med.reindex(columns=g.values).set_axis(cols, axis=1)
        lead = lead.where(ok.reindex(columns=g.values).set_axis(cols, axis=1))
        feats[f"{gk}の先導度"] = pick(lead.reindex(columns=C.columns))
        feats[f"{gk}の先導度（業種内順位）"] = pick(within(lead, g, ok).reindex(columns=C.columns))
        gr = r63s[cols].T.groupby(g).median().T.where(ok).rank(axis=1, pct=True)
        gi = gr.columns.get_indexer([gmap.get(t, "") for t in df["tic"]])
        v = np.full(len(df), np.nan)
        m2 = (pos >= 0) & (gi >= 0)
        v[m2] = gr.to_numpy()[pos[m2], gi[m2]]
        feats[f"{gk}の強さ"] = v
    feats["21日以内に252日高値"] = pick(nhs)
    for k, v in feats.items():
        df[k] = v
    nz = lambda a, d: np.where(np.isnan(a), d, a)  # noqa: E731
    for gk in ("業種", "細業種"):
        if f"{gk}内の強さ" not in df:
            continue
        df[f"{gk}リーダー"] = ((nz(df[f"{gk}内の強さ"].to_numpy(), 0) > 0.8) & (nz(df[f"{gk}内の売買代金"].to_numpy(), 0) > 0.5)).astype(float)
        df[f"{gk}先導"] = ((nz(df[f"{gk}の先導度（業種内順位）"].to_numpy(), 0) > 0.8) & (nz(df["21日以内に252日高値"].to_numpy(), 0) > 0)).astype(float)
    print("features done", flush=True)

    lr = np.log1p(df["ret"].clip(-0.99, None))
    star = df["star"].astype(bool).to_numpy()
    strong = nz(df["業種の強さ"].to_numpy(), 1) > 0.6
    L = ["# リーダー銘柄・先導銘柄の検証（自動生成）", "",
         f"合図 {len(df)} 回。業種＝東証33業種、細業種＝TradingView の industry（{len(set(ind.values()))}区分）。値はすべて合図の日の終値まで。", "",
         "## (1) 指標ごとの1回の損益：同じ月の平均との差（％）／対数平均（％）／回数", ""]
    for k in [c for c in df.columns if c in feats or c.endswith("リーダー") or c.endswith("先導")]:
        x = df[k]
        if x.nunique() <= 2:
            bins = x.fillna(-1).map({1.0: "はい", 0.0: "いいえ", -1: "値なし"})
            labs = ["はい", "いいえ"]
        else:
            bins = pd.qcut(x.rank(method="first"), 5, labels=["Q1（低）", "Q2", "Q3", "Q4", "Q5（高）"])
            labs = ["Q1（低）", "Q2", "Q3", "Q4", "Q5（高）"]
        L += [f"#### {k}", "", "| 区分 | " + " | ".join(p[0] for p in PER3) + " | 2020–26 で 強い業種か★ の中だけ |", "|---|" + "---|" * (len(PER3) + 1)]
        for b in labs:
            cells = []
            for _, a, z in PER3:
                m = (bins == b) & (df["y"] >= a) & (df["y"] < z)
                cells.append(f"{df.loc[m, 'yd'].mean() * 100:+.1f}／{lr[m].mean() * 100:+.1f}／{int(m.sum())}")
            m = (bins == b) & (df["y"] >= 2020) & (strong | star)
            cells.append(f"{df.loc[m, 'yd'].mean() * 100:+.1f}／{lr[m].mean() * 100:+.1f}／{int(m.sum())}")
            L.append(f"| {b} | " + " | ".join(cells) + " |")
        L.append("")
    open(os.path.join(OUT, "leader_summary.md"), "w").write("\n".join(L))

    adr = np.nan_to_num(-np.abs(df["adr"].astype(float).to_numpy() - 2.5), nan=-99)
    keep = strong | star
    allk = np.ones(len(df), bool)
    LD = nz(df.get("業種リーダー", pd.Series(0, index=df.index)).to_numpy(), 0) > 0
    LD2 = nz(df.get("細業種リーダー", pd.Series(0, index=df.index)).to_numpy(), 0) > 0
    SD = nz(df.get("業種先導", pd.Series(0, index=df.index)).to_numpy(), 0) > 0
    SD2 = nz(df.get("細業種先導", pd.Series(0, index=df.index)).to_numpy(), 0) > 0
    WS = nz(df["業種内の強さ"].to_numpy(), 0.5)
    variants = {
        "v69（絞り込みなし）": (adr, allk),
        "v70（業種 上位40%か★）": (adr, keep),
        "v70＋リーダーを先に（業種）": (adr + LD * 10, keep),
        "v70＋リーダーを先に（細業種）": (adr + LD2 * 10, keep),
        "v70＋先導を先に（業種）": (adr + SD * 10, keep),
        "v70＋先導を先に（細業種）": (adr + SD2 * 10, keep),
        "v70＋リーダーか先導を先に（両方）": (adr + (LD | LD2 | SD | SD2) * 10, keep),
        "v70＋業種内の強さ 上位50%だけ": (adr, keep & (WS > 0.5)),
        "v70＋業種内の強さ 下位30%を除く": (adr, keep & (WS > 0.3)),
        "v70＋並び：ADR%の区分→業種内の強さ": (np.round(adr * 2) * 10 + WS, keep),
        "ランダム": (np.random.default_rng(5).random(len(df)), allk),
    }
    for k, (_, kp) in variants.items():
        print(k, "kept", round(float(kp.mean()) * 100, 1), flush=True)
    L += ["## 目印のつく合図の割合", "",
          f"業種リーダー {LD.mean() * 100:.1f}%／細業種リーダー {LD2.mean() * 100:.1f}%／業種先導 {SD.mean() * 100:.1f}%／細業種先導 {SD2.mean() * 100:.1f}%", ""]
    RC_dl = RC.dl
    RC.dl = lambda tickers, adjusted=False: {t: prices[t] for t in tickers if t in prices}
    P = R2.portfolio_setup(df)
    RC.dl = RC_dl
    PER = R2.PER
    base_k = "v70（業種 上位40%か★）"
    for slots in (10, 20):
        rng = np.random.default_rng(41)
        acc = {k: [] for k in variants}
        for r in range(RUNS):
            drop = rng.random(len(P["T"])) >= 0.25
            for k, (key, kp) in variants.items():
                acc[k].append(R2.metrics(P["cal"], R2.sim(P, drop & kp, np.asarray(key, float), slots)))
            print("slots", slots, "run", r, flush=True)
        base, rnd = acc[base_k], acc["ランダム"]
        L += [f"## (2) 運用 {slots}銘柄（年率％±標準誤差／最大の落ち込み％、{RUNS}通り）", "",
              "| 方式 | 残る合図 | " + " | ".join(p[0] for p in PER) + " | v70との差 2008–19 | v70との差 2020–26 | ランダムとの差 全期間 | v70に勝った年（2020–26） |",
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
            wins = sum(1 for Y in range(2020, 2027) if np.mean([m[Y][0] for m in acc[k]]) > np.mean([m[Y][0] for m in base]))
            L.append(f"| {k} | {variants[k][1].mean() * 100:.0f}% | " + " | ".join(cells) + " | " + " | ".join(dd) + f" | {wins}/7 |")
        L += ["", f"単年の損益％（{slots}銘柄）", "| 方式 | " + " | ".join(str(Y) for Y in range(2008, 2027)) + " |", "|---|" + "---|" * 19]
        for k in variants:
            L.append(f"| {k} | " + " | ".join(f"{np.mean([m[Y][0] for m in acc[k]]):+.0f}" for Y in range(2008, 2027)) + " |")
        L.append("")
        open(os.path.join(OUT, "leader_summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
