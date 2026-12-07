"""検証：「強い業種」「強いテーマ」の絞り込み条件を最良にする（日本株）。

今のサイト（v70〜）：業種の3か月の強さが上位40%か★ だけを残す（research/sector_summary.md）。
ここでは条件を広く比べる。
- 業種（東証33業種）の強さ＝その業種の銘柄の騰落率の中央値を全業種で順位にしたもの（0〜1、1が最強）。
  期間 5D・10D・1M・3M・6M、組み合わせ（1Mと3Mの平均順位など）、しきい値 上位30・40・50・60%
- テーマ（data/themes_jp.json：テーマETFの全保有銘柄＋自作）の強さ＝同じ作り方。1銘柄が複数テーマに入るときは
  いちばん強いテーマの順位。テーマに入っていない銘柄は「テーマ条件を満たさない」。
  注意：テーマの構成銘柄は「今の」ものなので後知恵を含む（今テーマに入っている銘柄は最近上がった銘柄が多い）。
  そこで比べる相手を「テーマに入っていれば残す（強さは見ない）」にする。これより良ければ「強さ」に意味がある。
  また Global X Japan のテーマETFは2021年からなので、テーマは 2021–26 を主に見る。
- どれも★（月足パラボリック上向き1〜3か月目）は残す（今のサイトと同じ）。
運用：今のサイトと同じ（★が先、ADR% 2.5 に近い順、時価総額1000億未満の★なしは見送り）。10銘柄・20銘柄、
25%をランダムに外して RUNS 通り（全方式で同じ外し方）。選ぶのは 2008–19、確かめるのは 2020–26（テーマは 2021–26）。
出力：research/strength_summary.md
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

ROOT = R2.ROOT
OUT = R2.OUT
RUNS = int(os.environ.get("RUNS", "20"))
PERS = {"5D": 5, "10D": 10, "1M": 21, "3M": 63, "6M": 126}
PERIODS = [("2008–26", 2008, 2027), ("2008–19 作る", 2008, 2020), ("2020–26 確かめる", 2020, 2027), ("2021–26 テーマ期", 2021, 2027),
           ("2008–14", 2008, 2015), ("2015–19", 2015, 2020)]


def group_ranks(C, gmap):
    """日付×グループの順位（期間ごと）。gmap：銘柄→[グループ]。5銘柄未満の日は NaN。"""
    pairs = [(c, g) for c in C.columns for g in gmap.get(c, [])]
    cols = [p[0] for p in pairs]
    grp = pd.Series([p[1] for p in pairs])
    X = C[cols]
    X.columns = range(len(cols))
    cnt = X.notna().T.groupby(grp.values).sum().T
    ok = cnt >= 5
    out = {}
    for k, n in PERS.items():
        r = X / X.shift(n) - 1
        med = r.T.groupby(grp.values).median().T.where(ok)
        out[k] = med.rank(axis=1, pct=True)
    return out


def at_signal(R, df, pos, gmap):
    """合図ごとに、その銘柄の属するグループの順位の最大（いちばん強いグループ）。"""
    A = R.to_numpy()
    ci = {g: i for i, g in enumerate(R.columns)}
    v = np.full(len(df), np.nan)
    for j, (p, t) in enumerate(zip(pos, df["tic"])):
        if p < 0:
            continue
        gs = [ci[g] for g in gmap.get(t, []) if g in ci]
        if gs:
            x = A[p, gs]
            if np.isfinite(x).any():
                v[j] = np.nanmax(x)
    return v


def metrics(cal, cv_all):
    out = {}
    for pn, a, b in PERIODS:
        m = (cal.year >= a) & (cal.year < b)
        cv = cv_all[m]
        yrs = (cal[m][-1] - cal[m][0]).days / 365.25
        out[pn] = (((cv[-1] / cv[0]) ** (1 / yrs) - 1) * 100, float((cv / np.maximum.accumulate(cv) - 1).min()) * 100)
    for Y in range(2008, 2027):
        m = np.where(cal.year == Y)[0]
        if len(m) > 1:
            s = m[0] - 1 if m[0] > 0 else m[0]
            out[Y] = ((cv_all[m[-1]] / cv_all[s] - 1) * 100, 0.0)
    return out


def main():
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    print("signals", len(df), flush=True)
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    sec = {f"{c}.T": [s] for c, s in zip(uni["code"], uni["sector"].fillna("")) if s}
    js = json.load(open(os.path.join(ROOT, "data", "themes_jp.json"), encoding="utf-8"))
    thm: dict = {}
    for th in js["themes"]:
        for m in th.get("members", []):
            t = f"{m['code']}.T"
            thm.setdefault(t, []).append(th["name"])
    print("sectors", len({s[0] for s in sec.values()}), "themes", len(js["themes"]), "theme stocks", len(thm), flush=True)

    tick = sorted(set(sec) | set(thm) | set(df["tic"]))
    prices = RC.dl(tick)
    print("downloaded", len(prices), flush=True)
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    C = C[C.index >= "1999-06-01"].astype("float32")
    SR = group_ranks(C, {t: v for t, v in sec.items() if t in C.columns})
    TR = group_ranks(C, {t: v for t, v in thm.items() if t in C.columns})
    print("ranks done", flush=True)
    pos = C.index.get_indexer(pd.to_datetime(df["date"]))
    F = {}
    for k in PERS:
        F[f"業種{k}"] = at_signal(SR[k], df, pos, sec)
        F[f"テーマ{k}"] = at_signal(TR[k], df, pos, thm)
    inth = np.array([t in thm for t in df["tic"]])
    del C
    star = df["star"].astype(bool).to_numpy()
    nz = lambda a: np.nan_to_num(a, nan=-1.0)  # noqa: E731  値なしは条件を満たさない扱い
    S = {k: nz(F[f"業種{k}"]) for k in PERS}
    T = {k: nz(F[f"テーマ{k}"]) for k in PERS}
    S13 = np.where((S["1M"] >= 0) & (S["3M"] >= 0), (S["1M"] + S["3M"]) / 2, -1)
    T13 = np.where((T["1M"] >= 0) & (T["3M"] >= 0), (T["1M"] + T["3M"]) / 2, -1)
    S136 = np.where((S["1M"] >= 0) & (S["3M"] >= 0) & (S["6M"] >= 0), (S["1M"] + S["3M"] + S["6M"]) / 3, -1)

    V = {"絞らない（★を先・ADR順）": np.ones(len(df), bool), "今のサイト：業種3M上位40%か★": (S["3M"] > 0.6) | star}
    for k in PERS:
        for top in (30, 40, 50, 60):
            V[f"業種{k} 上位{top}%か★"] = (S[k] > 1 - top / 100) | star
    for top in (30, 40, 50):
        V[f"業種(1M+3M)平均 上位{top}%か★"] = (S13 > 1 - top / 100) | star
        V[f"業種(1M+3M+6M)平均 上位{top}%か★"] = (S136 > 1 - top / 100) | star
    V["業種1M・3Mとも上位50%か★"] = ((S["1M"] > 0.5) & (S["3M"] > 0.5)) | star
    V["テーマに入っていれば（強さ見ない）か★"] = inth | star
    for k in ("10D", "1M", "3M", "6M"):
        for top in (30, 40, 50):
            V[f"テーマ{k} 上位{top}%か★"] = (T[k] > 1 - top / 100) | star
    for top in (30, 40, 50):
        V[f"テーマ(1M+3M)平均 上位{top}%か★"] = (T13 > 1 - top / 100) | star
    for sk, tk in (("3M", "3M"), ("1M", "1M"), ("3M", "1M")):
        V[f"業種{sk}上位40% または テーマ{tk}上位40% か★"] = (S[sk] > 0.6) | (T[tk] > 0.6) | star
        V[f"業種{sk}上位40% かつ テーマ{tk}上位50%（テーマ外は業種だけ）か★"] = ((S[sk] > 0.6) & ((T[tk] > 0.5) | ~inth)) | star
    rng0 = np.random.default_rng(5)
    for k, kp in V.items():
        print(f"{k}: 残る {kp.mean() * 100:.0f}%", flush=True)

    # 1回の損益（合図の質）：残る合図の 同じ月の平均との差 と 対数平均
    lr = np.log1p(df["ret"].clip(-0.99, None)).to_numpy()
    yd = df["yd"].to_numpy()
    yv = df["y"].to_numpy()
    L = ["# 強い業種・強いテーマの絞り込み条件の比較（自動生成）", "",
         f"合図 {len(df)} 回（日本株 2000–26）。どの方式も★は残す。業種・テーマの強さは合図の日の終値まで（先読みなし）。テーマは今の構成銘柄なので後知恵を含む。", "",
         "## (1) 残る合図の1回の損益：同じ月の平均との差％／対数平均％／残る割合", "",
         "| 方式 | 2008–19 | 2020–26 | 2021–26 |", "|---|---|---|---|"]
    for k, kp in V.items():
        cells = []
        for a, z in ((2008, 2020), (2020, 2027), (2021, 2027)):
            m = kp & (yv >= a) & (yv < z)
            base = (yv >= a) & (yv < z)
            cells.append(f"{yd[m].mean() * 100:+.2f}／{lr[m].mean() * 100:+.2f}／{m.sum() / max(base.sum(), 1) * 100:.0f}%")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    L.append("")
    open(os.path.join(OUT, "strength_summary.md"), "w").write("\n".join(L))

    adr = -np.abs(df["adr"].astype(float).to_numpy() - 2.5)
    adr = np.nan_to_num(adr, nan=-99)
    RC_dl = RC.dl
    RC.dl = lambda tickers, adjusted=False: {t: prices[t] for t in tickers if t in prices}
    P = R2.portfolio_setup(df)
    RC.dl = RC_dl
    del prices
    base_k = "今のサイト：業種3M上位40%か★"
    none_k = "絞らない（★を先・ADR順）"
    for slots in (10, 20):
        rng = np.random.default_rng(41)
        acc = {k: [] for k in V}
        for r in range(RUNS):
            drop = rng.random(len(df)) >= 0.25
            for k, kp in V.items():
                acc[k].append(metrics(P["cal"], R2.sim(P, drop & kp, adr, slots)))
            print("slots", slots, "run", r, flush=True)
        L += [f"## (2) 運用 {slots}銘柄（年率％±標準誤差／最大の落ち込み％、{RUNS}通り）", "",
              "| 方式 | " + " | ".join(p[0] for p in PERIODS) + " | 今との差 2008–19 | 今との差 2020–26 | 今との差 2021–26 | 絞らないとの差 2020–26 | 今に勝った年(2008–26) |",
              "|---|" + "---|" * (len(PERIODS) + 5)]
        rows = []
        for k in V:
            cells = []
            for pn, *_ in PERIODS:
                c = np.array([m[pn][0] for m in acc[k]]); d = np.array([m[pn][1] for m in acc[k]])
                cells.append(f"{c.mean():.1f}±{c.std(ddof=1) / np.sqrt(RUNS):.1f}／{d.mean():.0f}")
            dd = []
            for ref, pn in ((acc[base_k], "2008–19 作る"), (acc[base_k], "2020–26 確かめる"), (acc[base_k], "2021–26 テーマ期"),
                            (acc[none_k], "2020–26 確かめる")):
                x = np.array([acc[k][i][pn][0] - ref[i][pn][0] for i in range(RUNS)])
                dd.append(f"{x.mean():+.2f}±{x.std(ddof=1) / np.sqrt(RUNS):.2f}")
            wins = sum(1 for Y in range(2008, 2027) if np.mean([m[Y][0] for m in acc[k]]) > np.mean([m[Y][0] for m in acc[base_k]]))
            rows.append(f"| {k} | " + " | ".join(cells) + " | " + " | ".join(dd) + f" | {wins}/19 |")
        L += rows
        L += ["", f"単年の損益％（{slots}銘柄）", "| 方式 | " + " | ".join(str(Y) for Y in range(2008, 2027)) + " |", "|---|" + "---|" * 19]
        for k in V:
            L.append(f"| {k} | " + " | ".join(f"{np.mean([m[Y][0] for m in acc[k]]):+.0f}" for Y in range(2008, 2027)) + " |")
        L.append("")
        open(os.path.join(OUT, "strength_summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
