"""徹底検証：日本株の「見込み」（同じ判定の中の並び順）の計算式は本当に良いか。いろいろな作り方と比べる。

合図（research/rank_trades.json の日本株。判定4になった最初の日、2000〜2026）を使う。どの方式も
「ある年のスコアは、その年より前のデータだけで作る」（2008年から毎年作り直す。先読みなし）。

比べる方式
- 今：区分ごとの「同じ月の平均との差」を足す（縮小 150、全期間を同じ重さ）＝サイトの見込み
- 縮小の強さ違い：50／500／2000
- 直近を重く：半減期 5年・3年（古いデータほど軽く）／直近 8年だけ
- 目的を順位に：損益ではなく「同じ月の中での順位」で作る（大当たり・大外れに引っ張られにくい）
- まとめて推定（リッジ回帰）：指標どうしの重なり（上げ%・ATR倍・出来高倍など）を二重に数えない
- 木のモデル（勾配ブースティング）：区分を決めずに指標の組み合わせも学ぶ
- 指標を絞る：過熱4つだけ（上げ%・出来高倍・ADR%・ATR倍）／月足3つだけ／RSを除く／ADR%だけ
- 減点だけ：マイナスの区分だけ使う（危ないものを後ろに回すだけ）
- 比べる相手：上げ%順（前のやり方）、ランダム

評価
(a) 合図1回ごと：同じ月の中で、スコアと損益の順位の相関（IC）。年ごとの平均と t 値
(b) 運用：10銘柄・20銘柄、同じ日の候補を買う順だけ変える（★が先、時価総額1000億未満で★なしは見送り＝サイトと同じ）。
    25%をランダムに外して 40 通り。すべての方式で同じ外し方を使う（差がぶれにくい）
(c) 選び方の公正さ：方式は 2008–2019 年（作る期間）で選び、2020–2026 年（確かめる期間）で当たっているか確かめる

出力：research/rank2_summary.md、research/rank2_models.json（足し算の方式を全期間で作った区分の値）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cloud as RC  # noqa: E402
import research_rank as RK  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
TEST0 = 2008
RUNS = int(os.environ.get("RUNS", "40"))
FEATS = RK.FEATS
HOT = ["上げ%", "出来高倍", "ADR%", "ATR倍"]
MON = ["パラボリック", "雲の上抜け", "雲の向き"]


# ───────────── スコアの作り方 ─────────────
def fit_add(tr, feats, shrink=150.0, w=None, target="yd"):
    w = np.ones(len(tr)) if w is None else w
    model = {}
    for f in feats:
        g = pd.DataFrame({"b": tr["b_" + f].to_numpy(), "s": tr[target].to_numpy() * w, "w": w}).groupby("b")[["s", "w"]].sum()
        model[f] = {b: float(r["s"] / (r["w"] + shrink)) for b, r in g.iterrows()}
    return model


def score_add(te, model, neg_only=False):
    s = np.zeros(len(te))
    for f, mp in model.items():
        v = te["b_" + f].map(mp).fillna(0.0).to_numpy()
        s += np.minimum(v, 0) if neg_only else v
    return s


def onehot(df, cols=None):
    X = pd.get_dummies(pd.DataFrame({f: df["b_" + f].astype(str) for f in FEATS}), prefix=FEATS, prefix_sep="=").astype(float)
    if cols is not None:
        X = X.reindex(columns=cols, fill_value=0.0)
    return X


def fit_ridge(tr, alpha):
    X = onehot(tr)
    y = tr["yd"].to_numpy()
    A = X.to_numpy()
    beta = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ y)
    return X.columns, beta


NUM = ["wst", "mpA", "mpB", "cpos", "crun", "up", "vol", "rs", "adr", "atrx"]


def fit_gbm(tr):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_depth=3, min_samples_leaf=300,
                                      l2_regularization=1.0, random_state=0)
    cols = [c for c in NUM if tr[c].astype(float).nunique() >= 2]  # 全部が空・同じ値の指標は使わない（2008年の RS など）
    m.fit(tr[cols].astype(float).to_numpy(), tr["yd"].to_numpy())
    return m, cols


METHODS = {
    "今（縮小150・全特徴）": dict(kind="add"),
    "縮小50": dict(kind="add", shrink=50),
    "縮小500": dict(kind="add", shrink=500),
    "縮小2000": dict(kind="add", shrink=2000),
    "直近重視（半減期5年）": dict(kind="add", half=5),
    "直近重視（半減期3年）": dict(kind="add", half=3),
    "直近8年だけ": dict(kind="add", window=8),
    "順位で作る": dict(kind="add", target="yr"),
    "リッジ（α=300）": dict(kind="ridge", alpha=300),
    "リッジ（α=3000）": dict(kind="ridge", alpha=3000),
    "木のモデル": dict(kind="gbm"),
    "過熱4つだけ": dict(kind="add", feats=HOT),
    "月足3つだけ": dict(kind="add", feats=MON),
    "RSを除く": dict(kind="add", feats=[f for f in FEATS if f != "RS"]),
    "RSを除く・半減期5年": dict(kind="add", feats=[f for f in FEATS if f != "RS"], half=5),
    "ADR%だけ": dict(kind="add", feats=["ADR%"]),
    "減点だけ": dict(kind="add", neg=True),
}


def walk(df, cfg):
    s = np.full(len(df), np.nan)
    for Y in range(TEST0, 2027):
        te = (df["y"] == Y).to_numpy()
        if not te.any():
            continue
        lo = Y - cfg["window"] if cfg.get("window") else -1
        trm = (df["y"] < Y) & (df["y"] >= lo)
        tr = df[trm]
        dte = df[te]
        if cfg["kind"] == "add":
            w = 0.5 ** ((Y - 1 - tr["y"].to_numpy()) / cfg["half"]) if cfg.get("half") else None
            mdl = fit_add(tr, cfg.get("feats", FEATS), cfg.get("shrink", 150.0), w, cfg.get("target", "yd"))
            s[te] = score_add(dte, mdl, cfg.get("neg", False))
        elif cfg["kind"] == "ridge":
            cols, beta = fit_ridge(tr, cfg["alpha"])
            s[te] = onehot(dte, cols).to_numpy() @ beta
        else:
            m, cols = fit_gbm(tr)
            s[te] = m.predict(dte[cols].astype(float).to_numpy())
    return s


# ───────────── 評価 (a) IC ─────────────
PER = [("2008–26", 2008, 2027), ("2008–19（作る期間）", 2008, 2020), ("2020–26（確かめる期間）", 2020, 2027),
       ("2008–14", 2008, 2015), ("2015–19", 2015, 2020)]


def ic_table(df, s):
    d = df.assign(s=s).dropna(subset=["s"])
    ics = {}
    for mon, g in d.groupby("mon"):
        if len(g) >= 8 and g["s"].nunique() > 1:
            ics[mon] = g["s"].rank().corr(g["ret"].rank())
    ic = pd.Series(ics)
    yr = ic.groupby(ic.index.str[:4].astype(int)).mean()
    out = {}
    for pn, a, b in PER:
        x = ic[(ic.index.str[:4].astype(int) >= a) & (ic.index.str[:4].astype(int) < b)].dropna()
        out[pn] = (x.mean(), x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 2 else np.nan)
    return out, yr


# ───────────── 評価 (b) 運用 ─────────────
def portfolio_setup(df):
    T = df.reset_index(drop=True)
    prices = RC.dl(sorted(T["tic"].unique()))
    s0 = pd.Timestamp(f"{TEST0}-01-01")
    cal = pd.DatetimeIndex(sorted(set(d for p in prices.values() for d in p.index if d >= s0)))
    pos = {d: i for i, d in enumerate(cal)}
    cl = {k: p["close"].reindex(cal, method="ffill").to_numpy(float) for k, p in prices.items()}
    del prices
    ed = pd.to_datetime(T["ed"]); xd = pd.to_datetime(T["xd"])
    ok = (T["tic"].isin(list(cl.keys())) & ed.isin(cal) & xd.isin(cal)).to_numpy().copy()
    small = T["mcap"].apply(lambda v: v is not None and v == v and v < 1000)
    ok &= ~(small & ~T["star"].astype(bool)).to_numpy()
    by_day = {}
    ei = np.array([pos.get(d, -1) for d in ed])
    for i in np.where(ok)[0]:
        by_day.setdefault(ei[i], []).append(i)
    return dict(T=T, cal=cal, cl=cl, xi=np.array([pos.get(d, -1) for d in xd]), by_day=by_day,
                tic=T["tic"].to_numpy(), ep=T["ep"].to_numpy(), ret=T["ret"].to_numpy(), star=T["star"].astype(bool).to_numpy())


def sim(P, keep, key, slots):
    cal, cl, xi, by_day, tic, ep, ret, star = (P[k] for k in ("cal", "cl", "xi", "by_day", "tic", "ep", "ret", "star"))
    cash, held = 1.0, []
    curve = np.empty(len(cal))
    for di in range(len(cal)):
        nh = []
        for ti, sz in held:
            if xi[ti] <= di:
                cash += sz * (1 + ret[ti])
            else:
                nh.append((ti, sz))
        held = nh
        val = cash
        for ti, sz in held:
            c = cl[tic[ti]][di]
            val += sz * (c / ep[ti]) if c == c else sz
        cand = [ti for ti in by_day.get(di, []) if keep[ti]]
        if cand and len(held) < slots:
            cand.sort(key=lambda ti: (0 if star[ti] else 1, -key[ti]))
            ht = {tic[ti] for ti, _ in held}
            for ti in cand:
                if len(held) >= slots:
                    break
                if tic[ti] in ht:
                    continue
                sz = min(val / slots, cash)
                if sz <= 0:
                    break
                cash -= sz
                held.append((ti, sz))
                ht.add(tic[ti])
        curve[di] = val
    return curve


def metrics(cal, cv_all):
    out = {}
    for pn, a, b in PER:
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
    df = RK.prep(res["jp"])
    df["yr"] = df.groupby("mon")["ret"].rank(pct=True) - 0.5  # 同じ月の中での順位（−0.5〜+0.5）
    print("signals", len(df), flush=True)
    scores = {"上げ%順（前）": df["up"].astype(float).to_numpy()}
    for k, cfg in METHODS.items():
        print("walk", k, flush=True)
        scores[k] = walk(df, cfg)
    rng0 = np.random.default_rng(5)
    scores["ランダム"] = rng0.random(len(df))

    L = ["# 日本株「見込み」の計算式の徹底検証（自動生成）", "",
         f"合図 {len(df)} 回（判定4、2000〜2026）。スコアは毎年その年より前のデータだけで作る（2008年から）。", "",
         "## (a) 合図1回ごと：同じ月の中のスコアと損益の順位相関（IC、×100）と t 値", "",
         "| 方式 | " + " | ".join(p[0] for p in PER) + " | ICがプラスの年（2008–26） |",
         "|---|" + "---|" * (len(PER) + 1)]
    ICY = {}
    for k, s in scores.items():
        t, yr = ic_table(df, s)
        ICY[k] = yr
        L.append(f"| {k} | " + " | ".join(f"{v[0] * 100:+.1f}（t {v[1]:+.1f}）" for v in t.values())
                 + f" | {int((yr[yr.index >= 2008] > 0).sum())}/{int((yr.index >= 2008).sum())} |")
    L.append("")
    L.append("単年の IC（×100）")
    L.append("| 方式 | " + " | ".join(str(Y) for Y in range(2008, 2027)) + " |")
    L.append("|---|" + "---|" * 19)
    for k, yr in ICY.items():
        L.append(f"| {k} | " + " | ".join(f"{yr.get(Y, np.nan) * 100:+.0f}" for Y in range(2008, 2027)) + " |")
    L.append("")
    with open(os.path.join(OUT, "rank2_summary.md"), "w") as fh:
        fh.write("\n".join(L))

    P = portfolio_setup(df)
    keys = {k: np.nan_to_num(np.asarray(s, float), nan=-99) for k, s in scores.items()}
    for slots in (10, 20):
        rng = np.random.default_rng(11)
        acc = {k: [] for k in keys}
        for r in range(RUNS):
            keep = rng.random(len(P["T"])) >= 0.25
            for k, key in keys.items():
                acc[k].append(metrics(P["cal"], sim(P, keep, key, slots)))
            print("slots", slots, "run", r, flush=True)
        base = acc["今（縮小150・全特徴）"]
        rnd = acc["ランダム"]
        L.append(f"## (b) 運用 {slots}銘柄（年率％±標準誤差／最大の落ち込み％、{RUNS}通りの平均。同じ外し方で比べる）")
        L.append("")
        L.append("| 方式 | " + " | ".join(p[0] for p in PER) + " | 今との差 作る期間 | 今との差 確かめる期間 | ランダムとの差 全期間 | 今に勝った年 |")
        L.append("|---|" + "---|" * (len(PER) + 4))
        for k in keys:
            cells = []
            for pn, *_ in PER:
                c = np.array([m[pn][0] for m in acc[k]]); d = np.array([m[pn][1] for m in acc[k]])
                cells.append(f"{c.mean():.1f}±{c.std(ddof=1) / np.sqrt(RUNS):.1f}／{d.mean():.0f}")
            dd = []
            for ref, pn in ((base, "2008–19（作る期間）"), (base, "2020–26（確かめる期間）"), (rnd, "2008–26")):
                x = np.array([acc[k][i][pn][0] - ref[i][pn][0] for i in range(RUNS)])
                dd.append(f"{x.mean():+.2f}±{x.std(ddof=1) / np.sqrt(RUNS):.2f}")
            wins = sum(1 for Y in range(2008, 2027) if np.mean([m[Y][0] for m in acc[k]]) > np.mean([m[Y][0] for m in base]))
            L.append(f"| {k} | " + " | ".join(cells) + " | " + " | ".join(dd) + f" | {wins}/19 |")
        L.append("")
        L.append(f"単年の損益％（{slots}銘柄）")
        L.append("| 方式 | " + " | ".join(str(Y) for Y in range(2008, 2027)) + " |")
        L.append("|---|" + "---|" * 19)
        for k in keys:
            L.append(f"| {k} | " + " | ".join(f"{np.mean([m[Y][0] for m in acc[k]]):+.0f}" for Y in range(2008, 2027)) + " |")
        L.append("")
        with open(os.path.join(OUT, "rank2_summary.md"), "w") as fh:
            fh.write("\n".join(L))

    # 足し算の方式を全期間で作った区分の値（サイトで使う候補）
    models = {}
    for k, cfg in METHODS.items():
        if cfg["kind"] != "add":
            continue
        tr = df if not cfg.get("window") else df[df["y"] >= 2027 - cfg["window"]]
        w = 0.5 ** ((2026 - tr["y"].to_numpy()) / cfg["half"]) if cfg.get("half") else None
        mdl = fit_add(tr, cfg.get("feats", FEATS), cfg.get("shrink", 150.0), w, cfg.get("target", "yd"))
        models[k] = {f: {b: round(v * 100, 3) for b, v in mp.items()} for f, mp in mdl.items()}
    with open(os.path.join(OUT, "rank2_models.json"), "w") as fh:
        json.dump(models, fh, ensure_ascii=False, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
