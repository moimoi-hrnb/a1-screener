"""検証：同じ判定の中の並び順。いろいろな指標から「期待値」を見積もって並べると、今の「上げ%の大きい順」より良いか（2000〜2026）。

1) 合図（判定4になった最初の日）ごとに、合図の日の指標を記録：週足Stage、月足パラ（何か月目）、雲の上抜け（位置と何か月目）、
   雲の向き（何か月目）、上げ%、出来高倍、RS、ADR%、ATR倍。売り方・費用は research_cloud.py と同じ。対象はサイトと同じ範囲。
2) 指標ごとに区切り（ビン）を決め、各ビンの「同じ月に合図が出た銘柄の平均との差」の平均を出す（相場全体の良し悪しを除くため）。
   それを足し合わせたものを「総合スコア」とする（縮小推定：件数が少ないビンは0に寄せる）。
3) 先読みしないように、ある年のスコアはその年より前のデータだけで作る（2008年から毎年作り直す）。
4) 評価：(a) 同じ月の合図の中で、スコア上位1/3・中1/3・下1/3 の平均損益、(b) 10銘柄・20銘柄の運用で、
   同じ日の候補を「上げ%順（今）」「総合スコア順」「各指標だけの順」「ランダム」で買ったときの年率・最大の落ち込み。
   日本株は★を先に、時価総額1000億未満の★なしは見送り（サイトと同じ）。米国株は恐怖指数のルールなし。
出力：research/rank_summary.md、research/rank_model.json（全期間で作ったビンの値。サイトで使う）、research/rank_trades.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A  # noqa: E402
import research_cloud as RC  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
os.makedirs(OUT, exist_ok=True)
START = pd.Timestamp("2000-01-01")
TEST0 = 2008
RUNS = 30
SHRINK = 150.0


# ───────────── 1) 合図と指標 ─────────────
def monthly_feats(df: pd.DataFrame):
    m = df.resample("ME").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    h, l, c = (m[k].to_numpy(float) for k in ("high", "low", "close"))
    ps, psB = A.ps_state(h, l, c)
    up6 = pd.Series(h).rolling(6, min_periods=6).mean().to_numpy()
    lo6 = pd.Series(l).rolling(6, min_periods=6).mean().to_numpy()
    mid = (up6 + lo6) / 2
    with np.errstate(invalid="ignore"):
        bo = np.r_[0, (mid[1:] > mid[:-1]).astype(int)]
        pos = np.where(np.isnan(up6), -1, np.where(c > up6, 2, np.where(c < lo6, 0, 1)))
    bB = A.new_state(bo)
    run = np.zeros(len(pos), int)
    for k in range(len(pos)):
        run[k] = run[k - 1] + 1 if k > 0 and pos[k] == pos[k - 1] else 1
    mpA = np.where(ps == 1, np.where(psB < 99, psB + 1, 0), 0)
    mpB = np.where(bo == 1, np.where(bB < 99, bB + 1, 0), 0)
    return m.index.to_period("M"), mpA, mpB, pos, run


def run_stock(df, is_jp, idx, vixc, spy, gv):
    out = A.compute(df, is_jp, idx, vixc, spy, gv, None)
    j = out["judge"].to_numpy()
    stg = out["stage"].to_numpy()
    o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    dates = df.index
    n = len(df)
    sig = np.where((j == 4) & (np.r_[0, j[:-1]] != 4))[0]
    mper, mpA, mpB, pos, run = monthly_feats(df)
    rows = []
    for t in sig:
        if dates[t] < START or t + 1 >= n:
            continue
        pm = dates[t].to_period("M")
        lastday = (t + 1 >= n) or (dates[t + 1].to_period("M") != pm)
        cm = pm if lastday else pm - 1
        k = mper.searchsorted(cm)
        if not (k < len(mper) and mper[k] == cm):
            continue
        e = o[t + 1]
        if not (e > 0):
            continue
        hold = 60 if is_jp else 180
        stop, tp = e * 0.75, e * 1.25
        exit_px, xk = None, None
        for q in range(t + 1, min(n - 1, t + hold) + 1):
            if lo[q] <= stop:
                exit_px, xk = (min(o[q], stop) if q > t + 1 else stop), q
                break
            if is_jp and h[q] >= tp:
                exit_px, xk = (max(o[q], tp) if q > t + 1 else tp), q
                break
            if (not is_jp) and stg[q] in (3, 4) and q + 1 < n:
                exit_px, xk = o[q + 1], q + 1
                break
        if exit_px is None:
            if t + hold > n - 1:
                continue
            exit_px, xk = c[t + hold], t + hold
        r = out.iloc[t]
        f = lambda v: None if v is None or not (v == v) else float(v)  # noqa: E731
        rows.append({"date": str(dates[t].date()), "ed": str(dates[t + 1].date()), "xd": str(dates[xk].date()),
                     "ep": float(e), "ret": float(exit_px / e - 1 - 0.002),
                     "wst": f(r["wStage"]), "mpA": int(mpA[k]), "mpB": int(mpB[k]), "cpos": int(pos[k]), "crun": int(run[k]),
                     "up": f(r["up"]), "vol": f(r["vol"]), "rs": f(r["rs"]), "adr": f(r["adr"]), "atrx": f(r["atrx"]),
                     "close": float(c[t])})
    return rows


def build():
    vixc = RC.dl(["^VIX"])["^VIX"]["close"]
    res = {}
    for mkt in ("jp", "us"):
        is_jp = mkt == "jp"
        uni = pd.read_csv(os.path.join(ROOT, "data", f"universe_{mkt}.csv"), dtype=str)
        uni["mcap"] = pd.to_numeric(uni.get("mcap"), errors="coerce")
        if is_jp:
            idx = RC.dl(["1306.T"])["1306.T"]
            iw = RC.dl(["IWF", "IWD"], adjusted=True)
            gv = A.gv_states((iw["IWF"]["close"] / iw["IWD"]["close"]).dropna())
            spy = None
            tmap = {f"{c}.T": r for c, r in zip(uni["code"], uni.to_dict("records"))}
        else:
            idx = RC.dl(["^GSPC"])["^GSPC"]
            spy = RC.dl(["SPY"])["SPY"]["close"]
            gv = None
            tmap = {str(c).replace(".", "-"): r for c, r in zip(uni["code"], uni.to_dict("records"))}
        prices = RC.dl(list(tmap))
        print(mkt, "downloaded", len(prices), flush=True)
        rows = []
        for k, (t, df) in enumerate(prices.items()):
            try:
                rs = run_stock(df, is_jp, idx, vixc, spy, gv)
            except Exception as e:  # noqa: BLE001
                print("fail", t, e, file=sys.stderr)
                continue
            mnow, cnow = tmap[t].get("mcap"), float(df["close"].iloc[-1])
            for r in rs:
                r["tic"] = t
                r["mcap"] = (mnow * r["close"] / cnow) / (1e8 if is_jp else 1e9) if (mnow == mnow and mnow and cnow > 0) else None
                r["star"] = 1 <= r["mpA"] <= 3
            rows += rs
            if k % 300 == 0:
                print(mkt, k, len(rows), flush=True)
        res[mkt] = rows
        with open(os.path.join(OUT, "rank_trades.json"), "w") as fh:
            json.dump(res, fh)
    return res


# ───────────── 2) ビンとスコア ─────────────
def _cut(v, edges, labels):
    if v is None or not (v == v):
        return "na"
    for e, lab in zip(edges, labels):
        if v < e:
            return lab
    return labels[-1]


def _mon(n):
    return "下" if n == 0 else "1〜3M" if n <= 3 else "4〜6M" if n <= 6 else "7〜12M" if n <= 12 else "13M〜"


BINS = {
    "週足Stage": lambda r: "na" if r["wst"] is None else f"Stage {int(r['wst'])}",
    "パラボリック": lambda r: _mon(r["mpA"]),
    "雲の上抜け": lambda r: {0: "下抜け", 1: "雲の中", -1: "na"}.get(r["cpos"]) or ("上抜け 1〜3M" if r["crun"] <= 3 else "上抜け 4〜6M" if r["crun"] <= 6 else "上抜け 7M〜"),
    "雲の向き": lambda r: _mon(r["mpB"]),
    "上げ%": lambda r: _cut(r["up"], [2, 4, 6, 10], ["〜2%", "2〜4%", "4〜6%", "6〜10%", "10%〜"]),
    "出来高倍": lambda r: _cut(r["vol"], [2, 3, 5], ["1.5〜2", "2〜3", "3〜5", "5〜"]),
    "RS": lambda r: _cut(r["rs"], [50, 70, 80, 90, 95], ["〜50", "50〜70", "70〜80", "80〜90", "90〜95", "95〜"]),
    "ADR%": lambda r: _cut(r["adr"], [2, 3, 5, 8], ["〜2", "2〜3", "3〜5", "5〜8", "8〜"]),
    "ATR倍": lambda r: _cut(r["atrx"], [2, 4, 7, 10], ["〜2", "2〜4", "4〜7", "7〜10", "10〜"]),
}
FEATS = list(BINS)


def prep(rows):
    df = pd.DataFrame(rows)
    df["y"] = df["date"].str[:4].astype(int)
    df["mon"] = df["date"].str[:7]
    rw = df["ret"].clip(-0.5, 1.0)
    df["yd"] = rw - rw.groupby(df["mon"]).transform("mean")  # 同じ月の合図の平均との差
    for f, fn in BINS.items():
        df["b_" + f] = [fn(r) for r in rows]
    return df


def fit(df):
    model = {}
    for f in FEATS:
        g = df.groupby("b_" + f)["yd"].agg(["sum", "count"])
        model[f] = {b: float(s / (c + SHRINK)) for b, (s, c) in g.iterrows()}
    return model


def score(df, model, feats=None):
    feats = feats or FEATS
    s = np.zeros(len(df))
    for f in feats:
        s += df["b_" + f].map(model[f]).fillna(0.0).to_numpy()
    return s


def walk_forward(df):
    """各年のスコアを、その年より前のデータだけで作る。"""
    sc = {"総合": np.full(len(df), np.nan)}
    for f in FEATS:
        sc[f] = np.full(len(df), np.nan)
    for Y in range(TEST0, 2027):
        tr = df[df["y"] < Y]
        te = df["y"] == Y
        if te.sum() == 0:
            continue
        mdl = fit(tr)
        sc["総合"][te.to_numpy()] = score(df[te], mdl)
        for f in FEATS:
            sc[f][te.to_numpy()] = score(df[te], mdl, [f])
    return sc


# ───────────── 3) 評価 ─────────────
PER = [("2008–26", 2008, 2027), ("2008–14", 2008, 2015), ("2015–19", 2015, 2020), ("2020–26", 2020, 2027)]


def tercile_table(df, s):
    d = df.assign(s=s).dropna(subset=["s"])
    d = d[d.groupby("mon")["s"].transform("count") >= 6]
    d["rk"] = d.groupby("mon")["s"].rank(pct=True, method="first")
    d["t"] = np.where(d["rk"] > 2 / 3, "上位1/3", np.where(d["rk"] > 1 / 3, "中1/3", "下位1/3"))
    out = {}
    for pn, a, b in PER:
        x = d[(d["y"] >= a) & (d["y"] < b)]
        out[pn] = {t: (x[x["t"] == t]["ret"].mean() * 100, int((x["t"] == t).sum())) for t in ("上位1/3", "中1/3", "下位1/3")}
    yrs = {Y: d[(d["y"] == Y) & (d["t"] == "上位1/3")]["ret"].mean() * 100 - d[(d["y"] == Y) & (d["t"] == "下位1/3")]["ret"].mean() * 100
           for Y in range(2015, 2027)}
    return out, yrs


def portfolio(mkt, df, scores):
    is_jp = mkt == "jp"
    T = df.reset_index(drop=True)
    tics = sorted(T["tic"].unique())
    prices = RC.dl(tics)
    s0 = pd.Timestamp(f"{TEST0}-01-01")
    cal = pd.DatetimeIndex(sorted(set(d for p in prices.values() for d in p.index if d >= s0)))
    pos = {d: i for i, d in enumerate(cal)}
    cl = {k: p["close"].reindex(cal, method="ffill").to_numpy(float) for k, p in prices.items()}
    del prices
    ed = pd.to_datetime(T["ed"]); xd = pd.to_datetime(T["xd"])
    ok = (T["tic"].isin(list(cl.keys())) & ed.isin(cal) & xd.isin(cal)).to_numpy().copy()
    if is_jp:  # サイトと同じ：時価総額1000億未満で★なしは見送り
        small = T["mcap"].apply(lambda v: v is not None and v == v and v < 1000)
        ok &= ~(small & ~T["star"].astype(bool)).to_numpy()
    ei = np.array([pos.get(d, -1) for d in ed]); xi = np.array([pos.get(d, -1) for d in xd])
    tic = T["tic"].to_numpy(); ep = T["ep"].to_numpy(); ret = T["ret"].to_numpy(); star = T["star"].to_numpy()
    by_day = {}
    for i in np.where(ok)[0]:
        by_day.setdefault(ei[i], []).append(i)

    def sim(keep, key, slots):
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
                cand.sort(key=lambda ti: ((0 if star[ti] else 1) if is_jp else 0, -key[ti]))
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

    def metrics(cv_all):
        out = {}
        for pn, a, b in PER:
            m = (cal.year >= a) & (cal.year < b)
            cv = cv_all[m]
            yrs = (cal[m][-1] - cal[m][0]).days / 365.25
            out[pn] = (((cv[-1] / cv[0]) ** (1 / yrs) - 1) * 100, float((cv / np.maximum.accumulate(cv) - 1).min()) * 100)
        for Y in range(2015, 2027):
            m = np.where(cal.year == Y)[0]
            if len(m) > 1:
                s = m[0] - 1 if m[0] > 0 else m[0]
                out[Y] = ((cv_all[m[-1]] / cv_all[s] - 1) * 100, 0.0)
        return out

    rng0 = np.random.default_rng(3)
    keys = {"上げ%（今）": np.nan_to_num(T["up"].astype(float).to_numpy(), nan=-99),
            "総合スコア": np.nan_to_num(scores["総合"], nan=-99)}
    for f in FEATS:
        if f != "上げ%":
            keys[f + "だけ"] = np.nan_to_num(scores[f], nan=-99)
    keys["ランダム"] = rng0.random(len(T))
    L = []
    for slots in (10, 20):
        rng = np.random.default_rng(11)
        acc = {k: [] for k in keys}
        for r in range(RUNS):
            keep = rng.random(len(T)) >= 0.25
            for k, key in keys.items():
                if slots == 20 and k not in ("上げ%（今）", "総合スコア", "ランダム"):
                    continue
                acc[k].append(metrics(sim(keep, key, slots)))
            print(mkt, slots, "run", r, flush=True)
        L.append(f"#### {slots}銘柄（年率％±標準誤差／最大の落ち込み％、{RUNS}通りの平均）")
        L.append("| 並べ方 | " + " | ".join(p[0] for p in PER) + " | 今との差（2008–26 年率） | 今との差（2020–26 年率） |")
        L.append("|---|" + "---|" * (len(PER) + 2))
        base = acc["上げ%（今）"]
        for k in keys:
            if not acc[k]:
                continue
            cells = []
            for pn, *_ in PER:
                c = np.array([m[pn][0] for m in acc[k]]); d = np.array([m[pn][1] for m in acc[k]])
                cells.append(f"{c.mean():.1f}±{c.std(ddof=1) / np.sqrt(RUNS):.1f}／{d.mean():.0f}")
            dd = []
            for pn in ("2008–26", "2020–26"):
                x = np.array([acc[k][i][pn][0] - base[i][pn][0] for i in range(RUNS)])
                dd.append(f"{x.mean():+.2f}±{x.std(ddof=1) / np.sqrt(RUNS):.2f}")
            L.append(f"| {k} | " + " | ".join(cells) + " | " + " | ".join(dd) + " |")
        L.append("")
        L.append(f"単年の損益％（{slots}銘柄）：上げ%（今）／総合スコア／ランダム")
        L.append("| 並べ方 | " + " | ".join(str(Y) for Y in range(2015, 2027)) + " |")
        L.append("|---|" + "---|" * 12)
        for k in ("上げ%（今）", "総合スコア", "ランダム"):
            L.append(f"| {k} | " + " | ".join(f"{np.mean([m[Y][0] for m in acc[k] if Y in m]):+.1f}" for Y in range(2015, 2027)) + " |")
        L.append("")
    return L


def main():
    path = os.path.join(OUT, "rank_trades.json")
    res = json.load(open(path)) if os.path.exists(path) and os.environ.get("REUSE") == "1" else build()
    L = ["# 同じ判定の中の並び順：指標から見積もった期待値で並べると良くなるか（自動生成）", "",
         "合図（判定4）ごとの損益を、指標のビンごとに「同じ月の合図の平均との差」で集計。スコアは各年より前のデータだけで作る（先読みなし）。", ""]
    model_all = {}
    for mkt in ("jp", "us"):
        rows = res[mkt]
        df = prep(rows)
        name = "日本株" if mkt == "jp" else "米国株"
        L.append(f"## {name}（合図 {len(df)} 回）")
        L.append("")
        # 指標ごとの表（全期間・前半・後半）
        L.append("### 指標ごとの「同じ月の平均との差」（％、回数）")
        for f in FEATS:
            L.append(f"#### {f}")
            L.append("| 区分 | 全期間 | 2000–14 | 2015–26 | 2020–26 |")
            L.append("|---|---|---|---|---|")
            for b in sorted(df["b_" + f].unique(), key=str):
                g = df[df["b_" + f] == b]
                cell = []
                for a, z in ((2000, 2100), (2000, 2015), (2015, 2100), (2020, 2100)):
                    x = g[(g["y"] >= a) & (g["y"] < z)]["yd"]
                    cell.append("—" if len(x) < 30 else f"{x.mean() * 100:+.1f}（{len(x)}）")
                L.append(f"| {b} | " + " | ".join(cell) + " |")
            L.append("")
        sc = walk_forward(df)
        L.append("### 同じ月の合図をスコアで3つに分けた平均損益（％、回数。先読みなし）")
        for k in ["総合"] + FEATS:
            tt, yrs = tercile_table(df, sc[k])
            L.append(f"- {k}：" + "、".join(f"{pn} 上{v['上位1/3'][0]:+.1f}／中{v['中1/3'][0]:+.1f}／下{v['下位1/3'][0]:+.1f}" for pn, v in tt.items())
                     + "。単年（上−下）：" + "、".join(f"{Y} {d:+.1f}" for Y, d in yrs.items()))
        L.append("")
        L.append("### 運用（同じ日の候補を買う順番だけを変える）")
        L += portfolio(mkt, df, sc)
        model_all[mkt] = fit(df)
        with open(os.path.join(OUT, "rank_summary.md"), "w") as fh:
            fh.write("\n".join(L))
    with open(os.path.join(OUT, "rank_model.json"), "w") as fh:
        json.dump(model_all, fh, ensure_ascii=False, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
