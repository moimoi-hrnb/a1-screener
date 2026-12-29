"""検証：「何回目」を数える期間の始め方（月足パラボリック／月足MAクラウド）で、買う候補の成績が変わるか。

GitHub Actions（research.yml）から実行。結果は research/ に書く。
- 買う候補：A1 v18/v19 と同じ判定（a1calc.compute）で判定4になった最初の日（前の日は4でない）。翌日の寄りで買う。
- 売り：日本株 +25%の利確か60営業日、米国株 Stage 3・4（翌日の寄り）か180営業日。損切り−25%。費用0.2%。
- 月足の状態は「確定した月足」で見る（月の最後の営業日はその月、それ以外は前の月）。
- 数える期間：状態が続いている月の並び。その中で何回目の買う候補か（1回目＝初動）、状態が始まってから何か月目か。
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
os.makedirs(OUT, exist_ok=True)
START = pd.Timestamp("2000-01-01")


def dl(tickers, adjusted=False, minlen=300):
    out = {}
    for i in range(0, len(tickers), 80):
        chunk = tickers[i:i + 80]
        raw = None
        for attempt in range(3):
            try:
                raw = yf.download(chunk, period="max", interval="1d", auto_adjust=adjusted, actions=False,
                                  group_by="ticker", threads=True, progress=False)
                break
            except Exception as e:  # noqa: BLE001
                print("retry", attempt, e, file=sys.stderr)
                time.sleep(10)
        if raw is None:
            continue
        for t in chunk:
            try:
                d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                continue
            d = d.rename(columns=str.lower)
            cols = ["open", "high", "low", "close", "volume"]
            if not set(cols) <= set(d.columns):
                continue
            d = d[cols].dropna(subset=["open", "high", "low", "close"])
            d = d[d["close"] > 0]
            if len(d) < minlen:
                continue
            d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
            out[t] = d
        time.sleep(2)
    return out


def monthly_states(df: pd.DataFrame) -> pd.DataFrame:
    m = df.resample("ME").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    h, l, c = m["high"].to_numpy(float), m["low"].to_numpy(float), m["close"].to_numpy(float)
    ps, _ = A.ps_state(h, l, c)
    up6 = m["high"].rolling(6).mean()
    lo6 = m["low"].rolling(6).mean()
    mid = (up6 + lo6) / 2
    st = pd.DataFrame(index=m.index)
    st["A_sar"] = ps == 1
    st["B_cloudUp"] = (mid > mid.shift(1)).fillna(False).to_numpy()
    st["C_lowStop"] = (lo6 >= lo6.shift(1)).fillna(False).to_numpy()
    st["D_green"] = (m["close"] > up6).fillna(False).to_numpy()
    return st


DEFS = ["A_sar", "B_cloudUp", "C_lowStop", "D_green"]


def run_stock(df, is_jp, idx, vixc, spy, gv):
    out = A.compute(df, is_jp, idx, vixc, spy, gv, None)
    j = out["judge"].to_numpy()
    stg = out["stage"].to_numpy()
    o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    dates = df.index
    n = len(df)
    sig = np.where((j == 4) & (np.r_[0, j[:-1]] != 4))[0]
    mst = monthly_states(df)
    mper = mst.index.to_period("M")
    # 各定義：月ごとの「期間の始まりの月の番号」と状態
    runinfo = {}
    for d in DEFS:
        s = mst[d].to_numpy()
        startpos = np.full(len(s), -1)
        cur = -1
        for k in range(len(s)):
            if s[k]:
                if cur < 0:
                    cur = k
                startpos[k] = cur
            else:
                cur = -1
        runinfo[d] = (s, startpos)
    counters = {d: {} for d in DEFS}
    rows = []
    for t in sig:
        # 数える期間と回数（2000年より前の合図も数えには入れる）
        pm = dates[t].to_period("M")
        lastday = (t + 1 >= n) or (dates[t + 1].to_period("M") != pm)
        cm = pm if lastday else pm - 1
        k = mper.searchsorted(cm)
        info = {}
        if k < len(mper) and mper[k] == cm:
            for d in DEFS:
                s, sp = runinfo[d]
                if s[k]:
                    stp = sp[k]
                    cnt = counters[d].get(stp, 0) + 1
                    counters[d][stp] = cnt
                    info[d] = (cnt, int(k - stp))
                else:
                    info[d] = None
        else:
            for d in DEFS:
                info[d] = None
        if dates[t] < START or t + 1 >= n:
            continue
        e = o[t + 1]
        if not (e > 0):
            continue
        hold = 60 if is_jp else 180
        stop = e * 0.75
        tp = e * 1.25
        exit_px = None
        last = min(n - 1, t + hold)
        xk = None
        for k in range(t + 1, last + 1):
            if lo[k] <= stop:
                exit_px = min(o[k], stop) if k > t + 1 else stop
                xk = k
                break
            if is_jp and h[k] >= tp:
                exit_px = max(o[k], tp) if k > t + 1 else tp
                xk = k
                break
            if (not is_jp) and stg[k] in (3, 4) and k + 1 < n:
                exit_px = o[k + 1]
                xk = k + 1
                break
        if exit_px is None:
            if t + hold > n - 1:
                continue  # まだ持っている
            exit_px = c[t + hold]
            xk = t + hold
        ret = float(exit_px / e - 1 - 0.002)
        rec = {"date": str(dates[t].date()), "ret": ret, "ed": str(dates[t + 1].date()), "xd": str(dates[xk].date()),
               "ep": float(e), "up": float(c[t] / c[t - 1] - 1) if t > 0 else 0.0}
        rec.update(info)
        rows.append(rec)
    return rows


def main():
    res = {}
    closes = {}
    vix = dl(["^VIX"]).get("^VIX")
    vixc = vix["close"]
    for mkt in ("jp", "us"):
        is_jp = mkt == "jp"
        uni = pd.read_csv(os.path.join(ROOT, "data", f"universe_{mkt}.csv"), dtype=str)
        if is_jp:
            uni["mcap"] = pd.to_numeric(uni.get("mcap"), errors="coerce")
            uni = uni[uni["idx"].fillna("").str.contains("TOPIX") & (uni["mcap"] >= 1.0e11)]
            idx = dl(["1306.T"])["1306.T"]
            iw = dl(["IWF", "IWD"], adjusted=True)
            gv = A.gv_states((iw["IWF"]["close"] / iw["IWD"]["close"]).dropna())
            spy = None
            tick = [f"{c}.T" for c in uni["code"]]
        else:
            uni = uni[uni["idx"].fillna("") != ""]
            idx = dl(["^GSPC"])["^GSPC"]
            spy = dl(["SPY"])["SPY"]["close"]
            gv = None
            tick = [str(c).replace(".", "-") for c in uni["code"]]
        print(mkt, "universe", len(tick), flush=True)
        prices = dl(tick)
        print(mkt, "downloaded", len(prices), flush=True)
        for t, df in prices.items():
            closes[(mkt, t)] = df["close"]
        allrows = []
        for t, df in prices.items():
            try:
                rows = run_stock(df, is_jp, idx, vixc, spy, gv)
            except Exception as e:  # noqa: BLE001
                print("fail", t, e, file=sys.stderr)
                continue
            for r in rows:
                r["tic"] = t
                r["mkt"] = mkt
            allrows += rows
        print(mkt, "trades", len(allrows), flush=True)
        res[mkt] = allrows
    with open(os.path.join(OUT, "cloud_trades.json"), "w") as f:
        json.dump(res, f)
    summarize(res)
    portfolio(res, closes)


def stats(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "mean": round(float(x.mean()) * 100, 2), "med": round(float(np.median(x)) * 100, 2),
            "win": round(float((x > 0).mean()) * 100, 1)}


def summarize(res):
    periods = [("全期間", "2000-01-01", "2100-01-01"), ("2000–14", "2000-01-01", "2015-01-01"),
               ("2015–19", "2015-01-01", "2020-01-01"), ("2020–26", "2020-01-01", "2100-01-01")]
    out = {}
    lines = ["# 数える期間の始め方の検証（自動生成）", ""]
    for mkt, rows in res.items():
        df = pd.DataFrame(rows)
        out[mkt] = {}
        lines.append(f"## {mkt}（買う候補 {len(df)} 回）")
        for pname, a, b in periods:
            sub = df[(df["date"] >= a) & (df["date"] < b)]
            lines.append(f"### {pname}（{len(sub)} 回、全体 {stats(sub['ret'])}）")
            lines.append("| 始め方 | 初動 | 2回目以降 | 始まって3か月以内 | 4か月目以降 | 期間の外 |")
            lines.append("|---|---|---|---|---|---|")
            for d in DEFS:
                v = sub[d]
                inn = v.notna()
                first = v.map(lambda z: z is not None and z == z and z[0] == 1)
                later = v.map(lambda z: z is not None and z == z and z[0] >= 2)
                early = v.map(lambda z: z is not None and z == z and z[1] <= 2)
                late = v.map(lambda z: z is not None and z == z and z[1] >= 3)
                g = {"first": stats(sub.loc[first, "ret"]), "later": stats(sub.loc[later, "ret"]),
                     "early": stats(sub.loc[early, "ret"]), "late": stats(sub.loc[late, "ret"]),
                     "out": stats(sub.loc[~inn, "ret"])}
                out[mkt].setdefault(pname, {})[d] = g

                def f(s):
                    return "—" if s["n"] == 0 else f"{s['mean']:+.2f}%（{s['n']}回・勝{s['win']}%）"
                lines.append(f"| {d} | {f(g['first'])} | {f(g['later'])} | {f(g['early'])} | {f(g['late'])} | {f(g['out'])} |")
            lines.append("")
    with open(os.path.join(OUT, "cloud_summary.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "cloud_summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))



# ───────────── 運用（10銘柄）の検証 ─────────────
def portfolio(res, closes, runs=40, slots=10, per_mkt=7):
    """合図の25%をランダムに抜いた運用を runs 通り回した平均。日米合わせて10銘柄（各市場7まで）と、米国株だけ10銘柄。
    同じ日の候補の順番：米国株（上げ%の大きい順）→ 日本株★（月足パラボリックが上向きになって3か月以内）→ 日本株。
    試す形：P＝米国株のうち「クラウドの中心が上向きになって3か月以内」を米国株の中で先に、F＝米国株で「クラウドが上向きでない」合図は見送る。
    資金は1枠＝その日の資産÷10、終値で毎日評価。為替は入れない（各市場の値動きのまま）。"""
    trades = []
    for mkt, rows in res.items():
        for r in rows:
            if "ed" not in r:
                continue
            a = r.get("A_sar")
            b = r.get("B_cloudUp")
            trades.append({"mkt": mkt, "tic": r["tic"], "ed": pd.Timestamp(r["ed"]), "xd": pd.Timestamp(r["xd"]),
                           "ret": r["ret"], "ep": r["ep"], "up": r["up"],
                           "jstar": mkt == "jp" and a is not None and a[1] <= 2,
                           "uB": b is not None, "uBe": b is not None and b[1] <= 2})
    cal = sorted(set(pd.Timestamp(d) for s_ in closes.values() for d in s_.index if d >= START))
    cal = pd.DatetimeIndex(cal)
    pos_of = {d: i for i, d in enumerate(cal)}
    cl = {k: s_.reindex(cal, method="ffill").to_numpy(float) for k, s_ in closes.items()}
    for tr in trades:
        tr["ei"] = pos_of.get(tr["ed"])
        tr["xi"] = pos_of.get(tr["xd"])
    trades = [t for t in trades if t["ei"] is not None and t["xi"] is not None]
    by_day = {}
    for i, tr in enumerate(trades):
        by_day.setdefault(tr["ei"], []).append(i)

    def prio(tr, P):
        if tr["mkt"] == "us":
            return (0 if (P and tr["uBe"]) else 1, -tr["up"])
        return (2 if tr["jstar"] else 3, 0)

    def sim(keep, P, F, us_only):
        eq = 1.0
        cash = 1.0
        held = []  # [tradeidx, size]
        curve = np.empty(len(cal))
        for di in range(len(cal)):
            # 売り（この日に売る）
            nh = []
            for ti, sz in held:
                tr = trades[ti]
                if tr["xi"] <= di:
                    cash += sz * (1 + tr["ret"])
                else:
                    nh.append((ti, sz))
            held = nh
            # 評価
            val = cash
            for ti, sz in held:
                tr = trades[ti]
                cnow = cl[(tr["mkt"], tr["tic"])][di]
                val += sz * (cnow / tr["ep"]) if cnow == cnow else sz
            eq = val
            # 買い
            cand = [ti for ti in by_day.get(di, []) if keep[ti]]
            if cand:
                if us_only:
                    cand = [ti for ti in cand if trades[ti]["mkt"] == "us"]
                if F:
                    cand = [ti for ti in cand if not (trades[ti]["mkt"] == "us" and not trades[ti]["uB"])]
                cand.sort(key=lambda ti: prio(trades[ti], P))
                held_t = {trades[ti]["tic"] for ti, _ in held}
                for ti in cand:
                    if len(held) >= slots:
                        break
                    tr = trades[ti]
                    if tr["tic"] in held_t:
                        continue
                    if not us_only and sum(1 for x, _ in held if trades[x]["mkt"] == tr["mkt"]) >= per_mkt:
                        continue
                    sz = min(eq / slots, cash)
                    if sz <= 0:
                        break
                    cash -= sz
                    held.append((ti, sz))
                    held_t.add(tr["tic"])
            curve[di] = eq
        return curve

    def metrics(curve):
        out = {}
        for name, a, b in [("全期間", "2000-01-01", "2100-01-01"), ("2000–14", "2000-01-01", "2015-01-01"),
                           ("2015–19", "2015-01-01", "2020-01-01"), ("2020–26", "2020-01-01", "2100-01-01")]:
            m = (cal >= a) & (cal < b)
            cv = curve[m]
            if len(cv) < 2:
                continue
            yrs = (cal[m][-1] - cal[m][0]).days / 365.25
            cagr = (cv[-1] / cv[0]) ** (1 / yrs) - 1
            dd = float((cv / np.maximum.accumulate(cv) - 1).min())
            out[name] = (cagr * 100, dd * 100)
        return out

    rng = np.random.default_rng(7)
    variants = [("合わせて・今のまま", False, False, False), ("合わせて・P（米国のクラウド3か月以内を先に）", True, False, False),
                ("合わせて・F（米国のクラウド下向きは見送り）", False, True, False), ("合わせて・P＋F", True, True, False),
                ("米国だけ・今のまま", False, False, True), ("米国だけ・P", True, False, True),
                ("米国だけ・F", False, True, True), ("米国だけ・P＋F", True, True, True)]
    acc = {v[0]: [] for v in variants}
    for r in range(runs):
        keep = rng.random(len(trades)) >= 0.25
        for name, P, F, uo in variants:
            acc[name].append(metrics(sim(keep, P, F, uo)))
    lines = ["# 運用（10銘柄）の検証（自動生成）", "", f"合図 {len(trades)} 回、25%をランダムに抜いて {runs} 通りの平均（±は平均のぶれ＝標準誤差）。年率％／最大の落ち込み％。", ""]
    lines.append("| 形 | 全期間 | 2000–14 | 2015–19 | 2020–26 |")
    lines.append("|---|---|---|---|---|")
    summ = {}
    for name, *_ in variants:
        cells = []
        summ[name] = {}
        for per in ["全期間", "2000–14", "2015–19", "2020–26"]:
            xs = [m[per] for m in acc[name] if per in m]
            c_ = np.array([x[0] for x in xs])
            d_ = np.array([x[1] for x in xs])
            summ[name][per] = {"cagr": round(float(c_.mean()), 2), "se": round(float(c_.std(ddof=1) / np.sqrt(len(c_))), 2),
                               "dd": round(float(d_.mean()), 1)}
            cells.append(f"{c_.mean():.1f}±{c_.std(ddof=1) / np.sqrt(len(c_)):.1f}／{d_.mean():.0f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    # 同じ抜き方での差（対になる比べ）
    lines.append("")
    lines.append("同じ抜き方どうしの差（年率、全期間・平均±標準誤差）：")
    for base, others in [("合わせて・今のまま", ["合わせて・P（米国のクラウド3か月以内を先に）", "合わせて・F（米国のクラウド下向きは見送り）", "合わせて・P＋F"]),
                         ("米国だけ・今のまま", ["米国だけ・P", "米国だけ・F", "米国だけ・P＋F"])]:
        for o in others:
            for per in ["全期間", "2000–14", "2015–19", "2020–26"]:
                dlt = np.array([acc[o][i][per][0] - acc[base][i][per][0] for i in range(runs)])
                ddd = np.array([acc[o][i][per][1] - acc[base][i][per][1] for i in range(runs)])
                lines.append(f"- {o}／{per}：年率 {dlt.mean():+.2f}±{dlt.std(ddof=1) / np.sqrt(runs):.2f}、落ち込み {ddd.mean():+.1f}")
    with open(os.path.join(OUT, "port_summary.json"), "w") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "port_summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
