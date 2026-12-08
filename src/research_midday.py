"""検証：日本株の「前場の終わり（11:30）で判定して、後場の寄り（12:30）で買う」は、今の「引けで判定して翌朝の寄りで買う」より良いか（v91）。

データ：Yahoo の1時間足（取れるのは約2年分）＋日足（指標の計算用）。対象はサイトと同じ日本株の範囲。
前場の終わりの判定（ほかの条件は今の判定と同じ。値だけ前場のものに置き換える）
  ・高値抜け：前場の終値 > 前日までの20日高値
  ・出来高：前場の出来高 ≥ k × 50日平均（1日分）。k は前場の出来高の割合から決め、いくつかの k で頑健さも見る
  ・Stage 2：前場の終値で計算（150日線・50日線も前場の終値で置き換えた値）
  ・地合い：前日の状態（11:30 には今日の TOPIX の引けは分からないので、先読みしない）
  ・月足雲・売買代金：その日の値（変わることはまれ）
売り方・費用は検証済みの方法と同じ（−25%で損切り、+25%で利確、60日で手じまい、費用0.2%）。
前場の合図で買った日は、後場の高値・安値で損切り・利確を判定する。
比べるもの
  S0 今：引けの合図 → 翌朝の寄り
  S1 前場だけ：前場の合図 → 後場の寄り（引けだけの合図は買わない）
  S2 両方：前場の合図 → 後場の寄り、それ以外の引けの合図 → 翌朝の寄り
  S3 両方＋取り消し：S2 で、前場の合図が引けで消えたら翌朝の寄りで売る
1回ごとの損益（同じ合図の買う時刻だけ違う比較も）と、10銘柄・20銘柄の運用（★を先に・時価総額1000億未満の★なしは見送り）。
出力：research/midday_summary.md、research/midday_trades.json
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
COST = 0.002
HOLD = 60
KS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]
RUNS = 30
CAPMIN = 1000.0   # 億円


def dl(tickers, period, interval):
    out = {}
    for i in range(0, len(tickers), 60):
        chunk = tickers[i:i + 60]
        raw = None
        for _ in range(3):
            try:
                raw = yf.download(chunk, period=period, interval=interval, auto_adjust=False, actions=False,
                                  group_by="ticker", threads=True, progress=False)
                break
            except Exception as e:  # noqa: BLE001
                print("retry", e, file=sys.stderr)
                time.sleep(10)
        if raw is None:
            continue
        for t in chunk:
            try:
                d = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                continue
            d = d.rename(columns=str.lower)
            if not {"open", "high", "low", "close", "volume"} <= set(d.columns):
                continue
            d = d[["open", "high", "low", "close", "volume"]].dropna(subset=["open", "high", "low", "close"])
            d = d[d["close"] > 0]
            if len(d):
                out[t] = d
        time.sleep(1)
    return out


def sessions(h1: pd.DataFrame) -> pd.DataFrame:
    """1時間足から日ごとの 前場（始値・高値・安値・終値・出来高）と 後場（始値・高値・安値）と 1日の出来高。"""
    x = h1.copy()
    idx = x.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    idx = idx.tz_convert("Asia/Tokyo")
    x.index = idx
    x["day"] = idx.normalize().tz_localize(None)
    mins = idx.hour * 60 + idx.minute
    am = x[mins < 11 * 60 + 30]
    pm = x[mins >= 12 * 60 + 30]
    g = am.groupby("day")
    a = pd.DataFrame({"ao": g["open"].first(), "ah": g["high"].max(), "al": g["low"].min(),
                      "ac": g["close"].last(), "av": g["volume"].sum(), "an": g.size()})
    gp = pm.groupby("day")
    p = pd.DataFrame({"po": gp["open"].first(), "ph": gp["high"].max(), "pl": gp["low"].min(), "pn": gp.size()})
    tot = x.groupby("day")["volume"].sum().rename("dv")
    return a.join(p, how="inner").join(tot)


def monthly_star(df: pd.DataFrame) -> pd.Series:
    """各日の月足パラボリックの何か月目（★＝1〜3）。research_rank と同じ（その月の最終日はその月、ほかは前の月の確定値）。"""
    m = df.resample("ME").agg({"high": "max", "low": "min", "close": "last"}).dropna()
    ps, psB = A.ps_state(*(m[k].to_numpy(float) for k in ("high", "low", "close")))
    mpA = np.where(ps == 1, np.where(psB < 99, psB + 1, 0), 0)
    per = m.index.to_period("M")
    dp = df.index.to_period("M")
    nxt = np.r_[dp[1:] != dp[:-1], True]
    use = np.where(nxt, dp, dp - 1)
    pos = per.searchsorted(use)
    ok = (pos < len(per)) & (per[np.minimum(pos, len(per) - 1)] == use)
    return pd.Series(np.where(ok, mpA[np.minimum(pos, len(per) - 1)], 0), index=df.index)


def exit_from(o, h, lo, c, e, q0, n, first=None):
    """q0 の日から売りを判定（first＝買った日の後場の高値・安値。あればその日の分を先に見る）。"""
    stop, tp = e * 0.75, e * 1.25
    if first is not None:
        ph, pl, pc = first
        if pl <= stop:
            return stop, q0 - 1
        if ph >= tp:
            return tp, q0 - 1
    last = min(n - 1, q0 + HOLD - 1)
    for q in range(q0, last + 1):
        if lo[q] <= stop:
            return (min(o[q], stop) if (q > q0 or first is not None) else stop), q
        if h[q] >= tp:
            return (max(o[q], tp) if (q > q0 or first is not None) else tp), q
    return c[last], last


def run_stock(tic, df, s, idx, vixc, gv, mnow):
    out = A.compute(df, True, idx, vixc, None, gv, None)
    j = out["judge"].to_numpy()
    o, h, lo, c, v = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    n = len(df)
    d = df.index
    star = monthly_star(df).to_numpy()
    # 引けの合図（判定4の最初の日）
    goC = (j == 4)
    goCp = np.r_[False, goC[:-1]]
    # 前場の値で置き換えた条件
    s = s.reindex(d)
    ac, av = s["ac"].to_numpy(float), s["av"].to_numpy(float)
    have = ~np.isnan(ac) & ~np.isnan(s["po"].to_numpy(float))
    cs = pd.Series(c, index=d)
    hh20p = pd.Series(h, index=d).rolling(20).max().shift(1).to_numpy()
    sma50 = cs.rolling(50).mean().to_numpy()
    sma150 = cs.rolling(150).mean().to_numpy()
    sma150_20 = np.r_[np.full(20, np.nan), sma150[:-20]]
    s50m = sma50 + (ac - c) / 50.0
    s150m = sma150 + (ac - c) / 150.0
    with np.errstate(invalid="ignore", divide="ignore"):
        sl = (s150m - sma150_20) / s150m * 100.0
        s2a = (ac > s150m) & (sl > 0.5) & (s50m > s150m)
        s4a = (ac < s150m) & (sl < -0.5)
        flat = np.abs(sl) <= 0.5
        s1 = flat & (s150m < sma150_20) & ~s2a & ~s4a
        s3 = flat & (s150m > sma150_20) & ~s2a & ~s4a
        st2m = s2a | (~s1 & ~s2a & ~s3 & ~s4a & (ac > s150m))
        vol50 = pd.Series(v).rolling(50).mean().shift(1).to_numpy()   # 前日までの50日平均（前場の時点で分かる値）
        brkm = ac > hh20p
        vr = av / vol50
    mkt = out["mkt"].to_numpy().astype(bool)
    mktP = np.r_[False, mkt[:-1]]
    cld = out["mCloud"].to_numpy() != 0
    liq = np.nan_to_num(out["tv"].to_numpy(float)) >= 10.0
    base = have & mktP & st2m & cld & liq & brkm & ~goCp   # 前日すでに合図なら新しい合図ではない
    rows = []
    for t in range(1, n - 1):
        isC = goC[t] and not goCp[t]
        isM = bool(base[t]) and not np.isnan(vr[t])
        if not (isC or isM):
            continue
        mc = (mnow * c[t] / c[-1]) / 1e8 if (mnow and c[-1] > 0) else None
        r = {"tic": tic, "date": str(d[t].date()), "star": bool(1 <= star[t] <= 3), "mcap": mc,
             "C": bool(isC), "vr": None if np.isnan(vr[t]) else float(vr[t]), "M": bool(isM), "end": False}
        if isC:   # 引けの合図 → 翌朝の寄り
            e = o[t + 1]
            px, xk = exit_from(o, h, lo, c, e, t + 1, n)
            r.update(cE=float(e), cX=float(px), cR=float(px / e - 1 - COST), cXd=str(d[xk].date()), cEd=str(d[t + 1].date()),
                     cEnd=bool(xk == n - 1 and t + HOLD > n - 1))
        if have[t] and isM:   # 前場の合図 → 後場の寄り
            e = float(s["po"].iloc[t])
            px, xk = exit_from(o, h, lo, c, e, t + 1, n, first=(float(s["ph"].iloc[t]), float(s["pl"].iloc[t]), c[t]))
            r.update(mE=e, mX=float(px), mR=float(px / e - 1 - COST), mXd=str(d[max(xk, t)].date()),
                     mEnd=bool(xk == n - 1 and t + HOLD > n - 1))
            # S3：引けで合図が消えたら翌朝の寄りで売る
            if not isC:
                if s["pl"].iloc[t] <= e * 0.75:
                    px3, xd3 = e * 0.75, t
                elif s["ph"].iloc[t] >= e * 1.25:
                    px3, xd3 = e * 1.25, t
                else:
                    px3, xd3 = o[t + 1], t + 1
                r.update(m3X=float(px3), m3R=float(px3 / e - 1 - COST), m3Xd=str(d[xd3].date()))
        rows.append(r)
    return rows


# ───────────── 集計 ─────────────
def st(x):
    x = np.asarray([v for v in x if v is not None and v == v], float)
    if not len(x):
        return "0件"
    return f"{len(x)}件・平均 {x.mean()*100:+.2f}%・中央値 {np.median(x)*100:+.2f}%・勝率 {(x > 0).mean()*100:.0f}%"


def trades_for(rows, strat, k):
    """戦略ごとの売買の一覧：(買う日時の順の鍵, 銘柄, 買値の日, 売りの日, 損益, ★)。"""
    T = []
    for r in rows:
        if r["mcap"] is not None and r["mcap"] < CAPMIN and not r["star"]:
            continue
        mOK = r["M"] and r["vr"] is not None and r["vr"] >= k and "mR" in r
        if strat in ("S1", "S2", "S3") and mOK:
            if strat == "S3" and not r["C"]:
                T.append((r["date"] + "b", r["tic"], r["date"], r["m3Xd"], r["m3R"], r["star"]))
            else:
                T.append((r["date"] + "b", r["tic"], r["date"], r["mXd"], r["mR"], r["star"]))
            continue
        if r["C"] and "cR" in r and (strat == "S0" or strat in ("S2", "S3")):
            T.append((r["cEd"] + "a", r["tic"], r["cEd"], r["cXd"], r["cR"], r["star"]))
    return T


def portfolio(T, days, slots, runs=RUNS, seed=0):
    """均等に slots 銘柄。買う時点で空きがあれば買う（★を先に、同じ扱いはランダム）。1銘柄に資産の 1/slots。
    売った日の翌日から枠が空く。資産は売ったときに確定（確定ベースの曲線で最大の落ち込みを見る）。"""
    rng = np.random.default_rng(seed)
    by = {}
    for x in T:
        by.setdefault(x[0], []).append(x)
    keys = sorted(by)
    res = []
    yrs = max((pd.Timestamp(days[-1]) - pd.Timestamp(days[0])).days / 365.25, 0.5)
    for _ in range(runs):
        eq, pend, curve = 1.0, [], [1.0]
        for kk in keys:
            day = kk[:10]
            keep = []
            for p_ in sorted(pend):
                if p_[0] < day:
                    eq += p_[2] * p_[3]
                    curve.append(eq)
                else:
                    keep.append(p_)
            pend = keep
            cands = list(by[kk])
            rng.shuffle(cands)
            cands.sort(key=lambda x: not x[5])
            for x in cands:
                if len(pend) >= slots:
                    break
                if any(p_[1] == x[1] for p_ in pend):
                    continue
                pend.append((x[3], x[1], eq / slots, x[4]))
        for p_ in sorted(pend):
            eq += p_[2] * p_[3]
            curve.append(eq)
        cv = np.array(curve)
        mdd = float((cv / np.maximum.accumulate(cv) - 1).min())
        res.append((eq ** (1 / yrs) - 1, mdd, eq))
    a = np.array(res)
    return a[:, 0].mean(), a[:, 1].mean(), a[:, 2].mean()


def summarize(rows, info):
    L = ["# 検証：前場の終わりで判定して後場の寄りで買う（日本株）", "",
         f"- 期間：{info['d0']}〜{info['d1']}（Yahoo の1時間足が取れる約2年。**2年と短いので、2020年以降のような長い期間での確認ではない**）",
         f"- 対象：{info['n']}銘柄（サイトと同じ範囲。1時間足が取れた銘柄）",
         f"- 前場の出来高は1日の出来高の 中央値 {info['share_med']*100:.0f}%（平均 {info['share_mean']*100:.0f}%）。"
         f"1日の基準1.5倍に合わせると k＝{1.5*info['share_med']:.2f} 前後", ""]
    rows_ok = [r for r in rows if not (r["mcap"] is not None and r["mcap"] < CAPMIN and not r["star"])]
    L += ["## 1回ごとの損益（時価総額1000億未満の★なしは除く）", "",
          f"- 今（引けの合図→翌朝の寄り）：{st([r.get('cR') for r in rows_ok if r['C']])}"]
    L += ["", "| k（前場の出来高÷50日平均） | 前場の合図 | うち引けでも合図（同じ合図） | 同じ合図：後場の寄りで買う | 同じ合図：翌朝の寄りで買う（今） | 引けで消えた合図：持ち続ける | 引けで消えた合図：翌朝の寄りで売る |",
          "|---|---|---|---|---|---|---|"]
    for k in KS:
        m = [r for r in rows_ok if r["M"] and r["vr"] is not None and r["vr"] >= k and "mR" in r]
        both = [r for r in m if r["C"] and "cR" in r]
        fal = [r for r in m if not r["C"]]
        L.append(f"| {k} | {len(m)} | {len(both)}（{len(both)/max(len(m),1)*100:.0f}%） | {st([r['mR'] for r in both])} | "
                 f"{st([r['cR'] for r in both])} | {st([r['mR'] for r in fal])} | {st([r.get('m3R') for r in fal])} |")
    cOnly = [r for r in rows_ok if r["C"] and "cR" in r]
    L += ["", f"- 引けの合図のうち、前場の時点ではまだ合図でなかった（午後に条件がそろった）割合は k ごとに下の表の「拾えない引けの合図」"]
    L += ["", "| k | 引けの合図 | 前場でも合図 | 拾えない引けの合図 |", "|---|---|---|---|"]
    for k in KS:
        hit = [r for r in cOnly if r["M"] and r["vr"] is not None and r["vr"] >= k and "mR" in r]
        L.append(f"| {k} | {len(cOnly)} | {len(hit)}（{len(hit)/max(len(cOnly),1)*100:.0f}%） | {st([r['cR'] for r in cOnly if not (r['M'] and r['vr'] is not None and r['vr'] >= k)])} |")
    k0 = min(KS, key=lambda k: abs(k - 1.5 * info["share_med"]))
    L += ["", f"## 年ごと（k＝{k0}：1日の基準1.5倍を前場の出来高の割合で換算した値に近いもの）", "",
          "| 年 | 今（引けの合図） | 同じ合図：後場の寄り | 同じ合図：翌朝の寄り | 引けで消えた：持ち続ける | 引けで消えた：翌朝売る |", "|---|---|---|---|---|---|"]
    for y in sorted({r["date"][:4] for r in rows_ok}):
        ry = [r for r in rows_ok if r["date"][:4] == y]
        m = [r for r in ry if r["M"] and r["vr"] is not None and r["vr"] >= k0 and "mR" in r]
        both = [r for r in m if r["C"] and "cR" in r]
        fal = [r for r in m if not r["C"]]
        L.append(f"| {y} | {st([r.get('cR') for r in ry if r['C']])} | {st([r['mR'] for r in both])} | {st([r['cR'] for r in both])} | "
                 f"{st([r['mR'] for r in fal])} | {st([r.get('m3R') for r in fal])} |")
    L += ["", "## 運用（均等、★を先に、30回の平均。年率・最大の落ち込み）", "",
          "| k | 銘柄数 | S0 今 | S1 前場だけ | S2 両方 | S3 両方＋取り消し |", "|---|---|---|---|---|---|"]
    days = info["days"]
    for k in KS:
        for slots in (10, 20):
            cells = []
            for s_ in ("S0", "S1", "S2", "S3"):
                cg, md, _ = portfolio(trades_for(rows, s_, k), days, slots)
                cells.append(f"{cg*100:+.1f}%／{md*100:.0f}%")
            L.append(f"| {k} | {slots} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main():
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    uni["mcap"] = pd.to_numeric(uni.get("mcap"), errors="coerce")
    tick = {f"{c}.T": m for c, m in zip(uni["code"], uni["mcap"])}
    idx = dl(["1306.T"], "10y", "1d")["1306.T"]
    idx.index = pd.to_datetime(idx.index).tz_localize(None).normalize()
    vx = dl(["^VIX"], "10y", "1d")["^VIX"]
    vx.index = pd.to_datetime(vx.index).tz_localize(None).normalize()
    iw = dl(["IWF", "IWD"], "10y", "1d")
    for k_ in iw:
        iw[k_].index = pd.to_datetime(iw[k_].index).tz_localize(None).normalize()
    gv = A.gv_states((iw["IWF"]["close"] / iw["IWD"]["close"]).dropna())
    tl = list(tick)
    rows, shares, n_ok, d0, d1 = [], [], 0, None, None
    for i in range(0, len(tl), 300):
        part = tl[i:i + 300]
        h1 = dl(part, "730d", "60m")
        dd = dl(list(h1), "10y", "1d")
        for t in h1:
            df = dd.get(t)
            if df is None or len(df) < 400:
                continue
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            try:
                s = sessions(h1[t])
                s = s[(s["an"] >= 2) & (s["pn"] >= 1)]
                if not len(s):
                    continue
                sh = (s["av"] / s["dv"]).replace([np.inf, -np.inf], np.nan).dropna()
                shares += list(sh.sample(min(len(sh), 40), random_state=1)) if len(sh) else []
                df = df[df.index <= s.index.max()]
                rs = run_stock(t, df, s, idx, vx["close"], gv, tick[t] if tick[t] == tick[t] else None)
                rs = [r for r in rs if r["date"] >= str(s.index.min().date())]
                rows += rs
                n_ok += 1
                d0 = min(d0 or str(s.index.min().date()), str(s.index.min().date()))
                d1 = max(d1 or str(s.index.max().date()), str(s.index.max().date()))
            except Exception as e:  # noqa: BLE001
                print("fail", t, e, file=sys.stderr)
        print("progress", i + len(part), "/", len(tl), "rows", len(rows), flush=True)
    sh = np.array([x for x in shares if 0 < x <= 1])
    days = pd.bdate_range(d0, d1)
    info = {"n": n_ok, "d0": d0, "d1": d1, "share_med": float(np.median(sh)), "share_mean": float(sh.mean()),
            "days": [str(x.date()) for x in days]}
    with open(os.path.join(OUT, "midday_trades.json"), "w") as f:
        json.dump({"info": {k: v for k, v in info.items() if k != "days"}, "rows": rows}, f)
    with open(os.path.join(OUT, "midday_summary.md"), "w", encoding="utf-8") as f:
        f.write(summarize(rows, info))
    print(open(os.path.join(OUT, "midday_summary.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
