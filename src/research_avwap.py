"""検証：AVWAP STR auto（前回高値・前回安値を起点にした AVWAP バンド）の位置・上抜けで、A1 の買う候補の成績が変わるか。

GitHub Actions（research_avwap.yml）から実行。結果は research/avwap_*.md・json に書く。
- 買う候補：A1 と同じ判定（a1calc.compute）で判定4になった最初の日。翌日の寄りで買う（research_cloud.py と同じ売り方・費用）。
  日本株：+25%の利確か60営業日、米国株：Stage 3・4（翌日の寄り）か180営業日。損切り−25%。費用0.2%。
- AVWAP：src/avwap_auto.py（TradingView の AVWAP STR auto を写したもの）。起点は「その日に分かっていた起点」（hiBar[t]・loBar[t]）。
  高値バンド＝前回高値からの AVWAP（上限＝高値・下限＝安値）、安値バンド＝前回安値からの AVWAP。
- 見る形（合図の日の終値で）：
  高値バンドの上・中・下、安値バンドの上・中・下、両方の上、
  高値バンドの上抜け（終値で上限を上に抜けた日）が直近5日・20日以内、
  2本の重なり（帯が重なっている）、接近（2本のすき間が ATR 以内）、接近したあとの上抜け。
- 運用（10銘柄）：合図の25%をランダムに抜いた40通りの平均で、見送り・優先の形を比べる。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A  # noqa: E402
import avwap_auto as AV  # noqa: E402
from research_cloud import dl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
os.makedirs(OUT, exist_ok=True)
START = pd.Timestamp("2000-01-01")
PERIODS = [("全期間", "2000-01-01", "2100-01-01"), ("2000–14", "2000-01-01", "2015-01-01"),
           ("2015–19", "2015-01-01", "2020-01-01"), ("2020–26", "2020-01-01", "2100-01-01")]


def avwap_feats(df: pd.DataFrame):
    """各日の AVWAP バンド（その日に分かっていた起点）を返す：Hu, Hd, Lu, Ld（numpy、起点が無い日は nan）。"""
    dd = df.reset_index().rename(columns={df.index.name or "index": "date"})
    res = AV.run(dd)
    v = df["volume"].to_numpy(float)
    h = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    chv = np.r_[0.0, np.cumsum(h * v)]
    clv = np.r_[0.0, np.cumsum(lo * v)]
    cv = np.r_[0.0, np.cumsum(v)]
    n = len(df)
    idx = np.arange(n)

    def band(anc):
        a = np.asarray(anc, int)
        ok = a >= 0
        a2 = np.where(ok, a, 0)
        vol = cv[idx + 1] - cv[a2]
        with np.errstate(invalid="ignore", divide="ignore"):
            up = (chv[idx + 1] - chv[a2]) / vol
            dn = (clv[idx + 1] - clv[a2]) / vol
        up[~ok | ~(vol > 0)] = np.nan
        dn[~ok | ~(vol > 0)] = np.nan
        return up, dn

    Hu, Hd = band(res.hiBar)
    Lu, Ld = band(res.loBar)

    def slope(anc, k=5):
        """v3：向き。今の起点のまま、k本前のバンドの中心と比べる（TradingView の「上向きの区間を濃く」と同じ：中心が5本前より高ければ上向き）。
        1＝上向き、0＝上向きでない、nan＝起点から k 本たっていない"""
        a = np.asarray(anc, int)
        j = idx - k
        ok = (a >= 0) & (j >= a)
        a2 = np.where(ok, a, 0)
        j2 = np.where(ok, j, 0)
        vn = cv[idx + 1] - cv[a2]
        vp = cv[j2 + 1] - cv[a2]
        with np.errstate(invalid="ignore", divide="ignore"):
            cn = ((chv[idx + 1] - chv[a2]) + (clv[idx + 1] - clv[a2])) / (2 * vn)
            cp = ((chv[j2 + 1] - chv[a2]) + (clv[j2 + 1] - clv[a2])) / (2 * vp)
        out = np.where(cn > cp, 1.0, 0.0)
        out[~ok | ~(vp > 0)] = np.nan
        return out
    avwap_feats.slopes = (slope(res.hiBar), slope(res.loBar))
    return Hu, Hd, Lu, Ld


def pos3(c, u, d):
    if not (u == u and d == d):
        return None
    return "上" if c > u else ("下" if c < d else "中")


def run_stock(df, is_jp, idx, vixc, spy, gv):
    out = A.compute(df, is_jp, idx, vixc, spy, gv, None)
    j = out["judge"].to_numpy()
    stg = out["stage"].to_numpy()
    o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    dates = df.index
    n = len(df)
    sig = np.where((j == 4) & (np.r_[0, j[:-1]] != 4))[0]
    sig = sig[dates[sig] >= START]
    if len(sig) == 0:
        return []
    Hu, Hd, Lu, Ld = avwap_feats(df)
    sH, sL = avwap_feats.slopes
    tr = np.maximum(h - lo, np.maximum(np.abs(h - np.r_[np.nan, c[:-1]]), np.abs(lo - np.r_[np.nan, c[:-1]])))
    atr = pd.Series(tr).rolling(20, min_periods=10).mean().to_numpy()
    # 高値バンドの上抜け（終値で上限を上に抜けた日）
    brk = np.zeros(n, bool)
    brk[1:] = (c[1:] > Hu[1:]) & (c[:-1] <= Hu[:-1])
    # v2：安値バンドの上抜け、両方の上抜け（終値が2本の上限の高い方を下から上に抜けた日）
    brkL = np.zeros(n, bool)
    brkL[1:] = (c[1:] > Lu[1:]) & (c[:-1] <= Lu[:-1])
    top = np.fmax(Hu, Lu)
    both = (c > Hu) & (c > Lu)
    brkB = np.zeros(n, bool)
    brkB[1:] = both[1:] & ~both[:-1]
    # 2本の重なり・接近（すき間が ATR 以内）、株価が2本の間（どちらの帯の外側でもない）
    gap = np.maximum.reduce([Ld - Hu, Hd - Lu, np.zeros(n)])
    over = (np.minimum(Hu, Lu) >= np.maximum(Hd, Ld))
    conv = (gap <= atr) & (c <= np.maximum(Hu, Lu)) & (c >= np.minimum(Hd, Ld))
    rows = []
    for t in sig:
        if t + 1 >= n:
            continue
        e = o[t + 1]
        if not (e > 0):
            continue
        hold = 60 if is_jp else 180
        stop, tp = e * 0.75, e * 1.25
        exit_px, xk = None, None
        last = min(n - 1, t + hold)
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
                continue
            exit_px = c[t + hold]
            xk = t + hold
        ret = float(exit_px / e - 1 - 0.002)
        hp = pos3(c[t], Hu[t], Hd[t])
        lp = pos3(c[t], Lu[t], Ld[t])
        b5 = bool(brk[max(0, t - 4):t + 1].any())
        b20 = bool(brk[max(0, t - 19):t + 1].any())
        l5 = bool(brkL[max(0, t - 4):t + 1].any())
        l20 = bool(brkL[max(0, t - 19):t + 1].any())
        bb5 = bool(brkB[max(0, t - 4):t + 1].any())
        bb20 = bool(brkB[max(0, t - 19):t + 1].any())
        bbc = False
        if bb20:
            kb = max(np.where(brkB[max(0, t - 19):t + 1])[0]) + max(0, t - 19)
            bbc = bool(conv[max(0, kb - 20):kb].any())
        # 接近したあとの上抜け：直近20日の上抜けの前の20日に接近していた
        cb = False
        if b20:
            kb = max(np.where(brk[max(0, t - 19):t + 1])[0]) + max(0, t - 19)
            cb = bool(conv[max(0, kb - 20):kb].any())
        ext = float((c[t] - Hu[t]) / atr[t]) if (Hu[t] == Hu[t] and atr[t] > 0) else None
        rows.append({"date": str(dates[t].date()), "ed": str(dates[t + 1].date()), "xd": str(dates[xk].date()),
                     "ret": ret, "ep": float(e), "up": float(c[t] / c[t - 1] - 1) if t > 0 else 0.0,
                     "hu": None if sH[t] != sH[t] else bool(sH[t]), "lu": None if sL[t] != sL[t] else bool(sL[t]),
                     "hp": hp, "lp": lp, "b5": b5, "b20": b20, "l5": l5, "l20": l20, "bb5": bb5, "bb20": bb20, "bbc": bbc, "over": bool(over[t]) if hp and lp else None,
                     "conv": bool(conv[t]) if hp and lp else None, "cb": cb, "ext": ext})
    return rows


def stats(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return {"n": 0}
    se = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
    return {"n": int(len(x)), "mean": round(float(x.mean()) * 100, 2), "med": round(float(np.median(x)) * 100, 2),
            "win": round(float((x > 0).mean()) * 100, 1), "se": round(se * 100, 2)}


def diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 30 or len(b) < 30:
        return None
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return (round(d * 100, 2), round((d - 1.96 * se) * 100, 2), round((d + 1.96 * se) * 100, 2))


GROUPS = [
    ("高値バンドの上（終値＞上限）", lambda r: r["hp"] == "上"), ("高値バンドの中", lambda r: r["hp"] == "中"),
    ("高値バンドの下", lambda r: r["hp"] == "下"),
    ("安値バンドの上", lambda r: r["lp"] == "上"), ("安値バンドの中", lambda r: r["lp"] == "中"),
    ("安値バンドの下", lambda r: r["lp"] == "下"),
    ("両方の上", lambda r: r["hp"] == "上" and r["lp"] == "上"),
    ("高値バンドの上抜け 5日以内", lambda r: r["b5"]), ("高値バンドの上抜け 20日以内", lambda r: r["b20"]),
    ("上抜け20日以内・その前に接近", lambda r: r["b20"] and r["cb"]),
    ("上抜け20日以内・接近なし", lambda r: r["b20"] and not r["cb"]),
    ("安値バンドの上抜け 5日以内", lambda r: r.get("l5")), ("安値バンドの上抜け 20日以内", lambda r: r.get("l20")),
    ("両方の上抜け 5日以内", lambda r: r.get("bb5")), ("両方の上抜け 20日以内", lambda r: r.get("bb20")),
    ("両方の上抜け20日以内・その前に接近", lambda r: r.get("bb20") and r.get("bbc")),
    ("両方の上抜け20日以内・接近なし", lambda r: r.get("bb20") and not r.get("bbc")),
    ("両方の上・21日以上前に抜けた", lambda r: r["hp"] == "上" and r["lp"] == "上" and not r.get("bb20")),
    ("向き：高値バンド上向き", lambda r: r.get("hu") is True), ("向き：高値バンド上向きでない", lambda r: r.get("hu") is False),
    ("向き：安値バンド上向き", lambda r: r.get("lu") is True), ("向き：安値バンド上向きでない", lambda r: r.get("lu") is False),
    ("向き：両方上向き", lambda r: r.get("hu") is True and r.get("lu") is True),
    ("向き：両方上向きでない", lambda r: r.get("hu") is False and r.get("lu") is False),
    ("向き：両方上向き・両方の上", lambda r: r.get("hu") is True and r.get("lu") is True and r["hp"] == "上" and r["lp"] == "上"),
    ("2本が重なっている", lambda r: r["over"] is True), ("2本が接近（すき間 ATR 以内・株価が間）", lambda r: r["conv"] is True),
    ("高値バンドの上・上限から ATR 2倍以内", lambda r: r["hp"] == "上" and r["ext"] is not None and r["ext"] <= 2),
    ("高値バンドの上・上限から ATR 2倍超", lambda r: r["hp"] == "上" and r["ext"] is not None and r["ext"] > 2),
]


def summarize(res):
    out = {}
    L = ["# AVWAP の位置・上抜けと A1 の買う候補の成績（自動生成）", "",
         "1回あたりの損益（%）。差＝その形とそれ以外の差（95%の幅）。売り方は今の A1 と同じ。", ""]
    for mkt, rows in res.items():
        df = pd.DataFrame(rows)
        out[mkt] = {}
        L.append(f"## {mkt}（買う候補 {len(df)} 回）")
        for pname, a, b in PERIODS:
            sub = df[(df["date"] >= a) & (df["date"] < b)]
            rs = sub.to_dict("records")
            L.append(f"### {pname}（{len(sub)} 回、全体 {stats(sub['ret'])}）")
            L.append("| 形 | 1回あたり | 勝率 | 回数 | 割合 | それ以外との差（95%の幅） |")
            L.append("|---|---|---|---|---|---|")
            out[mkt][pname] = {"all": stats(sub["ret"])}
            for gname, f in GROUPS:
                m = np.array([bool(f(r)) for r in rs]) if rs else np.zeros(0, bool)
                s = stats(sub.loc[m, "ret"])
                dd = diff(sub.loc[m, "ret"], sub.loc[~m, "ret"]) if len(rs) else None
                out[mkt][pname][gname] = {"s": s, "diff": dd}
                if s["n"] == 0:
                    L.append(f"| {gname} | — | — | 0 | 0% | — |")
                    continue
                ds = "—" if dd is None else f"{dd[0]:+.2f}（{dd[1]:+.2f}〜{dd[2]:+.2f}）"
                L.append(f"| {gname} | {s['mean']:+.2f}% | {s['win']}% | {s['n']} | {100 * s['n'] / len(sub):.0f}% | {ds} |")
            L.append("")
    with open(os.path.join(OUT, "avwap_summary.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "avwap_summary.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


VARIANTS = [
    ("今のまま", None, None),
    ("見送り：高値バンドの下", lambda r: r["hp"] == "下", None),
    ("見送り：高値バンドの上でない", lambda r: r["hp"] != "上", None),
    ("見送り：安値バンドの下", lambda r: r["lp"] == "下", None),
    ("優先：高値バンドの上", None, lambda r: r["hp"] == "上"),
    ("優先：両方の上", None, lambda r: r["hp"] == "上" and r["lp"] == "上"),
    ("優先：上抜け20日以内", None, lambda r: r["b20"]),
    ("優先：上抜け20日以内・その前に接近", None, lambda r: r["b20"] and r["cb"]),
    ("優先：安値バンドの上抜け20日以内", None, lambda r: r.get("l20")),
    ("優先：両方の上抜け20日以内", None, lambda r: r.get("bb20")),
    ("優先：両方の上抜け20日以内・その前に接近", None, lambda r: r.get("bb20") and r.get("bbc")),
    ("見送り：両方の上抜け5日以内", lambda r: r.get("bb5"), None),
    ("見送り：向きが両方上向きでない", lambda r: r.get("hu") is False and r.get("lu") is False, None),
    ("見送り：高値バンドが上向きでない", lambda r: r.get("hu") is False, None),
    ("優先：向きが両方上向き", None, lambda r: r.get("hu") is True and r.get("lu") is True),
]


def portfolio(res, closes, runs=40, slots=10):
    """市場ごとに10銘柄の運用。同じ日の候補は（優先の形）→ 上げ%の大きい順。25%をランダムに抜いた runs 通りの平均。"""
    L = ["# AVWAP を使った見送り・優先の運用（10銘柄）の検証（自動生成）", "",
         "市場ごとに10銘柄。合図の25%をランダムに抜いて40通りの平均。年率％（±標準誤差）／最大の落ち込み％。差は同じ抜き方どうしの比べ。", ""]
    summ = {}
    for mkt, rows in res.items():
        trades = [dict(r) for r in rows]
        cal = sorted(set(d for (m, _), s_ in closes.items() if m == mkt for d in s_.index if d >= START))
        cal = pd.DatetimeIndex(cal)
        pos_of = {d: i for i, d in enumerate(cal)}
        cl = {t: s_.reindex(cal, method="ffill").to_numpy(float) for (m, t), s_ in closes.items() if m == mkt}
        for tr in trades:
            tr["ei"] = pos_of.get(pd.Timestamp(tr["ed"]))
            tr["xi"] = pos_of.get(pd.Timestamp(tr["xd"]))
        trades = [t for t in trades if t["ei"] is not None and t["xi"] is not None]
        by_day = {}
        for i, tr in enumerate(trades):
            by_day.setdefault(tr["ei"], []).append(i)

        def sim(keep, skip, pri):
            cash, held = 1.0, []
            curve = np.empty(len(cal))
            for di in range(len(cal)):
                nh = []
                for ti, sz in held:
                    tr = trades[ti]
                    if tr["xi"] <= di:
                        cash += sz * (1 + tr["ret"])
                    else:
                        nh.append((ti, sz))
                held = nh
                val = cash
                for ti, sz in held:
                    tr = trades[ti]
                    cnow = cl[tr["tic"]][di]
                    val += sz * (cnow / tr["ep"]) if cnow == cnow else sz
                cand = [ti for ti in by_day.get(di, []) if keep[ti] and not (skip and skip(trades[ti]))]
                cand.sort(key=lambda ti: (0 if (pri and pri(trades[ti])) else 1, -trades[ti]["up"]))
                held_t = {trades[ti]["tic"] for ti, _ in held}
                for ti in cand:
                    if len(held) >= slots:
                        break
                    tr = trades[ti]
                    if tr["tic"] in held_t:
                        continue
                    sz = min(val / slots, cash)
                    if sz <= 0:
                        break
                    cash -= sz
                    held.append((ti, sz))
                    held_t.add(tr["tic"])
                curve[di] = val
            return curve

        def metrics(curve):
            o = {}
            for name, a, b in PERIODS:
                m = (cal >= a) & (cal < b)
                cv = curve[m]
                if len(cv) < 2:
                    continue
                yrs = (cal[m][-1] - cal[m][0]).days / 365.25
                o[name] = (((cv[-1] / cv[0]) ** (1 / yrs) - 1) * 100, float((cv / np.maximum.accumulate(cv) - 1).min()) * 100)
            return o

        rng = np.random.default_rng(11)
        acc = {v[0]: [] for v in VARIANTS}
        for _ in range(runs):
            keep = rng.random(len(trades)) >= 0.25
            for name, skip, pri in VARIANTS:
                acc[name].append(metrics(sim(keep, skip, pri)))
        L += [f"## {mkt}（合図 {len(trades)} 回）", "", "| 形 | " + " | ".join(p[0] for p in PERIODS) + " |", "|---|" + "---|" * len(PERIODS)]
        summ[mkt] = {}
        for name, *_ in VARIANTS:
            cells = []
            for per, *_x in PERIODS:
                c_ = np.array([m[per][0] for m in acc[name]])
                d_ = np.array([m[per][1] for m in acc[name]])
                cells.append(f"{c_.mean():.1f}±{c_.std(ddof=1) / np.sqrt(runs):.1f}／{d_.mean():.0f}")
                summ[mkt].setdefault(name, {})[per] = [round(float(c_.mean()), 2), round(float(d_.mean()), 1)]
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L += ["", "今のままとの差（年率、平均±標準誤差／落ち込みの差）："]
        for name, *_ in VARIANTS[1:]:
            parts = []
            for per, *_x in PERIODS:
                dl_ = np.array([acc[name][i][per][0] - acc["今のまま"][i][per][0] for i in range(runs)])
                dd_ = np.array([acc[name][i][per][1] - acc["今のまま"][i][per][1] for i in range(runs)])
                parts.append(f"{per} {dl_.mean():+.2f}±{dl_.std(ddof=1) / np.sqrt(runs):.2f}（{dd_.mean():+.1f}）")
            L.append(f"- {name}：" + "、".join(parts))
        L.append("")
    with open(os.path.join(OUT, "avwap_port.json"), "w") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "avwap_port.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


def main():
    res, closes = {}, {}
    vixc = dl(["^VIX"])["^VIX"]["close"]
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
        allrows = []
        for i, (t, df) in enumerate(prices.items()):
            closes[(mkt, t)] = df["close"]
            try:
                rows = run_stock(df, is_jp, idx, vixc, spy, gv)
            except Exception as e:  # noqa: BLE001
                print("fail", t, e, file=sys.stderr)
                continue
            for r in rows:
                r["tic"] = t
            allrows += rows
            if i % 100 == 0:
                print(mkt, i, len(allrows), flush=True)
        print(mkt, "trades", len(allrows), flush=True)
        res[mkt] = allrows
    with open(os.path.join(OUT, "avwap_trades.json"), "w") as f:
        json.dump(res, f)
    summarize(res)
    portfolio(res, closes)


if __name__ == "__main__":
    main()
