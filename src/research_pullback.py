"""検証：買う候補のあと、AVWAP の帯まで下がるのを待って指値で買うと、翌朝の寄りで買うより良いか。

GitHub Actions（research_pullback.yml）から実行。結果は research/pullback_summary.md・json。
- 買う候補・売り方・費用は research_avwap.py と同じ（判定4の最初の日。日本株 +25%か60営業日、米国株 Stage 3・4か180営業日、損切り−25%、費用0.2%）。
- 帯は avwap_auto.py（その日に分かっていた起点）。指値は「前の日の引けで分かる値」を毎日置き直す（先読みしない）。
- 起点の日 s：
    形A＝買う候補の日で、終値が高値の帯の上限より上。
    形B＝買う候補と「高値の帯の上抜け（終値）」が20営業日以内にそろった日（どちらが先でもよい）。
- 指値：高値の帯の上限・下限、安値の帯の上限・下限。比べるために −5・−10・−15%、21EMA、50日線（帯でない線）も同じ形で測る。
- s の翌日から W 営業日のうちに、安値が指値以下なら約定（寄りが下なら寄りの値）。指値が s の終値より下のときだけ置く。
- 約定しなかった合図は 0%（現金のまま）として数える。約定した分だけの平均だけで判断しない。
- 損切り：今（−25%）、−8%、−15%、安値の帯の下限を終値で割る、高値の帯の下限を終値で割る、直近の谷（前後5本）を終値で割る。終値で割った場合は翌日の寄りで売る。
- 約定した日の利確は数えない（その日の高値が約定の前かもしれないため）。約定した日の損切りは数える。
- 期間：2000–14年で一番良い形を選び、2015年以降で確かめる。差の幅は月ごとに束ねた再抽出（95%）。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A  # noqa: E402
import research_avwap as RA  # noqa: E402
from research_cloud import dl, monthly_states  # noqa: E402
from research_ext import vcs_series  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
START = pd.Timestamp("2000-01-01")
PER = [("全期間", 2000, 2100), ("2000–14", 2000, 2014), ("2015–19", 2015, 2019), ("2020–26", 2020, 2026), ("2023–26", 2023, 2026)]
WINS = (20, 40, 60)
WMAX = max(WINS)
LV = ["高帯上限", "高帯下限", "安帯上限", "安帯下限", "−5%", "−10%", "−15%", "21EMA", "50日線"]
ST = ["今（−25%）", "−8%", "−15%", "安帯割れ", "高帯割れ", "谷割れ"]
COST = 0.002


def pivots(h, lo, k=5):
    """前後 k 本の山・谷。その日に確定していた、直近の谷・1つ前の谷・直近の山・1つ前の山。"""
    n = len(h)
    H = pd.Series(h).rolling(2 * k + 1).max().to_numpy()
    L = pd.Series(lo).rolling(2 * k + 1).min().to_numpy()
    out = np.full((4, n), np.nan)
    l1 = l0 = h1 = h0 = np.nan
    for t in range(2 * k, n):
        m = t - k
        if lo[m] == L[t]:
            l0, l1 = l1, lo[m]
        if h[m] == H[t]:
            h0, h1 = h1, h[m]
        out[:, t] = l1, l0, h1, h0
    return out


def make_exit(o, h, lo, c, stg, is_jp, lines):
    n = len(o)
    hold = 60 if is_jp else 180
    bad = np.isin(stg, (3, 4))

    def ex(i, e, st, limit, piv):
        """i 日目に e で買ったときの売り（値段・日）。まだ持っているなら None。"""
        end = i - 1 + hold
        if end > n - 1:
            return None
        s = slice(i, end + 1)
        pct = {1: 0.92, 2: 0.85}.get(st, 0.75)
        stop = e * pct
        best = (end, 9, c[end])
        w = np.flatnonzero(lo[s] <= stop)
        if len(w):
            k = i + w[0]
            px = min(o[k], stop) if (k > i or not limit) else stop
            if k == i:
                px = stop
            best = min(best, (k, 0, px))
        if is_jp:
            tp = e * 1.25
            a = i + 1 if limit else i
            w = np.flatnonzero(h[a:end + 1] >= tp)
            if len(w):
                k = a + w[0]
                best = min(best, (k, 1, max(o[k], tp) if k > i else tp))
        else:
            w = np.flatnonzero(bad[s])
            if len(w) and i + w[0] + 1 < n:
                k = i + w[0]
                best = min(best, (k, 2, o[k + 1]))
        if st >= 3:
            ln = lines[st] if st < 5 else piv
            with np.errstate(invalid="ignore"):
                w = np.flatnonzero(c[s] < (ln[s] if st < 5 else ln))
            if len(w) and i + w[0] + 1 < n:
                k = i + w[0]
                best = min(best, (k, 3, o[k + 1]))
        k, why, px = best
        return float(px / e - 1 - COST), k + (1 if why in (2, 3) else 0)
    return ex


def run_stock(df, is_jp, idx, vixc, spy, gv):
    out = A.compute(df, is_jp, idx, vixc, spy, gv, None)
    j = out["judge"].to_numpy()
    stg = out["stage"].to_numpy()
    mok = out["mkt"].to_numpy().astype(bool)
    o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    dates = df.index
    n = len(df)
    first = (j == 4) & (np.r_[0, j[:-1]] != 4)
    if not (first & (dates >= START)).any():
        return []
    Hu, Hd, Lu, Ld = RA.avwap_feats(df)
    cs = pd.Series(c)
    ema = cs.ewm(span=21, adjust=False).mean().to_numpy()
    ma50 = cs.rolling(50).mean().to_numpy()
    tr = np.maximum(h - lo, np.maximum(np.abs(h - np.r_[np.nan, c[:-1]]), np.abs(lo - np.r_[np.nan, c[:-1]])))
    atr = pd.Series(tr).rolling(20, min_periods=10).mean().to_numpy()
    p1, p0, q1, q0 = pivots(h, lo)
    vcs = pd.Series(vcs_series(df)).rolling(10, min_periods=1).max().to_numpy()
    ms = monthly_states(df)
    mper = ms.index.to_period("M")
    mu = (ms["A_sar"] | ms["B_cloudUp"]).to_numpy()
    brk = np.zeros(n, bool)
    with np.errstate(invalid="ignore"):
        brk[1:] = (c[1:] > Hu[1:]) & (c[:-1] <= Hu[:-1])
        above = c > Hu
    ex = make_exit(o, h, lo, c, stg, is_jp, {3: Ld, 4: Hd})
    fp = np.full(n, 999)
    bp = np.full(n, 999)
    f_ = b_ = -999
    for t in range(n):
        f_ = t if first[t] else f_
        b_ = t if brk[t] else b_
        fp[t], bp[t] = t - f_, t - b_
    B = (fp < 20) & (bp < 20) & above
    formB = B & ~np.r_[False, B[:-1]] & ((fp == 0) | (bp == 0))
    formA = first & above
    rows = []
    for t in np.flatnonzero((formA | formB | first) & (dates >= START)):
        if t + 1 + WMAX + (60 if is_jp else 180) > n or not (o[t + 1] > 0):
            continue
        k = mper.searchsorted(dates[t].to_period("M")) - (0 if dates[t + 1].to_period("M") != dates[t].to_period("M") else 1)
        r = {"d": str(dates[t].date()), "y": dates[t].year, "s": bool(first[t]), "A": bool(formA[t]), "B": bool(formB[t]),
             "mu": bool(mu[k]) if 0 <= k < len(mu) else False, "vcs": float(vcs[t]), "up": float(c[t] / c[t - 1] - 1),
             "hl": bool(p1[t] > p0[t]), "hh": bool(q1[t] > q0[t]), "ei": dates[t + 1], "e0": o[t + 1]}
        r["open"] = [ex(t + 1, o[t + 1], s, False, p1[t]) for s in range(len(ST))]
        fills = []
        base = c[t]
        peak = np.maximum.accumulate(np.r_[c[t], h[t + 1:t + WMAX + 1]])   # peak[x]＝s から x 日目までの最高値
        for li in range(len(LV)):
            got = None
            for i in range(t + 1, t + WMAX + 1):
                y = i - 1
                lv = (Hu[y], Hd[y], Lu[y], Ld[y], base * .95, base * .90, base * .85, ema[y], ma50[y])[li]
                if not (lv == lv) or lv >= base or lv <= 0:
                    continue
                if lo[i] <= lv:
                    e = min(o[i], lv)
                    piv = p1[y] if p1[y] < e else np.nan
                    got = {"w": i - t, "e": float(e), "i": dates[i], "ok": bool(mok[y] and stg[y] == 2),
                           "run": float((peak[y - t] - Hu[y]) / atr[y]) if atr[y] > 0 and Hu[y] == Hu[y] else np.nan,
                           "x": [ex(i, e, s, True, piv) for s in range(len(ST))]}
                    break
            fills.append(got)
        r["f"] = fills
        rows.append(r)
    return rows


def ci(diff, mon, rng, B=1000):
    """月ごとに束ねた再抽出の95%幅。"""
    u, inv = np.unique(mon, return_inverse=True)
    s = np.bincount(inv, diff)
    m = np.bincount(inv).astype(float)
    p = rng.integers(0, len(u), (B, len(u)))
    x = s[p].sum(1) / m[p].sum(1)
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def arr(rows, li, st, W, cond=None):
    """各合図の損益（約定なしは0）・約定したか・持った日数。"""
    ret = np.zeros(len(rows))
    fil = np.zeros(len(rows), bool)
    for a, r in enumerate(rows):
        g = r["f"][li]
        if g and g["w"] <= W and (cond is None or cond(g)) and g["x"][st] is not None:
            ret[a], fil[a] = g["x"][st][0], True
    return ret, fil


def tables(mkt, rows, L, J):
    rng = np.random.default_rng(5)
    yr = np.array([r["y"] for r in rows])
    mon = np.array([r["d"][:7] for r in rows])
    op = np.array([[x[0] for x in r["open"]] for r in rows])
    A_ = np.array([r["A"] for r in rows])
    B_ = np.array([r["B"] for r in rows])
    mu = np.array([r["mu"] for r in rows])
    vc = np.array([r["vcs"] for r in rows])
    hl = np.array([r["hl"] for r in rows])
    hh = np.array([r["hh"] for r in rows])
    S = np.array([r["s"] for r in rows])
    J[mkt] = {}

    def pc(x):
        return f"{100 * x:+.1f}"

    def cell(ret, fil, base, m):
        if m.sum() < 30 or fil[m].sum() < 20:
            return "—"
        d = ret[m] - base[m]
        a, b = ci(d, mon[m], rng)
        return (f"約定{100 * fil[m].mean():.0f}%・約定分{pc(ret[m][fil[m]].mean())}・全合図{pc(ret[m].mean())}"
                f"（寄り{pc(base[m].mean())}、差{pc(d.mean())}［{pc(a)}〜{pc(b)}］）")
    L += [f"## {mkt}", "", f"買う候補 {S.sum()}回、形A {A_.sum()}回、形B {B_.sum()}回", ""]
    for fn, F in (("形A", A_), ("形B", B_)):
        for W in (40,):
            L += [f"### {fn}：指値の場所ごと（{W}営業日待つ・損切りは今のまま）", "", "| 指値 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
            for li, ln in enumerate(LV):
                ret, fil = arr(rows, li, 0, W)
                L.append(f"| {ln} | " + " | ".join(cell(ret, fil, op[:, 0], F & (yr >= a) & (yr <= b)) for _, a, b in PER) + " |")
            L.append("")
        # 約定した合図・しなかった合図を、それぞれ翌朝に買っていたら
        L += [f"### {fn}：約定した合図としなかった合図を、翌朝の寄りで買っていた場合（40営業日）", "", "| 指値 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
        for li, ln in enumerate(LV):
            _, fil = arr(rows, li, 0, 40)
            cs = []
            for _, a, b in PER:
                m = F & (yr >= a) & (yr <= b)
                x, y = op[m & fil, 0], op[m & ~fil, 0]
                cs.append(f"下がった {pc(x.mean())}（{len(x)}）／下がらず {pc(y.mean())}（{len(y)}）" if len(x) > 20 and len(y) > 20 else "—")
            L.append(f"| {ln} | " + " | ".join(cs) + " |")
        L.append("")
    # 案の条件を足した形
    conds = [("条件なし", np.ones(len(rows), bool)), ("月足が上向き", mu), ("月足＋VCS70以上", mu & (vc >= 70)), ("月足＋VCS80以上", mu & (vc >= 80)),
             ("月足＋安値切り上げ", mu & hl), ("月足＋高値も安値も切り上げ", mu & hl & hh), ("月足＋VCS70＋安値切り上げ", mu & (vc >= 70) & hl)]
    L += ["### 形B に案の条件を足す（40営業日・損切りは今のまま）", "", "| 条件 | 買い方 | " + " | ".join(p[0] for p in PER) + " |", "|---|---|" + "---|" * len(PER)]
    for cn, C in conds:
        L.append(f"| {cn} | 翌朝の寄り | " + " | ".join((lambda m: f"{pc(op[m, 0].mean())}（{m.sum()}）" if m.sum() >= 20 else f"—（{m.sum()}）")(B_ & C & (yr >= a) & (yr <= b)) for _, a, b in PER) + " |")
        for li in range(4):
            ret, fil = arr(rows, li, 0, 40)
            L.append(f"| {cn} | {LV[li]} | " + " | ".join(cell(ret, fil, op[:, 0], B_ & C & (yr >= a) & (yr <= b)) for _, a, b in PER) + " |")
    L.append("")
    L += ["### 買う候補すべて：条件ごとの翌朝の寄り", "", "| 条件 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
    for cn, C in conds + [("月足が上向きでない", ~mu), ("安値切り上げ", hl), ("安値切り上げでない", ~hl), ("高値も安値も切り上げ", hl & hh)]:
        L.append(f"| {cn} | " + " | ".join((lambda m: f"{pc(op[m, 0].mean())}（{m.sum()}）" if m.sum() >= 20 else "—")(S & C & (yr >= a) & (yr <= b)) for _, a, b in PER) + " |")
    L.append("")
    # 損切り
    L += ["### 損切りの位置（形B、40営業日。約定した分の平均と、全合図の平均）", "", "| 買い方 | 損切り | " + " | ".join(p[0] for p in PER) + " |", "|---|---|" + "---|" * len(PER)]
    for li in [-1, 0, 1, 2, 3]:
        for st, sn in enumerate(ST):
            if li < 0:
                ret, fil = op[:, st], np.ones(len(rows), bool)
            else:
                ret, fil = arr(rows, li, st, 40)
            cs = []
            for _, a, b in PER:
                m = B_ & (yr >= a) & (yr <= b)
                cs.append(f"{pc(ret[m & fil].mean())}（勝{100 * (ret[m & fil] > 0).mean():.0f}%）／{pc(ret[m].mean())}" if (m & fil).sum() > 20 else "—")
            L.append(f"| {'翌朝の寄り' if li < 0 else LV[li]} | {sn} | " + " | ".join(cs) + " |")
    L.append("")
    # 2000–14 で選び、後で確かめる
    tr = B_ & (yr <= 2014)
    cand = []
    gates = [("なし", None), ("地合い○・Stage 2", lambda g: g["ok"]), ("一度 帯から2ATR以上離れた", lambda g: g["run"] >= 2), ("一度 帯から4ATR以上離れた", lambda g: g["run"] >= 4)]
    for li in range(4):
        for W in WINS:
            for st in range(len(ST)):
                for gn, g in gates:
                    ret, fil = arr(rows, li, st, W, g)
                    cand.append((ret[tr].mean(), li, W, st, gn, ret, fil))
    cand.sort(key=lambda x: -x[0])
    L += [f"### 2000–14年で全合図の平均が良かった上位5つ（{len(cand)}通りから、形B）を、後の期間で見る", "", "| 指値・日数・損切り・条件 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
    for _, li, W, st, gn, ret, fil in cand[:5]:
        L.append(f"| {LV[li]}・{W}日・{ST[st]}・{gn} | " + " | ".join(cell(ret, fil, op[:, 0], B_ & (yr >= a) & (yr <= b)) for _, a, b in PER) + " |")
    cand.sort(key=lambda x: -(x[5][tr & x[6]].mean() if (tr & x[6]).sum() >= 100 else -9))
    L += ["", "約定した分の平均で選んだ上位5つ（約定100回以上）", "", "| 指値・日数・損切り・条件 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
    for _, li, W, st, gn, ret, fil in cand[:5]:
        L.append(f"| {LV[li]}・{W}日・{ST[st]}・{gn} | " + " | ".join(cell(ret, fil, op[:, 0], B_ & (yr >= a) & (yr <= b)) for _, a, b in PER) + " |")
    L.append("")
    # 分け買い（1合図の資金を分ける。約定しない分は現金）
    h0, _ = arr(rows, 0, 0, 40)
    h1, _ = arr(rows, 1, 0, 40)
    l0, _ = arr(rows, 2, 0, 40)
    l1, _ = arr(rows, 3, 0, 40)
    mix = [("寄り 10割", op[:, 0]), ("寄り5割＋高帯上限5割", .5 * op[:, 0] + .5 * h0), ("寄り5割＋高帯下限5割", .5 * op[:, 0] + .5 * h1),
           ("4つの線に4分の1ずつ", (h0 + h1 + l0 + l1) / 4), ("高帯上限・下限に半分ずつ", (h0 + h1) / 2)]
    L += ["### 分け買い（形B、1合図の資金あたり。平均／悪いほう5%の平均）", "", "| 買い方 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
    for nme, x in mix:
        cs = []
        for _, a, b in PER:
            v = np.sort(x[B_ & (yr >= a) & (yr <= b)])
            cs.append(f"{pc(v.mean())}／{pc(v[:max(1, len(v) // 20)].mean())}" if len(v) > 40 else "—")
        L.append(f"| {nme} | " + " | ".join(cs) + " |")
    L.append("")


def portfolio(mkt, rows, closes, L, runs=20, slots=10):
    """10銘柄の運用。指値は、枠を取り置く形（待つ間は現金）と、先着の形（約定した順。取り置かないので甘め）。"""
    cal = pd.DatetimeIndex(sorted(set(d for s in closes.values() for d in s.index if d >= START)))
    pos = {d: i for i, d in enumerate(cal)}
    cl = {t: s.reindex(cal, method="ffill").to_numpy(float) for t, s in closes.items()}
    n = len(cal)

    def orders(sel, li, W):
        """(置く日, 約定日か None, 取り消す日, 売る日, 損益, 買値, 銘柄, 上げ%)"""
        o = []
        for a, r in enumerate(rows):
            if not sel(r):
                o.append(None)
                continue
            p = pos[r["ei"]]
            cx = cl[r["tic"]]
            if li is None:
                x = r["open"][0]
                o.append((p, p, p, x, r["e0"], r["tic"], r["up"]))
            else:
                g = r["f"][li]
                ok = g is not None and g["w"] <= W
                o.append((p, pos[g["i"]] if ok else None, min(n - 1, p + W - 1), g["x"][0] if ok else None, g["e"] if ok else None, r["tic"], r["up"]))
            del cx
        return o
    xdate = {}
    for a, r in enumerate(rows):
        xdate[a] = r["xcal"]

    def sim(od, key, keep, reserve):
        by = {}
        for a, x in enumerate(od):
            if x is None or not keep[a]:
                continue
            d = x[0] if reserve else x[1]
            if d is not None:
                by.setdefault(d, []).append(a)
        cash, held, wait = 1.0, [], []
        cv = np.empty(n)
        for d in range(n):
            nh = []
            for a, sz, xi in held:
                if xi <= d:
                    cash += sz * (1 + od[a][3][0])
                else:
                    nh.append((a, sz, xi))
            held = nh
            val = cash + sum(sz * (cl[od[a][5]][d] / od[a][4] if cl[od[a][5]][d] == cl[od[a][5]][d] else 1) for a, sz, _ in held)
            if reserve:
                nw = []
                for a in wait:
                    if od[a][1] == d:
                        sz = min(val / slots, cash)
                        if sz > 0:
                            cash -= sz
                            held.append((a, sz, xdate[a][key]))
                    elif od[a][2] > d:
                        nw.append(a)
                wait = nw
            have = {od[a][5] for a, *_ in held} | {od[a][5] for a in wait}
            for a in sorted(by.get(d, []), key=lambda a: -od[a][6]):
                if len(held) + len(wait) >= slots:
                    break
                if od[a][5] in have:
                    continue
                if not reserve or od[a][1] == d:
                    sz = min(val / slots, cash)
                    if sz <= 0:
                        break
                    cash -= sz
                    held.append((a, sz, xdate[a][key]))
                else:
                    wait.append(a)
                have.add(od[a][5])
            cv[d] = val
        return cv
    y = cal.year.to_numpy()

    def met(cv):
        o = []
        for _, a, b in PER:
            m = (y >= a) & (y <= b)
            v = cv[m]
            yrs = (cal[m][-1] - cal[m][0]).days / 365.25
            o.append((((v[-1] / v[0]) ** (1 / yrs) - 1) * 100, float((v / np.maximum.accumulate(v) - 1).min()) * 100))
        return o
    sels = [("買う候補すべて", lambda r: r["s"]), ("買う候補＋月足上向き", lambda r: r["s"] and r["mu"]), ("形B", lambda r: r["B"]), ("形B＋月足上向き", lambda r: r["B"] and r["mu"])]
    V = []
    for sn, sel in sels:
        V.append((sn + "：翌朝の寄り", orders(sel, None, 0), "o", False))
        for li in ((0, 1) if not sn.startswith("形B＋") else (0, 1, 2, 3)):
            od = orders(sel, li, 40)
            V.append((f"{sn}：{LV[li]}（枠を取り置く）", od, li, True))
            V.append((f"{sn}：{LV[li]}（先着・甘め）", od, li, False))
    rng = np.random.default_rng(11)
    acc = {v[0]: [] for v in V}
    for _ in range(runs):
        keep = rng.random(len(rows)) >= .25
        for nme, od, key, rs in V:
            acc[nme].append(met(sim(od, key, keep, rs)))
    L += [f"### {mkt}：10銘柄の運用（年率±標準誤差／最大の落ち込み、％。合図の25%を抜いた{runs}通り）", "", "| 形 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
    for nme, *_ in V:
        z = np.array(acc[nme])
        L.append(f"| {nme} | " + " | ".join(f"{z[:, k, 0].mean():.1f}±{z[:, k, 0].std(ddof=1) / runs ** .5:.1f}／{z[:, k, 1].mean():.0f}" for k in range(len(PER))) + " |")
    L.append("")


def main():
    L = ["# AVWAP の帯まで待って指値で買う形の検証（自動生成）", "", (__doc__ or "").split("\n", 2)[2], ""]
    J = {}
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
        if os.environ.get("LIMIT"):
            tick = tick[:int(os.environ["LIMIT"])]
        prices = dl(tick)
        print(mkt, "universe", len(tick), "downloaded", len(prices), flush=True)
        rows, closes, fail = [], {}, 0
        for q, (t, df) in enumerate(prices.items()):
            try:
                rs = run_stock(df, is_jp, idx, vixc, spy, gv)
            except Exception as e:  # noqa: BLE001
                fail += 1
                print("fail", t, repr(e), file=sys.stderr)
                continue
            rs = [r for r in rs if r["open"][0] is not None]
            for r in rs:
                r["tic"] = t
                r["xcal"] = {"o": df.index[r["open"][0][1]]}
                for li in range(4):
                    g = r["f"][li]
                    if g and g["x"][0] is not None:
                        r["xcal"][li] = df.index[g["x"][0][1]]
            if rs:
                closes[t] = df["close"]
            rows += rs
            if q % 100 == 0:
                print(mkt, q, len(rows), flush=True)
        print(mkt, "rows", len(rows), "fail", fail, flush=True)
        tables(mkt, rows, L, J)
        cal = pd.DatetimeIndex(sorted(set(d for s in closes.values() for d in s.index if d >= START)))
        ps = {d: i for i, d in enumerate(cal)}
        for r in rows:
            r["xcal"] = {k: ps[v] for k, v in r["xcal"].items()}
        portfolio(mkt, rows, closes, L)
        with open(os.path.join(OUT, "pullback_summary.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
