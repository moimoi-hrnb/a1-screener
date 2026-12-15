"""v145 検証：信用残（J-Quants で過去10年、JPX の実際の数字＝株探と同じ）の「良いサイン・悪いサイン」を決める。
margin3 より厳しく：
  ・比べ方：同じ日・同じ売買代金の大きさ（5段階）の銘柄の中央値との差（小型株・大型株の差を消す）
  ・t 値：週ごとの差を1点とし、期間の重なり（20日後＝4週、60日後＝12週）を Newey-West で補正
  ・3つの期間（2016–19／2020–22／2023–26）で別々に
  ・A1 の合図（日本株）でも、同じ月の合図の平均との差を期間別に
採用のきまり（サイトの色）：
  全銘柄の60日後（または20日後）で3期間とも同じ向き・補正後の |t| ≥ 2、かつ A1 の合図でも3期間とも同じ向き（30回以上ある期間）
  → 悪い＝赤、良い＝緑。どれかが欠ければ色なし（監視用）
(3) 運用（10・20銘柄、30通り）：採用した良いサインを先に・悪いサインを後回しにすると良くなるか
出力：research/margin4_eval.md、docs/data/margin_rules.json（サイトが読む。毎月作り直し）"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cloud as RC  # noqa: E402
import research_rank2 as R2  # noqa: E402
from research_margin3 import load  # noqa: E402

ROOT = R2.ROOT
OUT = R2.OUT
RUNS = int(os.environ.get("RUNS", "30"))
PERS = [("2016–19", "2016", "2020"), ("2020–22", "2020", "2023"), ("2023–26", "2023", "2027")]
ALLP = ("2016–26", "2016", "2027")

# サイトと同じ定義（docs/index.html の MGR と一致させる）。行＝信用残の段のどの行に背景を付けるか
RULES = [
    # key, 名前, 行, 説明
    ("sh3", "売残がとても重い（出来高の3日分以上）", "s", "売残÷20日平均出来高 ≥ 3"),
    ("sh1", "売残が重い（出来高の1〜3日分）", "s", "1 ≤ 売残÷20日平均出来高 < 3"),
    ("sl", "売残がとても軽い（出来高の0.3日分未満・0は除く）", "s", "0 < 売残÷20日平均出来高 < 0.3"),
    ("su", "売残が4週で1.5倍以上に増えた", "s", "売残が4週前の1.5倍以上（売残が出来高の0.3日分以上）"),
    ("sd", "売残が4週で3割以上減った（買い戻し）", "s", "売残が4週前の0.7倍以下（4週前は出来高の0.3日分以上）"),
    ("shu", "売残が重い × 50日線の上", "s", "売残÷出来高 ≥ 1 で、終値が50日線の上"),
    ("bl", "買残が軽い（出来高の1日分未満）", "b", "0 < 買残÷20日平均出来高 < 1"),
    ("bh", "買残が重い（出来高の10日分以上）", "b", "買残÷20日平均出来高 ≥ 10"),
    ("bk", "しこり：買残が重い × 50日線の下", "b", "買残÷出来高 ≥ 5 で、終値が50日線の下"),
    ("bu", "買残が4週で1.5倍以上 × 20日で+15%以上（追いかけ買い）", "b", "買残が4週前の1.5倍以上で、20日の騰落率が+15%以上"),
    ("bd", "買残が4週で3割以上減った", "b", "買残が4週前の0.7倍以下"),
    ("bdu", "買残が4週で3割以上減った × 50日線の上（しこりがほどけた）", "b", "買残が4週前の0.7倍以下で、終値が50日線の上"),
    ("rs", "売り長（信用倍率1倍未満）", "r", "売残 > 0 で、買残÷売残 < 1"),
    ("rsu", "売り長 × 50日線の上（踏み上げ候補）", "r", "信用倍率 < 1 で、終値が50日線の上"),
    ("rh", "信用倍率10倍以上（売残 > 0）", "r", "買残÷売残 ≥ 10"),
]


def masks(X):
    sd, bd, r = X["sd"], X["bd"], X["ratio"]
    up, r20, s4, b4 = X["up"] == True, X["r20"], X["s4"], X["b4"]  # noqa: E712
    dn = X["up"] == False  # noqa: E712
    s0 = X["s"] > 0
    return {
        "sh3": sd >= 3, "sh1": (sd >= 1) & (sd < 3), "sl": s0 & (sd < 0.3),
        "su": (X["s"] >= 1.5 * s4) & (s4 > 0) & (sd >= 0.3), "sd": (X["s"] <= 0.7 * s4) & (X["s4d"] >= 0.3),
        "shu": (sd >= 1) & up,
        "bl": (X["b"] > 0) & (bd < 1), "bh": bd >= 10, "bk": (bd >= 5) & dn,
        "bu": (X["b"] >= 1.5 * b4) & (b4 > 0) & (r20 >= 0.15), "bd": (X["b"] <= 0.7 * b4) & (b4 > 0),
        "bdu": (X["b"] <= 0.7 * b4) & (b4 > 0) & up,
        "rs": s0 & (r < 1), "rsu": s0 & (r < 1) & up, "rh": s0 & (r >= 10) & np.isfinite(r),
    }


def nw_t(x, lag):
    x = np.asarray(x, float)
    n = len(x)
    if n < 10:
        return float("nan")
    e = x - x.mean()
    s = (e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        s += 2 * (1 - k / (lag + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(max(s, 1e-18) / n))


PXC = os.path.join(ROOT, "build", "pxcache", "prices.pkl.gz")


def dl_all(tickers):
    """v145：yfinance が混んでいると一部が取れず、回によって銘柄数（=結果）が変わってしまう（2026-12-15：1,831〜4,056銘柄）。
    取れた株価は Actions のキャッシュ（build/pxcache）に残し、取れなかった銘柄はキャッシュの分を使う。取り直しは小分けで35分まで"""
    import pickle
    import time
    cache = {}
    if os.path.exists(PXC):
        try:
            cache = pickle.load(gzip.open(PXC))
        except Exception as e:  # noqa: BLE001
            print("pxcache unreadable", e, flush=True)
    print("pxcache", len(cache), flush=True)
    fail = cache.pop("_fail", {})
    # 3回続けて取れない銘柄（上場廃止など）は4回に1回だけ試す（時間の節約）
    skip = {t for t in tickers if fail.get(t, 0) >= 3 and fail.get(t, 0) % 4 != 0}
    for t in skip:
        fail[t] = fail.get(t, 0) + 1
    try_ = [t for t in tickers if t not in skip]
    got = RC.dl(try_)
    t_end = time.time() + 35 * 60
    prev = -1
    for k in range(20):   # 取れなかった分は、小分け（20銘柄）にして間を空けて取り直す（35分まで）
        miss = [t for t in try_ if t not in got]
        print("prices", len(got), "missing", len(miss), flush=True)
        if not miss or time.time() > t_end or (k >= 2 and len(got) == prev):
            break   # 2回続けて1つも増えなければ、残りは上場廃止など（取れない）
        prev = len(got)
        time.sleep(30)
        for a in range(0, len(miss), 20):
            if time.time() > t_end:
                break
            got.update(RC.dl(miss[a:a + 20]))
            time.sleep(3)
    for t in try_:
        fail[t] = 0 if t in got else fail.get(t, 0) + 1
    used = 0
    for t in tickers:
        if t not in got and t in cache:
            got[t] = cache[t]
            used += 1
    print("prices final", len(got), "from cache", used, flush=True)
    for t, d in got.items():
        cache[t] = d[["open", "high", "low", "close", "volume"]].astype("float32")
    cache["_fail"] = fail
    os.makedirs(os.path.dirname(PXC), exist_ok=True)
    pickle.dump(cache, gzip.open(PXC, "wb", compresslevel=3))
    return got


def main():
    S, B = load()
    print("weeks", len(S), S.index[0].date(), S.index[-1].date(), "codes", S.shape[1], flush=True)
    codes = list(S.columns)
    prices = dl_all([f"{c}.T" for c in codes])
    C = pd.DataFrame({t[:-2]: p["close"] for t, p in prices.items() if p is not None and len(p)}).sort_index()
    V = pd.DataFrame({t[:-2]: p["volume"] for t, p in prices.items() if p is not None and len(p)}).sort_index()
    C = C[C.index >= "2015-06-01"].astype("float64")
    V = V.reindex(C.index).astype("float64")
    AV = V.rolling(20, min_periods=15).mean()
    TV = (C * V).rolling(20, min_periods=15).mean()
    MA50 = C.rolling(50, min_periods=40).mean()
    idx = C.index
    cols = [c for c in codes if c in C.columns]
    S, B = S[cols].astype(float), B[cols].astype(float)
    recs = []
    for k, d in enumerate(S.index):
        i0 = idx.searchsorted(d, side="right") - 1
        pos = i0 + 3   # 公表（申込日の2営業日後）の翌日の終値から
        if i0 < 25 or k < 4 or pos >= len(idx):
            continue
        base = C.iloc[pos]
        df = pd.DataFrame({"s": S.iloc[k], "b": B.iloc[k], "s4": S.iloc[k - 4], "b4": B.iloc[k - 4],
                           "av": AV.iloc[i0], "tv": TV.iloc[i0], "up": C.iloc[i0] > MA50.iloc[i0],
                           "r20": C.iloc[i0] / C.iloc[i0 - 20] - 1})
        df["x20"] = C.iloc[pos + 20] / base - 1 if pos + 20 < len(idx) else np.nan
        df["x60"] = C.iloc[pos + 60] / base - 1 if pos + 60 < len(idx) else np.nan
        df["s4d"] = df["s4"] / AV.iloc[max(0, idx.searchsorted(S.index[k - 4], side="right") - 1)]
        df = df.dropna(subset=["s", "b", "av", "tv"])
        df = df[(df["av"] > 0) & (df["tv"] > 0)]
        df["d"] = d
        recs.append(df.reset_index(names="c"))
    A = pd.concat(recs, ignore_index=True)
    A = A[A["b"] + A["s"] > 0].reset_index(drop=True)
    A["sd"], A["bd"] = A["s"] / A["av"], A["b"] / A["av"]
    A["ratio"] = np.where(A["s"] > 0, A["b"] / A["s"].clip(lower=1), np.inf)
    A["tq"] = A.groupby("d")["tv"].transform(lambda x: pd.qcut(x.rank(method="first"), 5, labels=False))
    for h in ("x20", "x60"):
        A.loc[~np.isfinite(A[h]), h] = np.nan
        A[h] = A[h].clip(-0.9, 3.0)
        A[h] = A[h] - A.groupby(["d", "tq"])[h].transform("median")
        lo = A.groupby("d")[h].transform(lambda x: x.quantile(0.01))
        hi = A.groupby("d")[h].transform(lambda x: x.quantile(0.99))
        A[h] = A[h].clip(lo, hi)
    A["y"] = A["d"].dt.year.astype(str)
    print("points", len(A), flush=True)
    M = masks(A)

    def uni(key, h, a, z):
        sub = (A["y"] >= a) & (A["y"] < z) & A[h].notna()
        m = M[key]
        g = pd.DataFrame({"d": A.loc[sub, "d"], "x": A.loc[sub, h], "m": m[sub].astype(bool)})
        st = g.groupby(["d", "m"])["x"].agg(["mean", "count"]).unstack()
        if True not in st["mean"].columns or False not in st["mean"].columns:
            return None
        st = st.fillna(0)
        ok = (st["count"].get(True, 0) >= 10) & (st["count"].get(False, 0) >= 10)
        dif = (st["mean"][True] - st["mean"][False])[ok] * 100
        if len(dif) < 20:
            return None
        lag = 4 if h == "x20" else 12
        return {"m": round(float(dif.mean()), 2), "t": round(nw_t(dif.to_numpy(), lag), 1), "w": round(float((dif > 0).mean()), 2),
                "n": int(m[sub].sum())}

    # (2) A1 の合図
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    sg = R2.RK.prep(res["jp"])
    sg = sg[sg["date"] >= "2017-01-20"].reset_index(drop=True)
    wk = S.index
    F = {k: np.full(len(sg), np.nan) for k in ("s", "b", "s4", "b4", "av", "r20", "s4d")}
    upv = np.full(len(sg), np.nan)
    for i, (dte, tic) in enumerate(zip(sg["date"], sg["tic"])):
        c = tic[:-2]
        if c not in S.columns or c not in C.columns:
            continue
        t = pd.Timestamp(dte)
        j = wk.searchsorted(t - pd.Timedelta(days=5), side="right") - 1   # 合図の日より前に公表済み
        p = idx.searchsorted(t, side="right") - 1
        if j < 4 or p < 25:
            continue
        ci = C.columns.get_loc(c)
        F["s"][i], F["b"][i] = S.iat[j, S.columns.get_loc(c)], B.iat[j, B.columns.get_loc(c)]
        F["s4"][i], F["b4"][i] = S.iat[j - 4, S.columns.get_loc(c)], B.iat[j - 4, B.columns.get_loc(c)]
        F["av"][i] = AV.iat[p, ci]
        F["r20"][i] = C.iat[p, ci] / C.iat[p - 20, ci] - 1
        p4 = idx.searchsorted(wk[j - 4], side="right") - 1
        F["s4d"][i] = F["s4"][i] / AV.iat[p4, ci] if AV.iat[p4, ci] > 0 else np.nan
        m50 = MA50.iat[p, ci]
        upv[i] = np.nan if m50 != m50 else float(C.iat[p, ci] > m50)
    X = pd.DataFrame(F)
    X["sd"], X["bd"] = X["s"] / X["av"], X["b"] / X["av"]
    X["ratio"] = np.where(X["s"] > 0, X["b"] / X["s"].clip(lower=1), np.inf)
    X["up"] = pd.Series(upv).map({1.0: True, 0.0: False})
    have = X["s"].notna() & X["av"].gt(0)
    MS = {k: (v.fillna(False).astype(bool) & have) for k, v in masks(X).items()}
    print("signals", len(sg), "with margin", int(have.sum()), flush=True)

    # 「とても重い」は合図の数が少ないので、A1 の合図では「重い（1日分以上）」全体で確かめる（重いほど悪い向きは全銘柄で確認済み）
    MS["sh3a"] = MS["sh1"] | MS["sh3"]

    def a1(key, a, z):
        per = (sg["date"].str[:4] >= a) & (sg["date"].str[:4] < z) & have
        mk = MS["sh3a"] if key == "sh3" else MS[key]
        m = mk & per
        o = per & ~mk
        n = int(m.sum())
        if n < 30:
            return {"n": n}
        y1, y0 = sg.loc[m, "yd"] * 100, sg.loc[o, "yd"] * 100
        # v146：同じ月の合図は動きがそろうので、標準誤差は月ごとのかたまりで計算（独立とみなすと小さく出すぎる）
        def cse(y):
            e = (y - y.mean()).groupby(sg.loc[y.index, "date"].str[:7]).sum()
            return float((e ** 2).sum()) / max(1, len(y)) ** 2
        se = np.sqrt(cse(y1) + cse(y0))
        return {"m": round(float(y1.mean() - y0.mean()), 2), "se": round(float(se), 2), "n": n}

    out, L = [], ["# 信用残の良いサイン・悪いサイン（10年・J-Quants、自動生成・毎月）", "",
                  f"データ：申込日 {S.index[0].date()}〜{S.index[-1].date()}（{len(S)}週）、{A['c'].nunique():,}銘柄、{len(A):,}点。"
                  "申込日の3営業日後の終値から測る（公表後なので先読みなし）。",
                  "全銘柄の値＝その後の騰落率 − 同じ日・同じ売買代金の大きさ（5段階）の銘柄の中央値（％）を、サインのある銘柄とない銘柄で比べた差。"
                  "t＝週を1点とし、期間の重なりを Newey-West で補正した t 値（20日後は4週、60日後は12週）。勝ち＝差がプラスだった週の割合。",
                  "A1 の合図＝合図の前に公表済みの信用残で分け、同じ月の合図の平均との差（％、60日・決済までの成績）の、サインあり − なし ± 標準誤差（同じ月の合図をひとかたまりとして計算）。",
                  "採用（色）＝全銘柄の60日後か20日後で3期間とも同じ向き・|t| ≥ 2、かつ A1 の合図で10年まとめて同じ向き・|差÷標準誤差| ≥ 2、どの期間もはっきり逆（差が標準誤差より大きく逆）ではない。", ""]
    L += ["| サイン | 全銘柄 20日後（2016–19／2020–22／2023–26） | 全銘柄 60日後（同） | A1 の合図（同） | 判定 |", "|---|---|---|---|---|"]
    for key, name, row, rule in RULES:
        u20 = [uni(key, "x20", a, z) for _, a, z in PERS]
        u60 = [uni(key, "x60", a, z) for _, a, z in PERS]
        s20 = [uni(key, "x20", ALLP[1], ALLP[2])][0]
        s60 = [uni(key, "x60", ALLP[1], ALLP[2])][0]
        aa = [a1(key, a, z) for _, a, z in PERS]
        aall = a1(key, ALLP[1], ALLP[2])

        def cons(u):
            if any(x is None for x in u):
                return 0
            sg_ = {np.sign(x["m"]) for x in u}
            return int(sg_.pop()) if len(sg_) == 1 and all(abs(x["t"]) >= 2 for x in u) else 0
        cu = cons(u60) or cons(u20)
        # A1 の合図：10年まとめて |t| ≥ 2 で、どの期間もはっきり逆向き（差が標準誤差より大きく逆）ではないこと
        av_ = [x for x in aa if "m" in x]
        ca = 0
        if "m" in aall and aall["se"] > 0 and abs(aall["m"]) / aall["se"] >= 2:
            sa = np.sign(aall["m"])
            if not any(np.sign(x["m"]) == -sa and abs(x["m"]) > x["se"] for x in av_):
                ca = int(sa)
        sign = cu if cu and cu == ca else 0
        # 参考：2020年以降だけ一貫（全銘柄の2期間で |t|≥2・同じ向き、A1 の合図も2期間同じ向き）→ 色は付けず、説明にだけ出す
        cr = 0
        if not sign:
            u2 = u60[1:]
            if all(x is not None for x in u2) and len({np.sign(x["m"]) for x in u2}) == 1 and all(abs(x["t"]) >= 2 for x in u2):
                a2 = [x for x in aa[1:] if "m" in x]
                if len(a2) == 2 and len({np.sign(x["m"]) for x in a2}) == 1 and np.sign(a2[0]["m"]) == np.sign(u2[0]["m"]):
                    cr = int(np.sign(u2[0]["m"]))
        why = ("採用（悪い）" if sign < 0 else "採用（良い）") if sign else (("2020年以降だけ" + ("悪い" if cr < 0 else "良い") + "（色なし・参考）") if cr else 
            "全銘柄で一貫しない" if not cu else "A1 の合図では一貫しない" if not ca else "全銘柄と A1 の合図で向きが逆")
        f = lambda u: "／".join("—" if x is None else f"{x['m']:+.2f}（t{x['t']:+.1f}）" for x in u)  # noqa: E731
        fa = lambda u: "／".join(f"—（{x['n']}回）" if "m" not in x else f"{x['m']:+.1f}±{x['se']:.1f}（{x['n']}）" for x in u)  # noqa: E731
        # 全期間と直近の違い
        rec = u60[-1]
        note = ""
        sig_ = (s60 and abs(s60["t"]) >= 2) or (rec and abs(rec["t"]) >= 2)
        if not sig_:
            pass
        elif s60 and rec and np.sign(s60["m"]) != np.sign(rec["m"]):
            note = "全期間と直近（2023–26）で向きが逆"
        elif s60 and rec and abs(rec["m"]) >= 2 * abs(s60["m"]) and abs(rec["t"]) >= 2:
            note = "直近（2023–26）ほど強い"
        elif s60 and rec and abs(rec["m"]) <= 0.5 * abs(s60["m"]):
            note = "直近（2023–26）は弱まっている"
        flat = [p_[0] for p_, x in zip(PERS, aa) if "m" in x and abs(x["m"]) < x["se"]]
        if sign and flat:
            note = ((note + "。") if note else "") + "A1 の合図では " + "・".join(flat) + " は差がはっきりしない"
        L.append(f"| {name} | {f(u20)} | {f(u60)} | {fa(aa)}　10年：{fa([aall])} | {why}{('・' + note) if note else ''} |")
        out.append({"k": key, "name": name, "row": row, "rule": rule, "sign": sign, "why": why, "note": note, "recent": cr, "share": round(float(MS[key].sum()) / max(1, int(have.sum())), 3),
                    "u20": u20, "u60": u60, "a1": aa, "all": {"u20": s20, "u60": s60, "a1": aall}})
    L.append("")
    L += ["## 全期間と直近の違い", ""] + [f"- {o['name']}：{o['note']}" for o in out if o["note"]] + [""]

    # (3) 運用：採用したサインで順番を変える
    pos = np.zeros(len(sg), bool)
    neg = np.zeros(len(sg), bool)
    for o in out:
        if o["sign"] > 0:
            pos |= MS[o["k"]].to_numpy()
        elif o["sign"] < 0:
            neg |= MS[o["k"]].to_numpy()
    adr = np.nan_to_num(-np.abs(sg["adr"].astype(float).to_numpy() - 2.5), nan=-99)
    allk = np.ones(len(sg), bool)
    variants = {"今のサイト（ADR% 2.5に近い順）": (adr, allk), "良いサインを先に": (adr + 100 * pos, allk),
                "悪いサインを後回し": (adr - 100 * neg, allk), "良いを先に・悪いを後回し": (adr + 100 * pos - 100 * neg, allk),
                "悪いサインを見送る": (adr, ~neg)}
    L += [f"## 運用（採用した良いサイン {int(pos.sum())}回・悪いサイン {int(neg.sum())}回 ／ 合図 {len(sg)}回）", ""]
    dl0 = RC.dl
    pr = dl_all(sorted(set(sg["tic"])))
    RC.dl = lambda tickers, adjusted=False: {t: pr[t] for t in tickers if t in pr}
    P = R2.portfolio_setup(sg)
    R2.PER = [("2017–26", 2017, 2027), ("2020–26（確かめる期間）", 2020, 2027), ("2017–19", 2017, 2020)]   # 合図は2017年から
    RC.dl = dl0
    base_k = "今のサイト（ADR% 2.5に近い順）"
    ys = list(range(2017, dt.date.today().year + 1))
    port = {}
    for slots in (10, 20):
        rng = np.random.default_rng(45)
        acc = {k: [] for k in variants}
        for _ in range(RUNS):
            drop = rng.random(len(sg)) >= 0.25
            for k, (key, kp) in variants.items():
                acc[k].append(R2.metrics(P["cal"], R2.sim(P, drop & kp, np.asarray(key, float), slots)))
        pn = "2020–26（確かめる期間）"
        L += [f"### {slots}銘柄（年率％／最大の落ち込み％、{RUNS}通り）", "", "| 方式 | 2017–26 の年ごと平均 | 2020–26 | 年ごとに今より良かった数 |", "|---|---|---|---|"]
        for k in variants:
            yr = [np.mean([m[Y][0] for m in acc[k]]) for Y in ys]
            c_ = np.mean([m[pn][0] for m in acc[k]]) if pn in acc[k][0] else float("nan")
            d_ = np.mean([m[pn][1] for m in acc[k]]) if pn in acc[k][0] else float("nan")
            wins = sum(1 for Y in ys if np.mean([m[Y][0] for m in acc[k]]) > np.mean([m[Y][0] for m in acc[base_k]]))
            L.append(f"| {k} | {np.mean(yr):+.1f} | {c_:.1f}／{d_:.0f} | {wins}/{len(ys)} |")
            port.setdefault(str(slots), {})[k] = {"yr": round(float(np.mean(yr)), 1), "p2026": round(float(c_), 1), "wins": wins, "years": len(ys)}
        L += ["", "| 方式 | " + " | ".join(str(Y) for Y in ys) + " |", "|---|" + "---|" * len(ys)]
        for k in variants:
            L.append(f"| {k} | " + " | ".join(f"{np.mean([m[Y][0] for m in acc[k]]):+.0f}" for Y in ys) + " |")
        L.append("")
    open(os.path.join(OUT, "margin4_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    js = {"asof": str(dt.date.today()), "data": f"{S.index[0].date()}〜{S.index[-1].date()}", "weeks": len(S),
          "rules": out, "port": port}
    json.dump(js, open(os.path.join(ROOT, "docs", "data", "margin_rules.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
