"""上場後はじめてのベース（IPO base）を見つける。サイト（run.py）と検証（research_ipo.py）で同じ式を使う。

考え方は O'Neil の IPO base：上場直後の上げのあと、利確で下げて落ち着く「最初のもみ合い」。oratnek さんの note（2025-05-10、CRWV の例）では、
カップのあとの取っ手（handle）の高値＝直近の高値を買いポイントにしている。その日までの足だけで決める（後から変わらない）。

- 左の高値 H：上場来の高値。次の高値更新まで LMIN 本以上たつと、そこからがベース
- 深さ：(H − ベースの安値) ÷ H。DMAX を超えたら「崩れ」（そのベースは終わり。後の値動きは見ない）
- 買いポイント：取っ手があればその高値、なければ H
    取っ手＝ベースの安値のあとの戻り高値で、①ベースの上半分にある ②つけてから3本以上たつ ③そのあとの下げもベースの上半分で止まっている
- 上抜け：終値が買いポイントを超えた最初の日
- 上場から AGE 本（約1年）を過ぎたら見ない
"""
from __future__ import annotations

import numpy as np

LMIN, DMAX, AGE, HMIN = 7, 0.50, 250, 3


def base(o, h, lo, c, v, lmin=LMIN, dmax=DMAX, age=AGE, handle=True):
    """足の配列（上場日から）→ (今の状態の辞書, 上抜けの辞書 or None)。上抜けたら、その日で終わり"""
    n = min(len(c), age)
    if n < 2:
        return {"s": "new", "n": len(c)}, None
    p, H = 0, h[0]
    st = {"s": "new", "n": len(c)}
    for t in range(1, n):
        L = t - p
        if L >= lmin:
            seg = lo[p + 1:t]                       # 前の日までのベース
            q = p + 1 + int(np.argmin(seg))
            low = lo[q]
            dep = 1 - low / H
            pv, kind = H, "h"
            mid = low + (H - low) / 2
            if handle and t - 1 > q:
                u = q + 1 + int(np.argmax(h[q + 1:t]))
                if h[u] < H and h[u] >= mid and t - u >= HMIN and lo[u:t].min() >= mid:
                    pv, kind = h[u], "k"
            if dep > dmax:
                return {"s": "broken", "n": len(c), "d": dep, "p": p, "hi": H}, None
            if c[t] > pv:
                va = np.mean(v[max(0, t - 20):t]) if t else 0
                return {"s": "out"}, {"t": t, "pv": pv, "k": kind, "len": L, "d": dep, "hi": H, "low": low, "p": p, "vr": v[t] / va if va > 0 else np.nan}
            if h[t] > H:                            # 場中だけ高値を超えて押し戻された：左の高値だけ引き上げる（ベースは続く）
                H = h[t]
            st = None
        elif h[t] > H:
            p, H = t, h[t]
    t = n                                            # 次の日にどうなれば上抜けか（今日までの足で決める）
    if len(c) >= age:
        return {"s": "old", "n": len(c)}, None
    L = t - p
    if L < lmin:
        return {"s": "new", "n": len(c), "hi": H, "len": L}, None
    q = p + 1 + int(np.argmin(lo[p + 1:t]))
    low, pv, kind = lo[q], H, "h"
    mid = low + (H - low) / 2
    if handle and t - 1 > q:
        u = q + 1 + int(np.argmax(h[q + 1:t]))
        if h[u] < H and h[u] >= mid and t - u >= HMIN and lo[u:t].min() >= mid:
            pv, kind = h[u], "k"
    if 1 - low / H > dmax:
        return {"s": "broken", "n": len(c), "d": 1 - low / H, "p": p, "hi": H}, None
    return {"s": "base", "n": len(c), "pv": pv, "k": kind, "len": L, "d": 1 - low / H, "hi": H, "low": low, "p": p, "gap": pv / c[t - 1] - 1}, None


# ───────────── サイト用：上場日の一覧と、上場まもない銘柄の足 ─────────────
def listings(mkt: str, cache: str) -> dict:
    """直近13か月に上場した銘柄 {コード: {"d": 上場日, "x": 1＝テクニカル上場など（公開価格なし）}}。data/ipo_{mkt}.json にためる。
    TradingView の公開スクリーナーは公開価格を今年の分しか返さないので、一度わかった x は変えない。"""
    import datetime as dt
    import json
    import os
    import re

    import requests
    fn = os.path.join(cache, f"ipo_{mkt}.json")
    old = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    today = dt.date.today()
    flt = [{"left": "type", "operation": "equal", "right": "stock"}, {"left": "ipo_offer_date", "operation": "egreater", "right": int(dt.datetime(today.year, today.month, today.day, tzinfo=dt.timezone.utc).timestamp()) - 400 * 86400}]
    if mkt == "jp":
        flt.append({"left": "exchange", "operation": "equal", "right": "TSE"})
    try:
        r = requests.post(f"https://scanner.tradingview.com/{'japan' if mkt == 'jp' else 'america'}/scan", timeout=60, headers={"User-Agent": "Mozilla/5.0"},
                          json={"columns": ["name", "description", "ipo_offer_date", "ipo_offer_price"], "filter": flt, "range": [0, 2000], "sort": {"sortBy": "ipo_offer_date", "sortOrder": "desc"}})
        r.raise_for_status()
        rows = [x["d"] for x in r.json().get("data", [])]
    except Exception as e:  # noqa: BLE001
        print("ipo list failed:", e)
        return old
    out = {}
    for code, name, ts, price in rows:
        d = dt.datetime.fromtimestamp(ts, dt.timezone.utc).date()
        if d > today:
            continue
        o = old.get(str(code)) or {}
        if price is not None:
            x = 0
        elif o.get("d") == str(d) and "x" in o:
            x = o["x"]
        elif d.year == today.year:
            x = 1
        else:   # 去年の上場で、まだ記録が無いとき：月の初め×持株会社らしい社名（検証と同じ決まり）
            x = int(mkt == "jp" and d.day <= 5 and bool(re.search(r"holding|\bHD\b|group|\bFG\b|financial", name or "", re.I)))
        if mkt == "us" and re.search(r"acquisition|spac\b|blank check", name or "", re.I):
            x = 1
        out[str(code)] = {"d": str(d), "x": x}
    if len(out) < 10:
        return old
    json.dump(out, open(fn, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return out


def jpx_new_seg() -> dict:
    """JPX「新規上場会社情報」から {コード: 市場区分}。東証の一覧（月1回の更新）にまだ載っていない銘柄を足すため"""
    import re

    import requests
    h = requests.get("https://www.jpx.co.jp/listing/stocks/new/index.html", timeout=40, headers={"User-Agent": "Mozilla/5.0"})
    h.encoding = "utf-8"
    out, code = {}, None
    for m in re.finditer(r"<td[^>]*>(.*?)</td>", h.text, re.S):
        t = re.sub(r"<[^>]+>|\s|&nbsp;", "", m.group(1))
        c = re.match(r"^(\d[0-9A-Z]{2}[0-9A-Z])(?![0-9A-Z])", t)
        if c and len(t) <= 8:
            code = c.group(1)
        elif code and t in ("プライム", "スタンダード", "グロース"):
            out[code], code = t, None
    return out


def hourly(tickers: list, tz: str):
    """Yahoo は上場から数週間、日足が今日の1本しか無いことがある（2026-12 の計測）。1時間足はあるので、日ごとにまとめて足を作る"""
    import pandas as pd
    import yfinance as yf
    out = {}
    if not tickers:
        return out
    raw = yf.download(tickers, period="3mo", interval="1h", auto_adjust=False, actions=False, group_by="ticker", threads=True, progress=False)
    for t in tickers:
        try:
            d = (raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw).rename(columns=str.lower).dropna(subset=["open", "high", "low", "close"])
        except KeyError:
            continue
        if not len(d):
            continue
        i = d.index.tz_convert(tz) if d.index.tz is not None else d.index
        out[t] = d.groupby(pd.DatetimeIndex(i.date)).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return out


def state(df, listed) -> dict | None:
    """サイトの1行分。df＝日足、listed＝上場日。上場1年（250本）を過ぎたら None"""
    import pandas as pd
    d0 = pd.Timestamp(listed)
    d = df[df.index >= d0]
    if not len(d):
        return None
    if (d.index[0] - d0).days > 7:   # 足の始まりが上場日と合わない（足りない）
        return {"s": "na"}
    a = [d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")]
    s, e = base(*a)
    c = a[3]
    if len(c) >= AGE:
        return None
    r3 = lambda x: round(float(x), 3)  # noqa: E731
    if e:
        return {"s": "out", "n": len(c), "ago": len(c) - 1 - e["t"], "dt": str(d.index[e["t"]].date()), "pv": round(float(e["pv"]), 2), "k": e["k"], "len": int(e["len"]), "d": r3(e["d"]),
                "x0": r3(c[e["t"]] / e["pv"] - 1), "x": r3(c[-1] / e["pv"] - 1), "lo": round(float(e["low"]), 2)}
    o = {"s": s["s"], "n": len(c)}
    if s["s"] == "base":
        o |= {"pv": round(float(s["pv"]), 2), "k": s["k"], "len": int(s["len"]), "d": r3(s["d"]), "gap": r3(s["gap"]), "lo": round(float(s["low"]), 2)}
    elif s["s"] == "broken":
        o["d"] = r3(s["d"])
    return o
