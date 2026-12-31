"""A1 スクリーナーの結果を作って docs/data/<market>.json に書く（GitHub Actions から実行）。

使い方：python src/run.py jp   または   python src/run.py us
株価は Yahoo Finance（yfinance）、銘柄の一覧は TradingView の公開スクリーナー（日経225・S&P500・ナスダック100）。
"""
from __future__ import annotations

import datetime as dt
import io
import re
import json
import shutil
import os
import sys
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A  # noqa: E402
import asa as ASA  # noqa: E402
import b24 as B24  # noqa: E402
import crash as CRASH  # noqa: E402
import ipo as IPO  # noqa: E402
import mompb as MPB  # noqa: E402
import vcsb as VCSB  # noqa: E402
from signals import shares_jp, signal_days, small_days, small_flags  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs", "data")
CACHE = os.path.join(ROOT, "data")
os.makedirs(DOCS, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)
JST = dt.timezone(dt.timedelta(hours=9))


# ───────────── 銘柄の一覧 ─────────────
def scanner_list(market: str, symset: str) -> list[dict]:
    body = {"columns": ["name", "description", "sector", "market_cap_basic"], "symbols": {"symbolset": [symset]},
            "range": [0, 3000], "options": {"lang": "ja"}}
    r = requests.post(f"https://scanner.tradingview.com/{market}/scan", json=body, timeout=30,
                      headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    out = []
    for x in r.json().get("data", []):
        out.append({"tv": x["s"], "code": x["d"][0], "name": x["d"][1], "sector": x["d"][2] or "", "mcap": x["d"][3]})
    return out


US_MIN_CAP = 2e9  # 米国株：S&P500・NDX100 以外は時価総額20億ドル以上（小さすぎる銘柄は外す）


def scanner_us_realestate() -> set[str]:
    """米国株の不動産（REIT・不動産開発）の銘柄コード。Momentum Pullback から外すのに使う。取れなければ空"""
    body = {"columns": ["name"], "filter": [{"left": "industry", "operation": "in_range", "right": ["Real Estate Investment Trusts", "Real Estate Development"]},
                                             {"left": "market_cap_basic", "operation": "egreater", "right": 1e9}], "range": [0, 2000]}
    try:
        r = requests.post("https://scanner.tradingview.com/america/scan", json=body, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        return {str(x["d"][0]) for x in r.json().get("data", [])}
    except Exception as e:  # noqa: BLE001
        print("real estate list failed", e, file=sys.stderr)
        return set()


def scanner_us_big(min_cap: float = US_MIN_CAP) -> list[dict]:
    """NYSE・NASDAQ・NYSE American の普通株と ADR で、時価総額が min_cap 以上のもの。"""
    body = {"columns": ["name", "description", "sector", "market_cap_basic"],
            "filter": [{"left": "exchange", "operation": "in_range", "right": ["NYSE", "NASDAQ", "AMEX"]},
                       {"left": "type", "operation": "in_range", "right": ["stock", "dr"]},
                       {"left": "typespecs", "operation": "has_none_of", "right": ["preferred"]},
                       {"left": "market_cap_basic", "operation": "egreater", "right": min_cap}],
            "range": [0, 6000], "options": {"lang": "ja"}}
    r = requests.post("https://scanner.tradingview.com/america/scan", json=body, timeout=60,
                      headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    return [{"tv": x["s"], "code": x["d"][0], "name": x["d"][1], "sector": x["d"][2] or "", "mcap": x["d"][3]}
            for x in r.json().get("data", [])]


def scanner_bars(market: str, symbols: list[str]) -> dict[str, tuple]:
    """TradingView の公開スクリーナーから、今日の始値・高値・安値・終値・出来高を取る（Yahoo に今日の足がないときの補い）。"""
    out = {}
    for i in range(0, len(symbols), 400):
        body = {"columns": ["open", "high", "low", "close", "volume"], "symbols": {"tickers": symbols[i:i + 400]},
                "range": [0, 1000]}
        try:
            r = requests.post(f"https://scanner.tradingview.com/{market}/scan", json=body, timeout=30,
                              headers={"User-Agent": "Mozilla/5.0"})
            r.raise_for_status()
            for x in r.json().get("data", []):
                o, h, lo, c, v = x["d"]
                if None not in (o, h, lo, c):
                    out[x["s"]] = (float(o), float(h), float(lo), float(c), float(v or 0))
        except Exception as e:  # noqa: BLE001
            print("scanner bars failed:", e, file=sys.stderr)
    return out


def last_session(mkt: str) -> pd.Timestamp:
    """いまの時点で引けている最後の取引日（引けから20分たったもの）。"""
    cal = calendar(mkt)
    now = pd.Timestamp.now(tz="UTC")
    sch = cal.schedule(start_date=(now - pd.Timedelta(days=12)).date(), end_date=now.date())
    done = sch[sch["market_close"] + pd.Timedelta(minutes=20) <= now]
    return done.index[-1].normalize()


def fill_today(df: pd.DataFrame, day: pd.Timestamp, bar) -> pd.DataFrame:
    if bar is None or (len(df) and df.index[-1] >= day):
        return df
    o, h, lo, c, v = bar
    add = pd.DataFrame({"open": [o], "high": [h], "low": [lo], "close": [c], "volume": [v]}, index=[day])
    return pd.concat([df, add])


def scanner_jp_all() -> list[dict]:
    """東証の普通株すべて（TradingView の公開スクリーナー）。指数の採用（TOPIX・日経225）も一緒に取る。"""
    body = {"columns": ["name", "description", "sector", "indexes", "market_cap_basic", "total_shares_outstanding"],
            "filter": [{"left": "exchange", "operation": "equal", "right": "TSE"},
                       {"left": "type", "operation": "equal", "right": "stock"},
                       {"left": "typespecs", "operation": "has", "right": ["common"]}],
            "range": [0, 6000], "options": {"lang": "ja"}}
    r = requests.post("https://scanner.tradingview.com/japan/scan", json=body, timeout=60,
                      headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    out = []
    for x in r.json().get("data", []):
        ix = {i.get("proname") for i in (x["d"][3] or [])}
        tags = [n for p, n in (("TSE:TOPIX", "TOPIX"), ("TVC:NI225", "日経225")) if p in ix]
        out.append({"tv": x["s"], "code": x["d"][0], "name": x["d"][1], "sector": x["d"][2] or "",
                    "idx": "・".join(tags), "mcap": x["d"][4], "shares": x["d"][5]})
    return out


def jpx_list() -> pd.DataFrame:
    """JPX の「東証上場銘柄一覧」から、市場区分（プライム・スタンダード・グロース）と33業種を取る。"""
    fn = os.path.join(CACHE, "jpx_list.csv")
    page = "https://www.jpx.co.jp/markets/statistics-equities/misc/01.html"
    try:
        html = requests.get(page, timeout=30, headers={"User-Agent": "Mozilla/5.0"}).text
        m = re.search(r'href="([^"]+\.xlsx?)"', html)
        url = requests.compat.urljoin(page, m.group(1))
        b = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"}).content
        df = pd.read_excel(io.BytesIO(b), dtype=str)
        df = df.rename(columns={"コード": "code", "市場・商品区分": "segraw", "33業種区分": "sec33"})
        df = df[["code", "segraw", "sec33"]]
        if len(df) < 3000:
            raise RuntimeError(f"JPXの一覧が少なすぎる: {len(df)}")
        df.to_csv(fn, index=False)
    except Exception as e:  # noqa: BLE001
        print("jpx list failed:", e, file=sys.stderr)
        if not os.path.exists(fn):
            return pd.DataFrame(columns=["code", "segraw", "sec33"])
        df = pd.read_csv(fn, dtype=str)
    df["code"] = df["code"].str.strip()
    df["seg"] = ""
    for k in ("プライム", "スタンダード", "グロース"):
        df.loc[df["segraw"].fillna("").str.startswith(k), "seg"] = k
    return df


def new_listings(rows: list[dict], seg: dict) -> list[dict]:
    """v183：上場まもない銘柄。JPX の一覧は月1回の更新で数週間載らないので、「新規上場会社情報」の市場区分で足す（業種は一覧に載るまで空欄）"""
    try:
        ns = IPO.jpx_new_seg()
        add = [dict(r, seg=ns[r["code"]], sector="") for r in rows if r["code"] not in seg and r["code"] in ns]
        print("new listings added:", [r["code"] for r in add])
        return add
    except Exception as e:  # noqa: BLE001
        print("new listings failed:", e, file=sys.stderr)
        return []


def universe(mkt: str) -> pd.DataFrame:
    fn = os.path.join(CACHE, f"universe_{mkt}.csv")
    try:
        if mkt == "jp":
            rows = scanner_jp_all()
            jl = jpx_list()
            if len(jl):
                seg = dict(zip(jl["code"], jl["seg"]))
                s33 = dict(zip(jl["code"], jl["sec33"]))
                rows = [dict(r, seg=seg[r["code"]], sector=s33.get(r["code"]) or r["sector"])
                        for r in rows if seg.get(r["code"])] + new_listings(rows, seg)
            print("jpx segments:", pd.Series([r.get("seg", "") for r in rows]).value_counts().to_dict())
        else:
            sp = {r["tv"]: dict(r, idx="S&P500") for r in scanner_list("america", "SYML:SP;SPX")}
            for r in scanner_list("america", "SYML:NASDAQ;NDX"):
                if r["tv"] in sp:
                    sp[r["tv"]]["idx"] = "S&P500・NDX100"
                else:
                    sp[r["tv"]] = dict(r, idx="NDX100")
            for r in scanner_us_big():
                if r["tv"] not in sp:
                    sp[r["tv"]] = dict(r, idx="")
            rows = list(sp.values())
            print("us universe:", len(rows))
        if len(rows) < (3000 if mkt == "jp" else 1200):
            raise RuntimeError(f"銘柄の一覧が少なすぎる: {len(rows)}")
        df = pd.DataFrame(rows)
        df.to_csv(fn, index=False)
        return df
    except Exception as e:  # 取れないときは前回の一覧を使う
        print("universe fetch failed:", e, file=sys.stderr)
        return pd.read_csv(fn, dtype=str)


def _mcap(v, is_jp: bool):
    """時価総額：日本株は億円、米国株は十億ドル。"""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v) or v <= 0:
        return None
    return round(v / (1e8 if is_jp else 1e9), 1)


def yahoo_ticker(mkt: str, code: str) -> str:
    return f"{code}.T" if mkt == "jp" else code.replace(".", "-")


# ───────────── 株価 ─────────────
def download(tickers: list[str], adjusted: bool = False, period: str = "6y",
             interval: str = "1d") -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        for attempt in range(3):
            try:
                raw = yf.download(chunk, period=period, interval=interval, auto_adjust=adjusted, actions=False,
                                  group_by="ticker", threads=True, progress=False)
                break
            except Exception as e:  # noqa: BLE001
                print("download retry", attempt, e, file=sys.stderr)
                time.sleep(5)
        else:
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
            d = d[(d["close"] > 0)]
            if len(d) == 0:
                continue
            d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
            out[t] = d
    return out


def star_flag(daily: pd.DataFrame, mon: pd.DataFrame | None, last_day: pd.Timestamp, nxt) -> dict | None:
    """★：確定した月足で、数える期間（A パラボリック／B クラウドの中心が上向き／C クラウドの下限が下げ止まり）が
    始まってから3か月以内（始まった月を1か月目）か。{"A":0/1,"B":0/1,"C":0/1} を返す。
    月の最終営業日はその月の月足、それ以外の日は前の月までの月足で見る（チャートの Decision Panel と同じ）。"""
    if mon is None or len(mon) < 3:
        return None
    cur = last_day.to_period("M")
    m = mon[mon.index.to_period("M") < cur][["open", "high", "low", "close"]]
    month_done = nxt is None or pd.Timestamp(nxt).to_period("M") != cur
    if month_done:
        d = daily[daily.index.to_period("M") == cur]
        if len(d):
            m = pd.concat([m, pd.DataFrame({"open": [d["open"].iloc[0]], "high": [d["high"].max()],
                                            "low": [d["low"].min()], "close": [d["close"].iloc[-1]]},
                                           index=[d.index[0]])])
    if len(m) < 3:
        return None
    return A.star_states(m["high"].to_numpy(float), m["low"].to_numpy(float), m["close"].to_numpy(float))


def topix() -> tuple[str, pd.DataFrame]:
    """TOPIX（指数そのもの。Pine と同じ TSE:TOPIX）。取れなければ TOPIX 連動 ETF（1306）で代わりにする。"""
    try:
        import tvhist
        d = tvhist.history("TSE:TOPIX", 2600)
        if len(d) > 300:
            return "TSE:TOPIX", d
    except Exception as e:  # noqa: BLE001
        print("topix from tradingview failed", e, file=sys.stderr)
    return first_ok(["^TOPX", "1306.T"])


def nikkei() -> tuple[str, pd.DataFrame]:
    """日経225（TradingView の TVC:NI225）。取れなければ Yahoo の ^N225。サイトの設定で基準を日経225に切り替えたとき用。"""
    try:
        import tvhist
        d = tvhist.history("TVC:NI225", 2600)
        if len(d) > 300:
            return "TVC:NI225", d
    except Exception as e:  # noqa: BLE001
        print("nikkei from tradingview failed", e, file=sys.stderr)
    return first_ok(["^N225"])


def first_ok(cands: list[str], adjusted: bool = False) -> tuple[str, pd.DataFrame]:
    for t in cands:
        d = download([t], adjusted=adjusted).get(t)
        if d is not None and len(d) > 300:
            return t, d
    raise RuntimeError(f"no data for {cands}")


# ───────────── 取引所の暦 ─────────────
def calendar(mkt: str):
    import pandas_market_calendars as mcal
    return mcal.get_calendar("XTKS" if mkt == "jp" else "XNYS")


def vcs_series(df: pd.DataFrame) -> np.ndarray:
    """v125：VCS（B17 Decision Panel の VCS。O9_Volatility Contraction Score と同じ式）。research_ext.py と同じ。"""
    h, lo, c, v = (df[k].astype(float) for k in ("high", "low", "close", "volume"))
    pc = c.shift(1)
    tr = pd.concat([h - lo, (h - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    tr.iloc[0] = h.iloc[0] - lo.iloc[0]
    rATR = tr.rolling(13).mean() / tr.rolling(63).mean().clip(lower=1e-6)
    rStd = c.rolling(13).std(ddof=0) / c.rolling(63).std(ddof=0).clip(lower=1e-6)
    rVol = v.rolling(5).mean() / v.rolling(50).mean().clip(lower=1.0)
    eff = (c - c.shift(13)).abs() / tr.rolling(13).sum().clip(lower=1e-6)
    trF = (1 - eff).clip(lower=0)
    lowR = lo.rolling(13).min()
    lowB = lo.rolling(63).min().shift(13)
    isHL = lowB.isna() | (lowR >= lowB)
    raw = (1 - rATR.fillna(1)).clip(lower=0) * 2 * 0.4 + (1 - rStd.fillna(1)).clip(lower=0) * 2 * 0.4 + (1 - rVol.fillna(1)).clip(lower=0) * 0.2
    sm = (raw * trF * 100).clip(upper=100).ewm(span=3, adjust=False).mean().to_numpy()
    d = np.zeros(len(sm))
    for i in range(len(sm)):
        d[i] = (d[i - 1] + 1 if i else 1) if sm[i] >= 70 else 0
    tot = sm * 0.85 + np.minimum(15, d)
    return np.nan_to_num(np.where(isHL.to_numpy(), tot, tot * 0.75), nan=0.0)


_KCAL: dict = {}


def kijitsu(anchor: pd.Timestamp) -> pd.Timestamp | None:
    """v125：制度信用の返済期限（AVWAP STR auto と同じ）：6か月目の応当日の前営業日。応当日が休日なら前々営業日。応当日がない月は月末。"""
    try:
        if "s" not in _KCAL:
            sch = calendar("jp").schedule(start_date="2015-01-01", end_date=str((pd.Timestamp.now() + pd.Timedelta(days=400)).date()))
            _KCAL["s"] = pd.DatetimeIndex(sch.index.normalize())
        days = _KCAL["s"]
        ou = (pd.Timestamp(anchor) + pd.DateOffset(months=6)).normalize()
        before = days[days < ou]
        if len(before) < 2:
            return None
        return before[-1] if ou in days else before[-2]
    except Exception:  # noqa: BLE001
        return None


def avwap_state(df: pd.DataFrame) -> dict | None:
    """v120：AVWAP STR auto の今の状態（表と絞り込み用）。起点は各日に分かっていた起点（avwap_auto.run の hiBar・loBar）。
    hp・lp：終値が高値バンド（前回高値からの AVWAP、上限＝高値・下限＝安値）・安値バンドの 上／中／下。
    bd：高値バンドの上限を終値で上に抜けてから何日目か（0＝今日、20日まで）。ov：2本が重なっている。
    cv：2本が接近（すき間が ATR20 以内で株価が2本の間）。cb：上抜けの前の20日に接近していた。ext：高値バンドの上限から ATR 何倍上か。"""
    import avwap_auto as AV
    if len(df) < 60:
        return None
    dd = df.reset_index().rename(columns={df.index.name or "index": "date"})
    res = AV.run(dd)
    v = df["volume"].to_numpy(float)
    h, lo, c = (df[k].to_numpy(float) for k in ("high", "low", "close"))
    n = len(df)
    ix = np.arange(n)
    chv, clv, cv_ = (np.r_[0.0, np.cumsum(x)] for x in (h * v, lo * v, v))

    def band(anc):
        a = np.asarray(anc, int)
        ok = a >= 0
        a2 = np.where(ok, a, 0)
        vol = cv_[ix + 1] - cv_[a2]
        with np.errstate(invalid="ignore", divide="ignore"):
            up, dn = (chv[ix + 1] - chv[a2]) / vol, (clv[ix + 1] - clv[a2]) / vol
        bad = ~ok | ~(vol > 0)
        up[bad], dn[bad] = np.nan, np.nan
        return up, dn
    Hu, Hd = band(res.hiBar)
    Lu, Ld = band(res.loBar)
    pc = np.r_[np.nan, c[:-1]]
    atr = pd.Series(np.maximum(h - lo, np.maximum(np.abs(h - pc), np.abs(lo - pc)))).rolling(20, min_periods=10).mean().to_numpy()
    brk = np.zeros(n, bool)
    brk[1:] = (c[1:] > Hu[1:]) & (c[:-1] <= Hu[:-1])
    gap = np.maximum.reduce([Ld - Hu, Hd - Lu, np.zeros(n)])
    conv = (gap <= atr) & (c <= np.fmax(Hu, Lu)) & (c >= np.fmin(Hd, Ld))
    t = n - 1
    hb_ = int(res.hiBar[t])
    hbinfo = (df.index[hb_], float(h[hb_])) if hb_ >= 0 else None

    def p3(u, d):
        return None if not (u == u and d == d) else ("上" if c[t] > u else ("下" if c[t] < d else "中"))
    out = {"hp": p3(Hu[t], Hd[t]), "lp": p3(Lu[t], Ld[t])}
    brkL = np.zeros(n, bool)
    brkL[1:] = (c[1:] > Lu[1:]) & (c[:-1] <= Lu[:-1])
    bo = (c > Hu) & (c > Lu)
    brkB = np.zeros(n, bool)
    brkB[1:] = bo[1:] & ~bo[:-1]

    def ago(b):
        w = np.where(b[max(0, t - 20):t + 1])[0]
        return int(t - (max(0, t - 20) + w[-1])) if len(w) else None
    # bd：高値バンドの上抜け、ld：安値バンドの上抜け、bb：両方の上抜け（終値が2本の上限の高い方を抜けた日）から何日目か（20日まで）
    out["bd"], out["ld"], out["bb"] = ago(brk), ago(brkL), ago(brkB)
    if out["bd"] is not None:
        kb = t - out["bd"]
        out["cb"] = bool(conv[max(0, kb - 20):kb].any())
    if out["bb"] is not None:
        kb = t - out["bb"]
        out["bbc"] = bool(conv[max(0, kb - 20):kb].any())
    if out["hp"] and out["lp"]:
        out["ov"] = bool(min(Hu[t], Lu[t]) >= max(Hd[t], Ld[t]))
        out["cv"] = bool(conv[t])
    # v122：向き（今の起点のまま、雲の中心が5本前より高ければ上向き。TradingView の「上向きの区間を濃く」と同じ）
    for key, anc in (("hu", res.hiBar), ("lu", res.loBar)):
        a, j = int(anc[t]), t - 5
        if a >= 0 and j >= a and cv_[j + 1] - cv_[a] > 0:
            cn = ((chv[t + 1] - chv[a]) + (clv[t + 1] - clv[a])) / (2 * (cv_[t + 1] - cv_[a]))
            cp = ((chv[j + 1] - chv[a]) + (clv[j + 1] - clv[a])) / (2 * (cv_[j + 1] - cv_[a]))
            out[key] = bool(cn > cp)
    if Hu[t] == Hu[t] and atr[t] > 0:
        out["ext"] = round(float((c[t] - Hu[t]) / atr[t]), 2)
    if hbinfo:   # v125：前回高値（AVWAP STR auto の起点）の日と高さ。高値期日の計算に使う
        out["hd"], out["hx"] = str(hbinfo[0].date()), round(hbinfo[1], 2)
    return out


def swing_points(df: pd.DataFrame, L: int = 5) -> list:
    """v129：Liquidity Pools（Liquidity_Pools_Light.pine）の山谷と同じ決め方。
    山＝左右 L 本に高い高値がない足（左は同じ高さも不可＝同じなら左が山、右は同じ高さまで可。ta.pivothigh と同じ）。谷も同じ。
    同じ向きの山が続く区間はひとつのスイングとして、比較の基準（前の区間の極値）を区間の外に固定する。
    v130：上位の格（左右 L2=10 本でも山・谷になっているもの。Pine の「上位の格」と同じ。●を透明度75で敷く）を 1 で返す。
    返り値：[(足の番号, 1=山/-1=谷, 価格, 印 0=なし 1=HH 2=LH 3=HL 4=LL, 上位の格 0/1)]"""
    L2 = 10
    h = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    n = len(h)
    out = []
    zz, lastH, prevH, lastL, prevL = 0, np.nan, np.nan, np.nan, np.nan
    for i in range(L, n - L):
        if np.isnan(h[i]) or np.isnan(lo[i]):
            continue
        isH = h[i] > np.nanmax(h[i - L:i]) and h[i] >= np.nanmax(h[i + 1:i + L + 1])
        isL = lo[i] < np.nanmin(lo[i - L:i]) and lo[i] <= np.nanmin(lo[i + 1:i + L + 1])
        if isH:   # Pine と同じく、同じ足なら山を先に処理する
            new = zz != 1
            if new:
                prevH = lastH
            m = 0 if np.isnan(prevH) else (1 if h[i] > prevH else 2)
            dg = int(i >= L2 and i + L2 < n and h[i] > np.nanmax(h[i - L2:i]) and h[i] >= np.nanmax(h[i + 1:i + L2 + 1]))
            out.append((i, 1, float(h[i]), m, dg))
            if new or h[i] > lastH:
                lastH = h[i]
            zz = 1
        if isL:
            new = zz != -1
            if new:
                prevL = lastL
            m = 0 if np.isnan(prevL) else (3 if lo[i] > prevL else 4)
            dg = int(i >= L2 and i + L2 < n and lo[i] < np.nanmin(lo[i - L2:i]) and lo[i] <= np.nanmin(lo[i + 1:i + L2 + 1]))
            out.append((i, -1, float(lo[i]), m, dg))
            if new or lo[i] < lastL:
                lastL = lo[i]
            zz = -1
    return out


def chart_data(df: pd.DataFrame, is_jp: bool, n: int = 250, nw: int = 104, nm: int = 72, sig=None, stock: bool = True) -> dict:   # v129：日足は1年（250本）
    """サイトのチャート（コードにマウスを乗せると出る）。
    日足：直近 n 本と50日線・200日線。w 週足：直近 nw 本と10週線・30週線（週足Stageと同じ線）。
    m 月足：直近 nm 本と月足雲（高値・安値の6か月平均）・月足パラボリック。週足・月足は作りかけの足も含む（TradingView と同じ）。
    v92：週足にも MAクラウド（高値・安値の6週平均）。sg＝過去6年の合図の日（判定4になった最初の日、YYMMDD）
    vb＝出来高の段（TradingView の自作インジケータ B24 と同じ。src/b24.py）。stock＝個別株（指数・業種の指数は売買代金の計算と注意を出さない）"""
    nd = 1 if is_jp else 2
    rr = lambda s: [None if not (x == x) else round(float(x), nd) for x in s]  # noqa: E731
    vv = lambda s: [int(x) if x == x else 0 for x in s]  # noqa: E731
    c = df["close"]
    eu = df["high"].ewm(span=21, adjust=False).mean().iloc[-n:]   # v118：日足の21EMAクラウド（高値・安値の21EMA。TradingView の ta.ema と同じ再帰）
    el = df["low"].ewm(span=21, adjust=False).mean().iloc[-n:]
    m200 = c.rolling(200, min_periods=200).mean().iloc[-n:]
    d = df.iloc[-n:]
    out = {"t": [int(x.strftime("%y%m%d")) for x in d.index], "o": rr(d["open"]), "h": rr(d["high"]), "l": rr(d["low"]),
           "c": rr(d["close"]), "v": vv(d["volume"]), "eu": rr(eu), "el": rr(el), "b": rr(m200)}

    def b24(x, tf, k, closed=True):
        try:
            return {"vb": B24.vol_plus(x, tf, jp_stock=is_jp and stock, money=stock, n=k, closed=closed)}
        except Exception as e:  # noqa: BLE001
            print("b24 chart failed", tf, e, file=sys.stderr)
            return {}
    out.update(b24(df, "d", n))
    try:   # v128：VCS（日足の上に小さく。B17 Decision Panel・O9 と同じ式）
        out["vc"] = [int(round(float(x))) for x in vcs_series(df)[-n:]]
    except Exception as e:  # noqa: BLE001
        print("vcs chart failed", e, file=sys.stderr)
    try:   # v129：Liquidity Pools（TradingView の自作インジケータ）の山谷。左右5本のピボット（高値・安値）と HH/LH/HL/LL
        base_ = len(df) - n
        out["pv"] = [[i - base_, k, round(v, nd), m, dg] for i, k, v, m, dg in swing_points(df) if i >= base_]
    except Exception as e:  # noqa: BLE001
        print("swing chart failed", e, file=sys.stderr)
    try:   # v129：移動平均乖離率（daisuke_gewinn「Moving average deviation rate」。TradingView のスイングのレイアウトと同じ 21日・2σ）
        sm_ = c.rolling(21).mean()
        rt_ = c / sm_ * 100 - 100
        ce_ = rt_.rolling(42).mean()
        sd_ = rt_.rolling(42).std(ddof=0)
        r2_ = lambda s_: [None if not (x == x) else round(float(x), 2) for x in s_.iloc[-n:]]  # noqa: E731
        out["md"] = {"r": r2_(rt_), "m": r2_(ce_), "u": r2_(ce_ + 2 * sd_), "d": r2_(ce_ - 2 * sd_)}
    except Exception as e:  # noqa: BLE001
        print("ma deviation chart failed", e, file=sys.stderr)

    def agg(freq):
        g = df.groupby(df.index.to_period(freq))
        x = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                  volume=("volume", "sum"))
        x["day"] = g.apply(lambda z: z.index[-1])
        return x.dropna(subset=["close"])
    try:
        w = agg("W-FRI")
        a10 = w["close"].rolling(10, min_periods=10).mean()
        a30 = w["close"].rolling(30, min_periods=30).mean()
        wu = w["high"].rolling(10, min_periods=10).mean()   # v119：週足のMAクラウドは10週（TradingView の Trend + Darvas + Cloud + Structure の週足 SMA 10 に合わせた）
        wd = w["low"].rolling(10, min_periods=10).mean()
        wsar = pd.Series(A.pine_sar(w["high"].to_numpy(float), w["low"].to_numpy(float), w["close"].to_numpy(float)), index=w.index)   # v129：週足のパラボリック（月足と同じ 0.02・0.02・0.2）
        wb = b24(w, "w", nw, closed=w["day"].iloc[-1].weekday() == 4)
        w, a10, a30, wu, wd, wsar = w.iloc[-nw:], a10.iloc[-nw:], a30.iloc[-nw:], wu.iloc[-nw:], wd.iloc[-nw:], wsar.iloc[-nw:]
        out["w"] = {"t": [int(x.strftime("%y%m%d")) for x in w["day"]], "o": rr(w["open"]), "h": rr(w["high"]),
                    "l": rr(w["low"]), "c": rr(w["close"]), "v": vv(w["volume"]), "a": rr(a10), "b": rr(a30),
                    "u": rr(wu), "d": rr(wd), "p": rr(wsar), **wb}
    except Exception as e:  # noqa: BLE001
        print("weekly chart failed", e, file=sys.stderr)
    try:
        m = agg("M")
        cH = m["high"].rolling(6, min_periods=6).mean()
        cL = m["low"].rolling(6, min_periods=6).mean()
        m10 = m["close"].rolling(10, min_periods=10).mean()   # v100：月足の長期線（10か月≒200日。月足Stageの基準）
        sar = pd.Series(A.pine_sar(m["high"].to_numpy(float), m["low"].to_numpy(float), m["close"].to_numpy(float)), index=m.index)
        mb = b24(m, "m", nm, closed=False)
        m, cH, cL, sar, m10 = m.iloc[-nm:], cH.iloc[-nm:], cL.iloc[-nm:], sar.iloc[-nm:], m10.iloc[-nm:]
        out["m"] = {"t": [int(x.strftime("%y%m")) for x in m.index], "o": rr(m["open"]), "h": rr(m["high"]),
                    "l": rr(m["low"]), "c": rr(m["close"]), "v": vv(m["volume"]), "u": rr(cH), "d": rr(cL), "p": rr(sar), "b": rr(m10), **mb}
    except Exception as e:  # noqa: BLE001
        print("monthly chart failed", e, file=sys.stderr)
    if sig is not None:
        out["sg"] = sig
    # v98：AVWAP STR auto（TradingView の自作インジケータと同じ自動の起点）。前回高値（バンド1：上限＝高値・下限＝安値の AVWAP）と
    #      前回安値（バンド2）。起点は週足26wMABの山・谷から（src/avwap_auto.py は Pine を1行ずつ写したもの）
    try:
        import avwap_auto as AV
        dd = df.reset_index().rename(columns={df.index.name or "index": "date"})
        res = AV.run(dd)
        base = len(df) - n
        for key, ab in (("vh", int(res.hiBar[-1])), ("vl", int(res.loBar[-1]))):
            if ab < 0:
                continue
            up = AV.avwap_from(dd, ab, "high")[-n:]
            lo = AV.avwap_from(dd, ab, "low")[-n:]
            out[key] = {"u": rr(up), "d": rr(lo), "a": ab - base}
        hb_ = int(res.hiBar[-1])
        if is_jp and hb_ >= 0:   # v125：高値期日の矢印（前回高値の日から返済期限まで、前回高値の高さ）
            kd_ = kijitsu(df.index[hb_])
            if kd_ is not None:
                out["kj"] = {"a": hb_ - base, "p": round(float(df["high"].iloc[hb_]), nd), "d": str(kd_.date()),
                             "hd": str(df.index[hb_].date()), "l": int((kd_ - df.index[-1].normalize()).days)}
        if is_jp:   # v128：1つ前の起点の高値の返済期限までの矢印（AVWAP STR auto の「過去の高値にも、返済期限までの矢印を引く」。既定の過去のバンド1本と同じ）。期限が表示の6か月に入るときだけ
            w0 = df.index[-n].normalize() if len(df) >= n else df.index[0].normalize()
            seen, kp = {hb_}, []
            for ab in res.hiBar[-(n + 160):][::-1]:
                ab = int(ab)
                if ab < 0 or ab in seen:
                    continue
                seen.add(ab)
                kd_ = kijitsu(df.index[ab])
                if kd_ is None or kd_ < w0:
                    break   # TradingView の既定（過去のバンド1本）と同じく、1つ前の起点だけ
                kp.append({"a": ab - base, "p": round(float(df["high"].iloc[ab]), nd), "d": str(kd_.date()),
                           "hd": str(df.index[ab].date()), "l": int((kd_ - df.index[-1].normalize()).days)})
                break
            if kp:
                out["kp"] = kp
    except Exception as e:  # noqa: BLE001
        print("avwap failed", e, file=sys.stderr)
    return out


def first_days(df: pd.DataFrame, res: pd.DataFrame, years: int = 6, info: dict | None = None) -> list:
    """v97：初動の合図の日（Decision Panel と同じ「A 月足パラボリックが上向きになってから」の1回目。チャートで青の ▲）。
    月足パラボリックが上向き（確定した月足、または月の途中の値）になったら数え始め、月末に確定した月足が上向きでなければ数え直し。"""
    idx = df.index
    per = idx.to_period("M")
    m = df.groupby(per).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    H, L, C = (m[k].to_numpy(float) for k in ("high", "low", "close"))
    sar_full = A.pine_sar(H, L, C)
    ps_full = np.where(np.isnan(sar_full), 0, (C > sar_full).astype(int))
    mpos = {p_: k for k, p_ in enumerate(m.index)}
    # 月の途中の値：その月の足を「月初からの高値・安値と今日の終値」に置き換えて、その月の SAR と比べる（前の月までの状態から1本だけ進める）
    hh, ll, cc = df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    ps_live = np.zeros(len(df), int)
    cur, mtdH, mtdL = None, -np.inf, np.inf
    for i in range(len(df)):
        k = mpos[per[i]]
        if per[i] != cur:
            cur, mtdH, mtdL = per[i], hh[i], ll[i]
        else:
            mtdH, mtdL = max(mtdH, hh[i]), min(mtdL, ll[i])
        if k < 2 or idx[i] < idx[-1] - pd.Timedelta(days=365 * years + 400):
            continue
        Hk, Lk, Ck = H[:k + 1].copy(), L[:k + 1].copy(), C[:k + 1].copy()
        Hk[k], Lk[k], Ck[k] = mtdH, mtdL, cc[i]
        s = A.pine_sar(Hk[max(0, k - 40):], Lk[max(0, k - 40):], Ck[max(0, k - 40):])[-1] if k > 40 else A.pine_sar(Hk, Lk, Ck)[-1]
        ps_live[i] = int(s == s and cc[i] > s)
    last = np.r_[per[1:] != per[:-1], True]
    j = res["judge"].reindex(idx).to_numpy()
    new = (j == 4) & (np.r_[0, j[:-1]] != 4)
    reg, n_sig, out = False, 0, []
    since = idx[-1] - pd.Timedelta(days=365 * years)
    for i in range(len(df)):
        k = mpos[per[i]]
        conf = ps_full[k] if last[i] else (ps_full[k - 1] if k > 0 else 0)
        if conf == 1 or ps_live[i] == 1:
            reg = True
        if last[i] and ps_full[k] != 1:   # 月末に確定した月足が上向きでなければ終わり（Pine と同じ順）
            reg = False
        if not reg:
            n_sig = 0
        if new[i] and reg:
            n_sig += 1
            if n_sig == 1 and idx[i] >= since:
                out.append(int(idx[i].strftime("%y%m%d")))
        if new[i] and info is not None:   # v110：いちばん新しい合図が、月足パラボリックが上向きになってから何回目か（0＝上向きの期間の外）
            info["d"], info["n"] = idx[i].strftime("%Y-%m-%d"), (n_sig if reg else 0)
    return out


def sector_strength(prices: dict, tick: dict, uni: pd.DataFrame, last_day) -> tuple[list, dict]:
    """業種の強さ（v70）。同じ業種の銘柄（5銘柄以上）の値動きから毎日計算する。
    1か月・3か月の騰落率の中央値（業種どうしの順位 0〜1、1が最強）、ブレッドス（50日線の上にいる割合）、
    資金流入（売買代金の20日平均÷120日平均）、リーダー（売買代金が業種の中央値以上で3か月の上げが大きい上位3銘柄）。
    検証（research/sector_summary.md）：2020–26 は 3か月の強さで上位40%か★に絞ると年 +4% 前後（2008–19 は効かず）。"""
    recs = []
    for t, i in tick.items():
        p = prices.get(t)
        if p is None:
            continue
        p = p[p.index <= last_day]
        if len(p) < 64:
            continue
        c = p["close"].to_numpy(float)
        tv = (p["close"] * p["volume"]).to_numpy(float)
        u = uni.iloc[i]
        sec = u.get("sector") if isinstance(u.get("sector"), str) else ""
        if not sec:
            continue
        recs.append({"sec": sec, "code": str(u["code"]), "name": u.get("name") if isinstance(u.get("name"), str) else "",
                     "r1": c[-1] / c[-22] - 1, "r3": c[-1] / c[-64] - 1, "ab": float(c[-1] > c[-50:].mean()),
                     "d1": c[-1] / c[-2] - 1, "d5": c[-1] / c[-6] - 1, "d10": c[-1] / c[-11] - 1,
                     "hi": float(c[-1] >= np.nanmax(c[-252:]) * 0.97),
                     "tv20": float(np.nanmean(tv[-20:])), "tv120": float(np.nanmean(tv[-120:]))})
    if not recs:
        return [], {}
    d = pd.DataFrame(recs).replace([np.inf, -np.inf], np.nan)
    g = d.groupby("sec")
    s = pd.DataFrame({"n": g.size(), "r1": g["r1"].median(), "r3": g["r3"].median(), "br": g["ab"].mean(),
                      "d1": g["d1"].median(), "d5": g["d5"].median(), "d10": g["d10"].median(), "hi": g["hi"].mean(),
                      "flow": g["tv20"].sum() / g["tv120"].sum()})
    s = s[s["n"] >= 5].copy()
    s["k1"] = s["r1"].rank(pct=True)
    s["k3"] = s["r3"].rank(pct=True)
    out, mp = [], {}
    for sec, x in s.sort_values("r3", ascending=False).iterrows():
        m = d[d["sec"] == sec]
        m = m[m["tv20"] >= m["tv20"].median()].sort_values("r3", ascending=False).head(3)
        rec = {"name": sec, "n": int(x["n"]), "r1": round(float(x["r1"]) * 100, 1), "r3": round(float(x["r3"]) * 100, 1),
               **{k: (round(float(x[k]) * 100, 1) if x[k] == x[k] else None) for k in ("d1", "d5", "d10")},
               "k1": round(float(x["k1"]), 3), "k3": round(float(x["k3"]), 3), "br": round(float(x["br"]) * 100),
               "hi": round(float(x["hi"]) * 100),
               "flow": round(float(x["flow"]), 2) if x["flow"] == x["flow"] else None,
               "lead": [{"code": r["code"], "name": r["name"], "r3": round(float(r["r3"]) * 100, 1)} for _, r in m.iterrows()]}
        out.append(rec)
        mp[sec] = rec
    return out, mp


def code_metrics(p: pd.DataFrame | None, last_day) -> dict | None:
    """1銘柄の 1か月・3か月の騰落率、50日線の上か、売買代金20日・120日平均。"""
    if p is None:
        return None
    p = p[p.index <= last_day]
    if len(p) < 64:
        return None
    c = p["close"].to_numpy(float)
    tv = (p["close"] * p["volume"]).to_numpy(float)
    m = {"r1": c[-1] / c[-22] - 1, "r3": c[-1] / c[-64] - 1, "ab": float(c[-1] > c[-50:].mean()),
         "d1": c[-1] / c[-2] - 1, "d5": c[-1] / c[-6] - 1, "d10": c[-1] / c[-11] - 1,
         "tv20": float(np.nanmean(tv[-20:])), "tv120": float(np.nanmean(tv[-120:])),
         "hi": float(c[-1] >= np.nanmax(c[-252:]) * 0.97)}
    return m if all(np.isfinite([m["r1"], m["r3"]])) else None


THEME_LOO: dict = {}
MGS: dict = {}
BREADTH: dict = {}


def theme_strength(mkt: str, prices: dict, tick: dict, uni: pd.DataFrame, last_day, extra: dict, js=None, loo=True, light=False) -> tuple[list, dict]:
    """テーマの強さ（v71）。テーマの表（data/themes_{mkt}.json：テーマETFの全保有銘柄＋自作、毎週土曜に更新）から。
    強さは「主力」の銘柄（5つ未満なら全員）の騰落率の中央値をテーマどうしで順位にしたもの（業種と同じ作り方）。
    リーダー：売買代金がテーマの中央値以上で3か月の上げが大きい上位3銘柄。資金の中心：売買代金の上位2銘柄。
    検証：テーマは今の構成銘柄なので過去に当てはめられず、成績への効き目は検証できない。監視用（絞り込みには使わない）。
    返り値：(ランキング, 銘柄コード→[(テーマ名, 主力か)])"""
    if js is None:
        fn = os.path.join(CACHE, f"themes_{mkt}.json")
        js = json.load(open(fn, encoding="utf-8"))
    names = {str(c): (n if isinstance(n, str) else "") for c, n in zip(uni["code"], uni.get("name", pd.Series(dtype=str)))}
    cache: dict = {}

    def met(code):
        if code not in cache:
            t = yahoo_ticker(mkt, code)
            cache[code] = code_metrics(prices.get(t) if t in prices else extra.get(t), last_day)
        return cache[code]
    # v72：テーマの見直し候補（値動きの相関）。市場の動きを除いた残差リターンの60日相関で
    #   追加候補＝構成外で、テーマの指数（主力の残差の平均）との相関が0.5以上
    #   連動が弱い＝構成銘柄で、自分を除いた指数との相関が0.1未満
    # 検証（research/themes_dyn_summary.md、2020–26）：相関0.5以上の構成外は次の60日も相関0.35（構成銘柄の0.3〜0.4台並み）、
    #   0.1未満の構成銘柄は次の60日も0.09（構成外とほぼ同じ）。どちらも続きやすい。全期間（2015–19）も同じ傾向。
    lthr = 1e8 if mkt == "jp" else 1e7
    pool = set(names) | {str(m["code"]) for th in js.get("themes", []) for m in th.get("members", [])}
    closes, liq = {}, set()
    for c in pool:
        if mkt == "jp" and c not in names:
            continue
        t = yahoo_ticker(mkt, c)
        p = prices.get(t) if t in prices else extra.get(t)
        if p is None:
            continue
        p = p[p.index <= last_day]
        if len(p) < 62 or p.index[-1] < last_day - pd.Timedelta(days=7):
            continue
        closes[c] = p["close"].iloc[-61:]
        if float((p["close"] * p["volume"]).iloc[-20:].mean()) >= lthr:
            liq.add(c)
    RR = None
    if len(liq) >= 50 and not light:   # v137：分野・テーマ(新) は見直し候補（相関）を出さない（light）
        Cm = pd.DataFrame(closes).sort_index().ffill()
        RR = Cm.pct_change(fill_method=None).iloc[-60:].clip(-0.5, 0.5)
        RR = RR.loc[:, RR.notna().sum() >= 54]
        mk = RR[[c for c in RR.columns if c in liq]].median(axis=1)
        mm = mk - mk.mean()
        beta = ((RR - RR.mean()) .mul(mm, axis=0)).sum() / float((mm ** 2).sum())
        RR = RR - np.outer(mk.to_numpy(), beta.to_numpy())
        RR = RR.fillna(0.0)

    def corr_with(idx_ser, cols):
        X = RR[cols]
        Xc = X - X.mean()
        y = idx_ser - idx_ser.mean()
        den = np.sqrt((Xc ** 2).sum() * float((y ** 2).sum()))
        return (Xc.mul(y, axis=0).sum() / den.replace(0, np.nan))

    try:
        chlog = json.load(open(os.path.join(CACHE, f"themes_changes_{mkt}.json"), encoding="utf-8"))
    except Exception:  # noqa: BLE001
        chlog = []
    since = str((last_day - pd.Timedelta(days=30)).date())

    recs, cmap, allci, r3mem = [], {}, {}, {}
    for th in js.get("themes", []):
        mem = th.get("members", [])
        for m in mem:
            cmap.setdefault(str(m["code"]), []).append((th["name"], m.get("role") == "主力", m.get("w", 0)))
        main = [m for m in mem if m.get("role") == "主力"]
        use = main if len(main) >= 5 else mem
        rows = []
        for m in use:
            if mkt == "jp" and str(m["code"]) not in names:  # 日本は普通株だけ（ETF・REIT を除く）
                continue
            x = met(str(m["code"]))
            if x:
                rows.append(dict(x, code=str(m["code"]), name=names.get(str(m["code"])) or m.get("name", "")))
        if len(rows) < 3:
            continue
        d = pd.DataFrame(rows)
        tv120 = d["tv120"].sum()
        # v77：絞り込み用の強さ＝テーマの全銘柄（主力・関連とも）の3か月の騰落率の中央値（research/strength_summary.md と同じ作り方）
        rmem = {str(m["code"]): x["r3"] for m in mem if mkt != "jp" or str(m["code"]) in names for x in [met(str(m["code"]))] if x}
        ra = list(rmem.values())
        r3a = float(np.median(ra)) if len(ra) >= 5 else np.nan
        r3mem[th["name"]] = rmem
        srcs = [f"{s['etf']}（{s.get('date', '')}{'' if s.get('ok', True) else '・前回分'}）" for s in th.get("sources", [])]
        lead = d[d["tv20"] >= d["tv20"].median()].sort_values("r3", ascending=False).head(3)
        big = d.sort_values("tv20", ascending=False).head(2)
        cand, weak = [], []
        if RR is not None:
            # 検証（research/themes_pca_summary.md）どおり：指数は構成銘柄全部の残差の平均、市場の動きだけ除く
            mc = [str(m["code"]) for m in mem if str(m["code"]) in RR.columns and str(m["code"]) in liq]
            if len(mc) >= 5:
                tot = RR[mc].sum(axis=1)
                ci = corr_with(tot / len(mc), [c for c in RR.columns if c in liq and c not in {str(m["code"]) for m in mem}
                                                and (mkt != "jp" or c in names)])
                allci[th["name"]] = ci[ci >= 0.5]
                for c in mc:  # 連動弱：自分を除いた指数との相関が0未満（その後も構成外と同じ程度しか連動しない）
                    v = corr_with((tot - RR[c]) / (len(mc) - 1), [c]).iloc[0]
                    if v == v and v < 0.0:
                        weak.append({"code": c, "name": names.get(c, c), "c": round(float(v), 2)})
                weak.sort(key=lambda w: w["c"])
        ch = [x for x in chlog if x.get("theme") == th["name"] and x.get("date", "") >= since]
        chg = {"add": [a for x in ch for a in x.get("add", [])][:12], "del": [a for x in ch for a in x.get("del", [])][:12],
               "new": any(x.get("new") for x in ch)}
        recs.append({"name": th["name"], "kind": th.get("kind", "ETF"), "n": len(d), "cand": cand, "weak": weak, "chg": chg, "nAll": len([m for m in mem if mkt != "jp" or str(m["code"]) in names]),
                     "r1": float(d["r1"].median()), "r3": float(d["r3"].median()), "br": float(d["ab"].mean()), "r3a": r3a,
                     "d1": float(d["d1"].median()), "d5": float(d["d5"].median()), "d10": float(d["d10"].median()),
                     "hi": float(d["hi"].mean()), "flow": float(d["tv20"].sum() / tv120) if tv120 > 0 else None,
                     "src": srcs,
                     "lead": [{"code": r["code"], "name": r["name"], "r3": round(float(r["r3"]) * 100, 1)} for _, r in lead.iterrows()],
                     "big": [{"code": r["code"], "name": r["name"], "tv": round(float(r["tv20"]) / (1e8 if mkt == "jp" else 1e6), 1)} for _, r in big.iterrows()]})
    if not recs:
        return [], cmap
    # v79：絞り込み「強いテーマ」は、その銘柄を除いたテーマの中央値で順位を出し直す（自分の値動きで自分のテーマが強く見えるのを防ぐ）。
    # 検証 research/strength2_summary.md（F）：10銘柄 2020–26 で年 +1.5pt、2008–19 は同じ、落ち込み −46%→−43%
    meds = {k: float(np.median(list(v.values()))) for k, v in r3mem.items() if len(v) >= 5}
    LOO = THEME_LOO if loo else {}
    LOO.clear()
    for nm_, rv in r3mem.items():
        if nm_ not in meds:
            continue
        others = np.array([m for k, m in meds.items() if k != nm_])
        for c in rv:
            rest = [v for k, v in rv.items() if k != c]
            if len(rest) < 5:
                continue
            m = float(np.median(rest))
            rk = (np.sum(others < m) + 1 + np.sum(others == m) / 2) / (len(others) + 1)  # pandas の rank(pct=True) と同じ
            LOO[c] = max(LOO.get(c, 0.0), float(rk))
    # 追加候補は1銘柄＝1テーマ（いちばん相関が高いテーマだけ）。検証で当たりの割合は変わらず、同じ銘柄が並ぶのを防ぐ
    bestth = {}
    for nm_, ci in allci.items():
        for c, v in ci.items():
            if v > bestth.get(c, (-9, ""))[0]:
                bestth[c] = (float(v), nm_)
    for r in recs:
        cs = sorted([(v, c) for c, (v, t_) in bestth.items() if t_ == r["name"]], reverse=True)[:5]
        r["cand"] = [{"code": c, "name": names.get(c, c), "c": round(v, 2)} for v, c in cs]
    s = pd.DataFrame(recs)
    s["k1"] = s["r1"].rank(pct=True)
    s["k3"] = s["r3"].rank(pct=True)
    s["k3a"] = s["r3a"].rank(pct=True)
    out = []
    for _, x in s.sort_values("r3", ascending=False).iterrows():
        out.append({"name": x["name"], "kind": x["kind"], "n": int(x["n"]), "nAll": int(x["nAll"]),
                    "r1": round(float(x["r1"]) * 100, 1), "r3": round(float(x["r3"]) * 100, 1),
                    **{k: (round(float(x[k]) * 100, 1) if x[k] == x[k] else None) for k in ("d1", "d5", "d10")},
                    "k1": round(float(x["k1"]), 3), "k3": round(float(x["k3"]), 3), "br": round(float(x["br"]) * 100),
                    "hi": round(float(x["hi"]) * 100), "flow": round(float(x["flow"]), 2) if x["flow"] is not None and x["flow"] == x["flow"] else None,
                    "src": x["src"], "lead": x["lead"], "big": x["big"], "cand": x["cand"], "weak": x["weak"], "chg": x["chg"],
                    "k3a": round(float(x["k3a"]), 3) if x["k3a"] == x["k3a"] else None})
    return out, cmap


PERS = [("1D", 1), ("5D", 5), ("10D", 10), ("1M", 21), ("3M", 63), ("6M", 126), ("1Y", 252)]


def map_data(prices: dict, tick: dict, uni: pd.DataFrame, last_day, groups: list, getp, code_of, weeks: int = 13) -> tuple[dict, dict]:
    """v155：「地図」のページ（{mkt}_map.json）と、各銘柄の売買代金の増え方（att）。
    横＝3か月（63日）の騰落率の中央値の、同じ種類どうしの順位（0〜100）。縦＝売買代金の市場シェアの変化（20日平均のシェア÷120日平均のシェア−1、％）。
    att＝その銘柄の売買代金の20日平均÷120日平均を、市場全体の同じ比で割ったもの−1（％）。
    式は検証（src/research_map.py・src/research_signs.py、research/map_summary.md・signs_eval.md）と同じ"""
    def cut(p):
        return p[p.index <= last_day].iloc[-260:] if p is not None else None
    P = {code_of(uni.iloc[i]): cut(prices.get(t)) for t, i in tick.items()}
    base = {c for c, p in P.items() if p is not None and len(p)}
    for _, _, cs in groups:
        for c in cs:
            if c not in P:
                P[c] = cut(getp(c))
    P = {c: p for c, p in P.items() if p is not None and len(p) >= 30}
    base &= set(P)
    C = pd.DataFrame({c: p["close"] for c, p in P.items()}).sort_index()
    TV = pd.DataFrame({c: p["close"] * p["volume"] for c, p in P.items()}).reindex(C.index)
    n = C[list(base)].notna().sum(axis=1)
    keep = n >= 0.5 * n.median()   # 祝日などで一部の銘柄だけ日付がある行は外す
    C, TV = C[keep], TV[keep]

    def rs_(x, k):
        return x.rolling(k, min_periods=int(k * 0.7)).mean()
    mt = TV[sorted(base)].sum(axis=1)
    m20, m120 = rs_(mt, 20), rs_(mt, 120)
    a = ((rs_(TV, 20).iloc[-1] / rs_(TV, 120).iloc[-1]) / (m20.iloc[-1] / m120.iloc[-1]) - 1) * 100
    att = {c: round(float(v), 1) for c, v in a.items() if np.isfinite(v)}
    r63 = C / C.shift(63) - 1
    days = C.index[::-1][::5][:weeks][::-1]
    out: dict = {"date": str(C.index[-1].date()), "w": [d.strftime("%y%m%d") for d in days], "kinds": {}}
    secs: dict = {}
    for t, i in tick.items():
        u = uni.iloc[i]
        if isinstance(u.get("sector"), str) and u["sector"] and code_of(u) in P:
            secs.setdefault(u["sector"], []).append(code_of(u))
    allg = [(k, "業種", v) for k, v in secs.items() if len(v) >= 5] + [(nm, kd, cs) for nm, kd, cs in groups if kd != "業種"]
    for kind in dict.fromkeys(g[1] for g in allg):
        X, Y, S = {}, {}, {}
        for nm, kd, cs in allg:
            cs = [c for c in cs if c in P]
            if kd != kind or len(cs) < 3:
                continue
            tv = TV[cs].sum(axis=1)
            t20 = rs_(tv, 20)
            if kd != "業種" and float(t20.iloc[-1] / m20.iloc[-1]) > 0.5:   # 市場の半分を超えるもの（国策など）は、シェアの増減に意味が無いので載せない
                continue
            X[nm] = r63[cs].median(axis=1)
            Y[nm] = ((t20 / m20) / (rs_(tv, 120) / m120) - 1) * 100
            S[nm] = (len(cs), float(t20.iloc[-1]))
        if not X:
            continue
        rk = (pd.DataFrame(X).rank(axis=1, pct=True) * 100).loc[days]
        yy = pd.DataFrame(Y).loc[days]
        f = lambda v: None if not np.isfinite(v) else round(float(v), 1)  # noqa: E731
        out["kinds"][kind] = [{"n": nm, "m": S[nm][0], "tv": round(S[nm][1] / 1e8, 1), "x": [f(v) for v in rk[nm]], "y": [f(v) for v in yy[nm]]} for nm in X]
    return out, att


GCH: dict = {}   # v129：テーマ・業種の指数のチャート（{mkt}_gcharts.json）


def group_pages(groups: list, getp, names: dict, last_day) -> dict:
    """v124：テーマ・業種のページ（stock-themes.com のような一覧と詳細）用のデータ。
    groups：[(名前, 種類, [銘柄コード])]。指数は構成銘柄の日々の騰落率の単純平均をつないだもの（1日 ±30% で切る）。
    返り値：{"dates": 直近260日, "groups": [{name, kind, n, idx（260日）, r（期間ごとの騰落率%）, rank（月末ごとの1か月の順位）}], "members": {code: {n, r, w（週足の終値）, tv}}}"""
    mem: dict = {}
    closes = {}
    for _, _, codes in groups:
        for c in codes:
            if c in closes:
                continue
            p = getp(c)
            if p is None:
                continue
            p = p[p.index <= last_day]
            if len(p) < 30 or p.index[-1] < last_day - pd.Timedelta(days=10):
                continue
            closes[c] = p
    if not closes:
        return {}
    C = pd.DataFrame({c: p["close"] for c, p in closes.items()}).sort_index()
    C = C[C.index <= last_day].iloc[-1560:].ffill()   # v131：月足6年まで出すため（各銘柄と同じチャート）
    R_ = C.pct_change(fill_method=None).clip(-0.3, 0.3)
    PC = C.shift(1)
    RO, RH, RL = ({c: p[k] for c, p in closes.items()} for k in ("open", "high", "low"))
    RO, RH, RL = (pd.DataFrame(x).reindex(C.index) / PC - 1 for x in (RO, RH, RL))
    RO, RH, RL = RO.clip(-0.3, 0.3), RH.clip(-0.3, 0.3), RL.clip(-0.3, 0.3)
    TV = pd.DataFrame({c: p["close"] * p["volume"] for c, p in closes.items()}).reindex(C.index)   # 売買代金（出来高の代わり）
    dates = C.index[-260:]
    for c, p in closes.items():
        s = p["close"]
        rr = [round((float(s.iloc[-1]) / float(s.iloc[-1 - k]) - 1) * 100, 1) if len(s) > k else None for _, k in PERS]
        wk = s[s.index > last_day - pd.Timedelta(days=371)].resample("W-FRI").last().dropna()
        tv = float((p["close"] * p["volume"]).iloc[-20:].mean())
        mem[c] = {"n": names.get(c, c), "r": rr, "w": [float(f"{x:.4g}") for x in wk.to_numpy()], "tv": round(tv / 1e8, 1)}
    out = []
    for name, kind, codes in groups:
        cs = [c for c in codes if c in R_.columns]
        if len(cs) < 3:
            continue
        dr = R_[cs].mean(axis=1, skipna=True).fillna(0.0)
        ix = (1 + dr).cumprod()
        ix = ix / ix.iloc[-1] * 100
        try:   # v131：ランキングでマウスを乗せたときのチャートを、各銘柄と同じもの（日足1年・週足2年・月足6年、VCS・AVWAP・山谷・乖離率・パラボリック）に。
            #   始値・高値・安値は構成銘柄の前日の終値からの騰落率の平均でつくる。出来高の代わりに構成銘柄の売買代金の合計
            prev = ix.shift(1)
            o_ = prev * (1 + RO[cs].mean(axis=1, skipna=True).fillna(0.0))
            h_ = np.maximum(prev * (1 + RH[cs].mean(axis=1, skipna=True).fillna(0.0)), np.maximum(o_, ix))
            l_ = np.minimum(prev * (1 + RL[cs].mean(axis=1, skipna=True).fillna(0.0)), np.minimum(o_, ix))
            gdf = pd.DataFrame({"open": o_, "high": h_, "low": l_, "close": ix,
                                "volume": TV[cs].sum(axis=1, min_count=1).fillna(0.0) / 1e6}).iloc[1:]
            gdf = gdf[gdf.index >= C.index[0]]
            GCH[name] = chart_data(gdf, False, stock=False)
        except Exception as e:  # noqa: BLE001
            print("group chart failed", name, e, file=sys.stderr)
        rr = [round((float(ix.iloc[-1]) / float(ix.iloc[-1 - k]) - 1) * 100, 1) if len(ix) > k else None for _, k in PERS]
        out.append({"name": name, "kind": kind, "n": len(cs), "codes": cs,
                    "idx": [round(float(v), 2) for v in ix.reindex(dates).to_numpy()], "r": rr})
    # 月末ごとの1か月の順位（種類ごと）
    me = pd.Series(dates, index=dates).groupby([dates.year, dates.month]).last().to_list()[-13:]
    for kind in {g["kind"] for g in out}:
        gs = [g for g in out if g["kind"] == kind]
        for g in gs:
            g["rank"] = []
        for d in me[1:]:
            i = list(dates).index(d)
            if i < 21:
                for g in gs:
                    g["rank"].append(None)
                continue
            vals = [(g["idx"][i] / g["idx"][i - 21] - 1, g) for g in gs]
            vals.sort(key=lambda z: -z[0])
            for k, (_, g) in enumerate(vals):
                g["rank"].append(k + 1)
    return {"dates": [str(d.date()) for d in dates], "rankDates": [str(d.date()) for d in me[1:]], "groups": out, "members": mem}


def recent_days(mkt: str, last_date: pd.Timestamp) -> list[str]:
    """直近の取引日（古い順、最後が last_date）。サイトの「合図の日」を出すのに使う。"""
    try:
        sch = calendar(mkt).schedule(start_date=last_date - pd.Timedelta(days=20), end_date=last_date)
        return [str(d.date()) for d in sch.index.normalize()][-10:]
    except Exception:  # noqa: BLE001
        return []


def finished_and_next(mkt: str, last_date: pd.Timestamp):
    """最新の足が引けているか、次の取引日。"""
    cal = calendar(mkt)
    sch = cal.schedule(start_date=last_date - pd.Timedelta(days=5), end_date=last_date + pd.Timedelta(days=20))
    now = pd.Timestamp.now(tz="UTC")
    row = sch[sch.index.normalize() == last_date.normalize()]
    closed = True
    if len(row):
        closed = now >= row["market_close"].iloc[0] + pd.Timedelta(minutes=20)
    nxt = sch.index[sch.index.normalize() > last_date.normalize()]
    return closed, (nxt[0] if len(nxt) else None)


# ───────────── 本体 ─────────────
def main(mkt: str) -> None:
    is_jp = mkt == "jp"
    uni = universe(mkt)
    print("universe", len(uni))

    # 指数など
    vix_t, vix = first_ok(["^VIX"])
    fgs = None
    if is_jp:
        idx_t, idx = topix()
        try:  # 基準を日経225にしたときの判定も一緒に作る（サイトの設定で切り替え）
            idx2_t, idx2 = nikkei()
        except Exception as e:  # noqa: BLE001
            print("nikkei failed", e, file=sys.stderr)
            idx2_t, idx2 = None, None
        _, iwf = first_ok(["IWF"], adjusted=True)
        _, iwd = first_ok(["IWD"], adjusted=True)
        ratio = (iwf["close"] / iwd["close"]).dropna()
        # 米国の今日の足がまだ引けていなければ外す
        us_closed, _ = finished_and_next("us", ratio.index[-1])
        if not us_closed:
            ratio = ratio.iloc[:-1]
        gv = A.gv_states(ratio)
        spy = None
    else:
        idx_t, idx = first_ok(["^GSPC"])
        idx2_t, idx2 = None, None
        _, spyd = first_ok(["SPY"])
        spy = spyd["close"]
        gv = None
        try:  # 恐怖指数（再現）：40 未満の日の合図は見送る（チャートの Decision Panel と同じ）
            import fg as FG
            fgs = FG.load()
            print("fear & greed", fgs.index[-1].date(), round(float(fgs.iloc[-1]), 1))
        except Exception as e:  # noqa: BLE001
            print("fear & greed failed", e, file=sys.stderr)
    vixc = vix["close"]
    print("index", idx_t, idx.index[-1].date())

    tick = {yahoo_ticker(mkt, str(c)): i for i, c in enumerate(uni["code"])}
    prices = download(list(tick))
    print("downloaded", len(prices))
    IPOD = {}
    try:   # v183：上場日の一覧と、日足がまだそろわない上場まもない銘柄の足（1時間足から）
        IPOD = IPO.listings(mkt, CACHE)
        now_ = pd.Timestamp.now().normalize()
        lk_ = {}
        for t, i in tick.items():
            q_ = IPOD.get(str(uni.iloc[i]["code"]))
            if q_ and (now_ - pd.Timestamp(q_["d"])).days <= 85:
                want = len(calendar(mkt).valid_days(q_["d"], str(now_.date())))
                if len(prices.get(t, ())) < want - 2:
                    lk_[t] = q_["d"]
        for t, h_ in IPO.hourly(list(lk_), "Asia/Tokyo" if is_jp else "America/New_York").items():
            h_ = h_[h_.index >= pd.Timestamp(lk_[t])]
            p_ = prices.get(t)
            prices[t] = h_ if p_ is None or not len(p_) else pd.concat([h_[~h_.index.isin(p_.index)], p_]).sort_index()
            print("ipo hourly", t, lk_[t], 0 if p_ is None else len(p_), "->", len(prices[t]))
    except Exception as e:  # noqa: BLE001
        print("ipo failed:", e, file=sys.stderr)

    # 計算する日＝いま引けている最後の取引日。Yahoo にその日の足がない銘柄・指数は、TradingView の今日の値で補う
    T0 = pd.Timestamp.now(tz="UTC")  # v127：データを取りに行った時刻（need_update.py が「確定前に作ったか」を見る）
    last_day = last_session(mkt)
    _, nxt = finished_and_next(mkt, last_day)
    lastdates = pd.Series([d.index[-1] for d in prices.values()]).value_counts()
    print("last dates (yahoo):", dict(list(lastdates.astype(int).items())[:4]))
    scan_mkt = "japan" if is_jp else "america"
    need = [str(uni.iloc[i]["tv"]) for t, i in tick.items() if t in prices and prices[t].index[-1] < last_day]
    idx_tv = {"TSE:TOPIX": "TSE:TOPIX", "1306.T": "TSE:1306", "^GSPC": "SP:SPX"}.get(idx_t)
    if idx.index[-1] < last_day and idx_tv:
        need.append(idx_tv)
    # 次の取引日の寄り付き後は TradingView の値が翌日のものになるので、補うのは寄り付き前だけ
    cal = calendar(mkt)
    sch = cal.schedule(start_date=last_day.date(), end_date=(last_day + pd.Timedelta(days=20)).date())
    nopen = sch[sch.index.normalize() > last_day]["market_open"]
    pre_open = not (len(nopen) and pd.Timestamp.now(tz="UTC") >= nopen.iloc[0])
    if not pre_open:
        need = []
    bars = scanner_bars(scan_mkt, need) if need else {}
    print("filled from tradingview:", len(bars), "of", len(need))
    if idx_tv:
        idx = fill_today(idx, last_day, bars.get(idx_tv))
    for t, i in tick.items():
        if t in prices:
            prices[t] = fill_today(prices[t], last_day, bars.get(str(uni.iloc[i]["tv"])))
    # v127：米国株は Yahoo の当日の出来高が引け後しばらく少なめ（2026-12 の計測：約9%の銘柄が昼ごろまで5〜10%少ない）。
    # TradingView の出来高は引けの約2時間後には確定し、Yahoo の確定値と同じだったので、当日の足の出来高は大きいほうを使う。
    if mkt == "us" and pre_open:
        have = {str(uni.iloc[i]["tv"]): t for t, i in tick.items()
                if t in prices and len(prices[t]) and prices[t].index[-1] == last_day}
        vb = scanner_bars(scan_mkt, [k for k in have if k not in bars])
        vb.update({k: v for k, v in bars.items() if k in have})
        nfix = 0
        for k, b in vb.items():
            df = prices[have[k]]
            yv = float(df["volume"].iloc[-1] or 0)
            if b[4] > yv:
                df.iloc[-1, df.columns.get_loc("volume")] = b[4]
                nfix += 1
        print("us volume raised from tradingview:", nfix, "of", len(vb))
    if idx.index[-1] < last_day:
        print("index has no bar for", last_day.date(), "-> use", idx.index[-1].date(), file=sys.stderr)
        last_day = idx.index[-1]
        _, nxt = finished_and_next(mkt, last_day)
    idx = idx[idx.index <= last_day]
    if idx2 is not None:
        if idx2.index[-1] < last_day:  # 日経225 の今日の足がまだ無いときは、日経225 の判定は前回のまま（作らない）
            print("nikkei has no bar for", last_day.date(), "-> skip nikkei rows", file=sys.stderr)
            idx2 = None
        else:
            idx2 = idx2[idx2.index <= last_day]
    print("compute day", last_day.date(), "nikkei rows:", idx2 is not None)
    try:   # v125：騰落レシオ（調べている全銘柄の値上がり数÷値下がり数、25日・10日。東証・NYSEの公表値とは銘柄が違う目安）
        cl_ = pd.DataFrame({t_: p_["close"] for t_, p_ in prices.items()}).sort_index()
        cl_ = cl_[cl_.index <= last_day].iloc[-320:]
        ch_ = cl_.diff()
        up_, dn_ = (ch_ > 0).sum(axis=1), (ch_ < 0).sum(axis=1)
        ok_ = cl_.notna().sum(axis=1) >= max(50, int(0.5 * cl_.shape[1]))
        up_, dn_ = up_[ok_], dn_[ok_]
        a25 = up_.rolling(25).sum() / dn_.rolling(25).sum().clip(lower=1) * 100
        a10 = up_.rolling(10).sum() / dn_.rolling(10).sum().clip(lower=1) * 100
        hist = a25.dropna().iloc[-250:]
        BREADTH[mkt] = {"a25": round(float(a25.iloc[-1]), 1), "a10": round(float(a10.iloc[-1]), 1),
                        "up": int(up_.iloc[-1]), "dn": int(dn_.iloc[-1]),
                        "h": [round(float(x), 1) for x in hist.to_numpy()], "hd": [str(d.date()) for d in hist.index[[0, -1]]]}
    except Exception as e:  # noqa: BLE001
        print("breadth failed", e, file=sys.stderr)

    MG = {}
    if is_jp:   # v126：銘柄別信用取引残高（JPX、毎営業日。data/margin_jp.json に margin.yml がためる）
        try:
            mj = json.load(open(os.path.join(CACHE, "margin_jp.json"), encoding="utf-8"))["days"]
            try:   # v134：過去分（インターネットアーカイブに残っている JPX のファイル。src/margin_hist.py）。毎日ためた分を優先
                mh = json.load(open(os.path.join(CACHE, "margin_hist_jp.json"), encoding="utf-8"))["days"]
                mj = {**mh, **mj}
            except Exception:  # noqa: BLE001
                pass
            MG = {k: mj[k] for k in sorted(mj)}
            import splits   # v173：信用残は申込日の株数。分割後の出来高と比べるので、今の株数に直す（分割の一覧は src/splits.py）
            for c_, ev_ in splits.read().items():
                for d_, r_ in ev_:
                    for k in MG:
                        if k < d_ and c_ in MG[k]:
                            MG[k][c_] = [None if x is None else round(x * r_) if i_ < 4 else float(f"{x / r_:.5g}") for i_, x in enumerate(MG[k][c_])]   # 4・5番目は平均建値（株数と逆に割る）
        except Exception as e:  # noqa: BLE001
            print("margin data missing", e, file=sys.stderr)
    MGD = list(MG)

    def margin_of(code: str):
        if not MGD:
            return None, None
        ser = [(d, MG[d][code]) for d in MGD if code in MG[d]]
        if not ser:
            return None, None
        d, v_ = ser[-1]
        s, b = v_[0], v_[1]
        ss, bs = (v_[2], v_[3]) if len(v_) >= 4 else (None, None)
        pq = next((v[4:6] for dd, v in reversed(ser) if len(v) >= 6 and (v[4] or v[5]) and (pd.Timestamp(d) - pd.Timestamp(dd)).days <= 6), None)   # v174：平均建値（売り・買い）
        prev = next((v for dd, v in reversed(ser[:-1]) if (pd.Timestamp(d) - pd.Timestamp(dd)).days >= 7), None)
        rec_ = {"d": d, "s": s, "b": b, "r": round(b / s, 2) if s > 0 else None, "bs": bs, "ss": ss,
                "bw": (b - prev[1]) if prev else None, "sw": (s - prev[0]) if prev else None}
        if pq:
            rec_["ps"], rec_["pb"] = pq
        p4 = next((v for dd, v in reversed(ser[:-1]) if (pd.Timestamp(d) - pd.Timestamp(dd)).days >= 26), None)   # v145：4週前（信用残のサイン）
        if p4:
            rec_["b4"], rec_["s4"] = p4[1], p4[0]
        lim = str((pd.Timestamp(d) - pd.Timedelta(days=400)).date())   # v134：日足（1年）に重ねるので1年余り
        return rec_, [[dd[2:].replace("-", ""), v[0], v[1]] + (v[4:6] if len(v) >= 6 and (v[4] or v[5]) else []) for dd, v in ser if dd >= lim]

    IXV, IXM = {}, {}   # v151：指数（TOPIX・日経225）の信用残＝構成銘柄の合計。出来高も構成銘柄の合計（出来高の何日分かに使う）
    rows = []
    rows2 = []  # 日経225 基準（日本株だけ）
    MSF = [None, None, None]
    JPXF = {}
    if is_jp:
        try:   # v131：JPX の日々公表銘柄・規制銘柄（src/margin_fetch.py が毎日取る）
            JPXF = json.load(open(os.path.join(CACHE, "jpx_flags.json"), encoding="utf-8")).get("f", {})
        except Exception:  # noqa: BLE001
            JPXF = {}
    REIT_US = set() if is_jp else scanner_us_realestate()
    MPIX = idx["close"] if is_jp else spy   # RS の相手（TOPIX・SPY）
    charts = {}
    charts_x = {}   # v128：見送りの銘柄のチャート
    for t, i in tick.items():
        df = prices.get(t)
        if df is None or len(df) == 0:  # 上場まもない銘柄も出す（200日線などが無い間は見送りになる）
            continue
        df = df[df.index <= last_day]
        if len(df) == 0 or df.index[-1] != last_day:  # 今日の足がない（売買停止・翌日上場など）
            continue
        try:
            full = A.compute(df, is_jp, idx, vixc, spy, gv, nxt, fgs)
            r = full.iloc[-1]
            if MSF[0] is None and len(full) >= 300 and full.index[-260:].equals(idx.index[idx.index <= last_day][-260:]):
                MSF[0] = full   # v129：環境のカードの推移（地合い①・G/V・底打ちレーダー・恐怖指数は銘柄によらない）
                MSF[2] = df
        except Exception as e:  # noqa: BLE001
            print("compute failed", t, e, file=sys.stderr)
            continue
        r2 = None
        if idx2 is not None:
            try:
                full2 = A.compute(df, is_jp, idx2, vixc, spy, gv, nxt, fgs)
                r2 = full2.iloc[-1]
                if MSF[2] is df:
                    MSF[1] = full2
            except Exception as e:  # noqa: BLE001
                print("compute (nikkei) failed", t, e, file=sys.stderr)
        u = uni.iloc[i]
        cl_ = float(df["close"].iloc[-1])
        shr = shares_jp(u, cl_) if is_jp else None
        _s = lambda k: u.get(k) if isinstance(u.get(k), str) else ""  # noqa: E731

        def to_rec(rr):
            rec = {"code": str(u["code"]), "name": _s("name"), "sector": _s("sector"), "idx": _s("idx"),
                   "sym": u["tv"], "seg": _s("seg"),
                   "mcap": _mcap(shr * cl_ if shr else u.get("mcap"), is_jp), "bars": int((df.index <= last_day).sum())}
            for k, v in rr.items():
                if isinstance(v, (float, np.floating)):
                    rec[k] = None if np.isnan(v) else round(float(v), 4)
                else:
                    rec[k] = int(v) if isinstance(v, (np.integer, np.bool_, bool, int)) else v
            rec.pop("fg", None)
            rec.pop("fgStop", None)
            return rec
        rec = to_rec(r)
        rec2 = to_rec(r2) if r2 is not None else None
        # 月足パラ（A パラボリック／B クラウドの中心／C クラウドの下限）が何か月目か。6年分の日足から作った月足で
        try:
            mp = A.month_states(df, nxt)
        except Exception:  # noqa: BLE001
            mp = None
        rec["mpA"], rec["mpB"], rec["mpC"] = (mp["A"], mp["B"], mp["C"]) if mp else (None, None, None)
        rec["mpAd"], rec["mpBd"] = (mp.get("Ad"), mp.get("Bd")) if mp else (None, None)  # 下向きになって何か月目か
        rec["mcN"] = mp.get("CL") if mp else None  # 月足雲が今の状態になって何か月目か
        try:   # v125：移動平均線乖離率（25日）と VCS（検証 research/ext_summary.md・ext2_port.md）
            c_ = df["close"].astype(float)
            rec["d25"] = round(float(c_.iloc[-1] / c_.iloc[-25:].mean() - 1) * 100, 1) if len(c_) >= 25 else None
            rec["u50"] = int(c_.iloc[-1] > c_.iloc[-50:].mean()) if len(c_) >= 50 else None   # v145：50日線の上か（信用残のサイン）
            v20 = B24.vol20(df)
            if v20:   # v163：平均の出来高（信用残が何日分か）。以前は「売買代金÷終値」で代えていて、値動きの大きい銘柄でチャート・検証とずれた
                rec["v20"] = v20
            # v150：判定のメモのサイン（research_signs と同じ定義）
            rec["h52"] = round(float(c_.iloc[-1] / c_.iloc[-252:].max()), 3) if len(c_) >= 120 else None
            if is_jp and len(c_) >= 63:
                rec["lo63"] = float(c_.iloc[-1] / c_.iloc[-63:].min())   # v192：朝の型 D 用（下の ASA.tag で使ったら消す）
            if len(c_) >= 150:
                m50_, m200_ = float(c_.iloc[-50:].mean()), float(c_.iloc[-200:].mean())
                rec["tmpl"], rec["u200"] = int(c_.iloc[-1] > m50_ > m200_), int(c_.iloc[-1] > m200_)
            # v140：乖離率（21日）が +2σ を超えた日が直近5日にあるか（research/md2s_summary.md：その合図を見送ると運用が良くなる。ご本人の判断で注意の表示だけ）
            rt_ = c_ / c_.rolling(21).mean() * 100 - 100
            hi_ = rt_.rolling(42).mean() + 2 * rt_.rolling(42).std()
            ex_ = (rt_ > hi_).iloc[-5:].to_numpy()
            rec["mdu"] = int(4 - max(i for i, x in enumerate(ex_) if x)) if ex_.any() else None   # 何日前か（0＝今日）
            vs = vcs_series(df)
            rec["vcs"], rec["vcs10"] = round(float(vs[-1])), round(float(vs[-10:].max()))
            if is_jp:   # v185：縮みのあとの上抜け（[何日前, その前の VCS の最大]。検証は日本株だけ合格。src/vcsb.py）
                vb_ = VCSB.ago(df, vcs_series, 1e8)
                if vb_:
                    rec["vb"] = list(vb_)
            # v131：SNS などでの過熱の代わりの印（research/heat_eval.md）：売買代金の急増（5日平均÷その前60日の中央値）×20日の騰落率。
            #   強＝3倍以上かつ+30%以上、弱＝2倍以上かつ+15%以上、-1＝勢いだけ（+30%以上だが売買代金は1.5倍未満）。直近10日でいちばん強いもの
            tv_ = c_ * df["volume"].astype(float)
            tvr_ = tv_.rolling(5).mean() / tv_.rolling(60, min_periods=40).median().shift(5).replace(0, np.nan)
            r20_ = c_ / c_.shift(20) - 1
            st_ = np.where((tvr_ >= 3) & (r20_ >= 0.30), 2, np.where((tvr_ >= 2) & (r20_ >= 0.15), 1, np.where((r20_ >= 0.30) & (tvr_ < 1.5), -1, 0)))
            rec["ht"] = int(st_[-10:].max()) if st_[-10:].max() > 0 else int(st_[-10:].min())
            rec["tvr"] = None if not (tvr_.iloc[-1] == tvr_.iloc[-1]) else round(float(tvr_.iloc[-1]), 1)
            rec["r20"] = None if not (r20_.iloc[-1] == r20_.iloc[-1]) else round(float(r20_.iloc[-1]) * 100, 1)
            if MPB.today(df, MPIX, is_jp) and not (rec["sector"] == "不動産業" if is_jp else str(rec["code"]) in REIT_US):
                rec["mpb"] = 1   # v190：Momentum Pullback（src/mompb.py。検証 research/mpb_eval.md）
            if is_jp and JPXF.get(str(rec["code"])):
                rec["jf"] = JPXF[str(rec["code"])]   # 日々公表銘柄（日）・規制銘柄（規）
        except Exception as e:  # noqa: BLE001
            print("d25/vcs failed", t, e, file=sys.stderr)
        try:   # v120：AVWAP の今の状態（表・絞り込み）
            av = avwap_state(df)
        except Exception as e:  # noqa: BLE001
            av = None
            print("avwap state failed", t, e, file=sys.stderr)
        if av and is_jp and av.get("hd"):   # v125：高値期日（前回高値の日に制度信用で買った建玉の返済期限）
            kd_ = kijitsu(pd.Timestamp(av["hd"]))
            if kd_ is not None:
                av["kd"] = str(kd_.date())
                av["kl"] = int((kd_ - last_day.normalize()).days)
        q_ = IPOD.get(str(rec["code"]))
        if q_ and not q_["x"]:   # v183：上場日と IPO base（上場後はじめてのベース。src/ipo.py）
            try:
                st = IPO.state(df, q_["d"])
                if st:
                    rec["ld"], rec["ipo"] = q_["d"], st
            except Exception as e:  # noqa: BLE001
                print("ipo state failed", t, e, file=sys.stderr)
        if (not is_jp) and "S&P500" in (rec.get("idx") or ""):
            IXM.setdefault("S&P500", set()).add(str(rec["code"]))
        if is_jp and rec.get("idx"):
            try:
                for nm_ in ("TOPIX", "日経225"):
                    if nm_ in rec["idx"]:
                        IXM.setdefault(nm_, set()).add(str(rec["code"]))
                        IXV.setdefault(nm_, []).append(df["volume"].astype(float).iloc[-300:])
            except Exception:  # noqa: BLE001
                pass
        if is_jp:
            mg_, mgs_ = margin_of(str(rec["code"]))
            if mg_:
                rec["mg"] = mg_
                if rec2 is not None:
                    rec2["mg"] = mg_
                MGS[str(rec["code"])] = mgs_
        if av:
            rec["av"] = av
            if rec2 is not None:
                rec2["av"] = av
        rows.append(rec)
        if rec2 is not None:
            for k in ("mpA", "mpB", "mpC", "mpAd", "mpBd", "mcN", "d25", "mdu", "vcs", "vcs10", "ht", "tvr", "r20", "jf", "u50", "h52", "tmpl", "u200", "v20", "ld", "ipo", "vb", "mpb"):   # v163：u50 などが日経225基準のデータに無く、信用の「手放しを検討」や一部のサインが出なかった
                rec2[k] = rec.get(k)
            rows2.append(rec2)
        # v128：見送りの銘柄もチャートを作る。見送り以外はこれまでどおり {mkt}_charts.json に、見送りは銘柄ごとのファイル（charts-{mkt} ブランチ）に
        if True:
            dst = charts if any((x.get("judge") or 0) >= 1 or (x.get("fj") or 0) >= 1 for x in (rec, rec2) if x) else charts_x
            try:
                sm = small_flags(df, shr, nxt)
                dst[rec["code"]] = chart_data(df, is_jp, sig=signal_days(full, small=sm))
                if sm is not None and (sx := small_days(full, sm)):
                    dst[rec["code"]]["sx"] = sx
                try:
                    inf: dict = {}
                    dst[rec["code"]]["sf"] = first_days(df, full, info=inf)
                    if inf:
                        for x in (rec, rec2):
                            if x is not None:
                                x["sgN"] = inf
                except Exception as e:  # noqa: BLE001
                    print("first days failed", t, e, file=sys.stderr)
            except Exception as e:  # noqa: BLE001
                print("chart failed", t, e, file=sys.stderr)

    # ★（日本株の優先）：買う候補（判定4）の銘柄だけ、月足を上場来で取って月足パラボリックを見る
    if is_jp:
        tmap = {str(uni.iloc[i]["tv"]): t for t, i in tick.items()}
        need_s = {r["sym"] for rs in (rows, rows2) for r in rs if r["judge"] == 4}
        mons = download([tmap[s] for s in need_s if s in tmap], period="max", interval="1mo") if need_s else {}
        stc = {}
        for s in need_s:
            t = tmap.get(s)
            stc[s] = (star_flag(prices[t][prices[t].index <= last_day], mons.get(t), last_day, nxt) if t else None) or {}
        for rs in (rows, rows2):
            cand = [r for r in rs if r["judge"] == 4]
            for r in cand:
                st = stc.get(r["sym"], {})
                r["star"] = st.get("A")  # 既定（A 月足パラボリック）
                r["starB"], r["starC"] = st.get("B"), st.get("C")
                if st:  # 判定4は上場来の月足で数え直す（★と列を一致させる）
                    r["mpA"], r["mpB"], r["mpC"] = st.get("An"), st.get("Bn"), st.get("Cn")
                if r["star"]:
                    r["judge"] = 5  # ★買う候補（既定の A）
            print("star A/B/C:", [sum(1 for r in cand if r.get(k)) for k in ("star", "starB", "starC")], "of", len(cand))
    rows.sort(key=lambda x: (-x["judge"], -(x["up"] or -99)))
    rows2.sort(key=lambda x: (-x["judge"], -(x["up"] or -99)))
    # 地合いの説明（指数の終値と200日線、底打ちレーダー、G/V）
    def market_series(idx_, fullm):
        """v129：環境のカードの1年の推移。d 日付、c 指数・b 200日線、vix、mk 地合い①、b16 底打ちレーダー、gv G/V の状態・gr G/V の比率、fg 恐怖指数"""
        try:
            ixc_ = idx_["close"][idx_.index <= last_day]
            D_ = ixc_.index[-250:]
            f2 = lambda s_, k=2: [None if not (x == x) else round(float(x), k) for x in s_.to_numpy()]  # noqa: E731
            o = {"d": [int(x.strftime("%y%m%d")) for x in D_], "c": f2(ixc_.reindex(D_)), "b": f2(ixc_.rolling(200).mean().reindex(D_)),
                 "vix": f2(vixc.reindex(D_, method="ffill"))}
            if fullm is not None:
                fm = fullm.reindex(D_)
                o["mk"] = [None if not (x == x) else int(x) for x in fm["mkt"].to_numpy()]
                if is_jp:
                    o["b16"] = [None if not (x == x) else int(x) for x in fm["b16"].to_numpy()]
                    o["gv"] = [None if not (x == x) else int(x) for x in fm["gv"].to_numpy()]
                elif "fg" in fm:
                    o["fg"] = f2(fm["fg"], 1)
            if is_jp:   # G/V の比率（IWF÷IWD）。日本の各日には前日の米国の値（判定と同じ）
                o["gr"] = f2(ratio.reindex(D_ - pd.Timedelta(days=1), method="ffill"), 4)
            if not is_jp and fgs is not None and "fg" not in o:
                o["fg"] = f2(fgs.reindex(D_, method="ffill"), 1)
            return o
        except Exception as e:  # noqa: BLE001
            print("market series failed", e, file=sys.stderr)
            return None

    def market_info(rows, idx, idx_t, name):
        ixc = idx["close"]
        m200 = ixc.rolling(200).mean().iloc[-1]
        any_row = rows[0] if rows else {}
        from fg import last_value, late_inputs
        fear, fear_d = last_value(fgs, last_day)
        return {
            "index": name,
            "indexTicker": idx_t,
            "indexClose": round(float(ixc.iloc[-1]), 2),
            "index200": round(float(m200), 2),
            "above200": bool(ixc.iloc[-1] > m200),
            "vix": round(float(vixc.iloc[-1]), 2),
            "b16": any_row.get("b16"),
            "gv": any_row.get("gv"),
            "gvName": A.GV_NAME.get(any_row.get("gv", 0), "") if is_jp else None,
            "gvD": getattr(A.gv_states, "last", None) if is_jp else None,   # v143：続いた日数・米国の日付・モメンタム
            "mktOK": any_row.get("mkt"),
            "fear": fear,
            "fearD": fear_d,   # 恐怖指数の値の日付（データの日付より古ければ、サイトに注意を出す）
            "fearLate": late_inputs(fgs, last_day),   # まだ届いていない材料（呼び名・最後の日付・何取引日ぶん古いか）
        }
    mkt_info = market_info(rows, idx, idx_t, "TOPIX" if is_jp else "S&P500")
    mkt_info["series"] = market_series(idx, MSF[0])
    try:  # v70：業種の強さ（行に順位、データに業種ランキング）
        sectors, smap = sector_strength(prices, tick, uni, last_day)
    except Exception as e:  # noqa: BLE001
        print("sector strength failed", e, file=sys.stderr)
        sectors, smap = [], {}
    for rs in (rows, rows2):
        for r in rs:
            m = smap.get(r.get("sector") or "")
            r["secR3"], r["secR1"] = (m["k3"], m["k1"]) if m else (None, None)
    crash = None
    if is_jp:   # v192：朝の型（src/asa.py。候補出し用で、有利とは確かめられていない）と、相場全体の急落（src/crash.py）
        try:
            ic_ = idx["close"][idx.index <= last_day].astype(float)
            print("asa types:", ASA.tag(rows, float(ic_.iloc[-1] / ic_.iloc[-2] - 1) * 100))
            k_ = {str(r["code"]): r["asa"] for r in rows if r.get("asa")}
            for r in rows2:
                if str(r["code"]) in k_:
                    r["asa"] = k_[str(r["code"])]
        except Exception as e:  # noqa: BLE001
            print("asa failed", e, file=sys.stderr)
        for r in rows:
            r.pop("lo63", None)
        try:
            if idx2 is not None:
                crash = CRASH.today(idx2)
        except Exception as e:  # noqa: BLE001
            print("crash failed", e, file=sys.stderr)
    themes, tk = [], {}
    try:  # v71：テーマの強さ（テーマランキング、行にテーマ名）
        fn = os.path.join(CACHE, f"themes_{mkt}.json")
        extra = {}
        if os.path.exists(fn):
            js = json.load(open(fn, encoding="utf-8"))
            need = sorted({yahoo_ticker(mkt, str(m["code"])) for th in js.get("themes", []) for m in th.get("members", [])} - set(prices))
            if need:  # 判定の対象外の銘柄（米国の小型株など）も、テーマの強さのためだけに株価を取る
                extra = download(need, period="1y")
                print("theme extra prices", len(need), len(extra))
            themes, tk = theme_strength(mkt, prices, tick, uni, last_day, extra)
            print("themes", len(themes))
    except Exception as e:  # noqa: BLE001
        print("theme strength failed", e, file=sys.stderr)
        themes, tk = [], {}
    themesN, tkN = [], {}
    if is_jp:   # v137：分野・テーマ(新)（data/themes_new_jp.json）も同じ作り方で強さの順位と各銘柄のテーマ
        try:
            fnN = os.path.join(CACHE, "themes_new_jp.json")
            if os.path.exists(fnN):
                jn = json.load(open(fnN, encoding="utf-8"))
                try:   # テーマ（ETF）と同じ名前は「（新）」を付けて分ける（テーマ・業種のページと同じ）
                    etfn = {t["name"] for t in json.load(open(os.path.join(CACHE, "themes_jp.json"), encoding="utf-8")).get("themes", [])}
                except Exception:  # noqa: BLE001
                    etfn = set()
                conv = {"themes": [{"name": th["t"] + ("（新）" if th["t"] in etfn else ""), "kind": fld, "members": [{"code": m["code"], "w": m.get("s", 0)} for m in th["members"]]}
                                   for fld, ths in jn.get("fields", {}).items() for th in ths]}
                themesN, tkN = theme_strength(mkt, prices, tick, uni, last_day, {}, js=conv, loo=False, light=True)
                print("themes(new)", len(themesN))
        except Exception as e:  # noqa: BLE001
            print("theme(new) strength failed", e, file=sys.stderr)
            themesN, tkN = [], {}
    kN = {t["name"]: t["k3"] for t in themesN}
    for rs in (rows, rows2):
        for r in rs:
            ts = sorted(tkN.get(str(r.get("code")), []), key=lambda z: -z[2])   # 有報での当てはまりの強い順
            r["thn"] = [t[0] for t in ts]
            ks = [kN[t[0]] for t in ts if t[0] in kN]
            r["thnR3"] = round(max(ks), 3) if ks else None
    kmap = {t["name"]: t["k3"] for t in themes}
    kmapA = {t["name"]: t.get("k3a") for t in themes}
    for rs in (rows, rows2):
        for r in rs:
            ts = sorted(tk.get(str(r.get("code")), []), key=lambda z: (not z[1], -z[2]))
            r["themes"] = [t[0] for t in ts]
            r["themesM"] = [t[0] for t in ts if t[1]]
            ks = [kmap[t[0]] for t in ts if t[1] and t[0] in kmap]
            r["thR3"] = max(ks) if ks else None
            lo = THEME_LOO.get(str(r.get("code")))
            r["thA3"] = round(lo, 3) if lo is not None else None  # v79：自分を除いた、入っているテーマのうちいちばん強いテーマの順位（絞り込み「強いテーマ」用）
    out = {
        "market": mkt,
        "date": str(last_day.date()),
        "updated": dt.datetime.now(JST).strftime("%Y-%m-%d %H:%M"),
        "built": T0.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "count": len(rows),
        "universe": len(uni),
        "counts": {str(j): sum(1 for x in rows if x["judge"] == j) for j in range(6)},
        "marketInfo": mkt_info,
        "breadth": BREADTH.get(mkt),
        **({"crash": crash} if crash else {}),
        "days": recent_days(mkt, last_day),
        "sectors": sectors,
        "themes": themes,
        "themesN": themesN,
        "themesNewEtf": (json.load(open(os.path.join(CACHE, "themes_new_etf_jp.json"), encoding="utf-8")).get("etfs", [])
                         if is_jp and os.path.exists(os.path.join(CACHE, "themes_new_etf_jp.json")) else []),
        "rows": rows,
    }
    with open(os.path.join(DOCS, f"{mkt}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
    if is_jp and rows2:  # 基準を日経225にしたときの判定（サイトの設定で切り替え）
        out2 = dict(out, count=len(rows2), counts={str(j): sum(1 for x in rows2 if x["judge"] == j) for j in range(6)},
                    marketInfo=dict(market_info(rows2, idx2, idx2_t, "日経225"), series=market_series(idx2, MSF[1])), rows=rows2)
        with open(os.path.join(DOCS, f"{mkt}_n225.json"), "w", encoding="utf-8") as f:
            json.dump(out2, f, ensure_ascii=False, separators=(",", ":"))
        print("n225 counts", out2["counts"])
    try:  # v124：テーマ・業種のページ用（docs/data/{mkt}_groups.json、ページを開いたときだけ読む）
        names_ = {str(c): (n if isinstance(n, str) else "") for c, n in zip(uni["code"], uni.get("name", pd.Series(dtype=str)))}
        groups = []
        fn = os.path.join(CACHE, f"themes_{mkt}.json")
        if os.path.exists(fn):
            for th in json.load(open(fn, encoding="utf-8")).get("themes", []):
                cs = [str(m["code"]) for m in th.get("members", []) if mkt != "jp" or str(m["code"]) in names_]
                groups.append((th["name"], "テーマ", cs))
        NEWF = {}   # v135：分野・テーマ(新)（有報の事業の内容から判定。data/themes_new_jp.json、src/themes_new.py）
        fn2 = os.path.join(CACHE, f"themes_new_{mkt}.json")
        if os.path.exists(fn2):
            used = {g[0] for g in groups}
            for fld, ths in json.load(open(fn2, encoding="utf-8")).get("fields", {}).items():
                for th in ths:
                    nm = th["t"] if th["t"] not in used else th["t"] + "（新）"
                    cs = [str(m["code"]) for m in th.get("members", []) if str(m["code"]) in names_]
                    groups.append((nm, "新テーマ", cs))
                    NEWF[nm] = fld
                    used.add(nm)
        secs: dict = {}
        for r in rows:
            if r.get("sector"):
                secs.setdefault(r["sector"], []).append(str(r["code"]))
        tvs = {}
        for s, cs in secs.items():  # 業種は売買代金の上位60銘柄（多すぎると重いので）
            def tv_(c):
                p = prices.get(yahoo_ticker(mkt, c))
                return float((p["close"] * p["volume"]).iloc[-20:].mean()) if p is not None and len(p) >= 20 else 0.0
            groups.append((s, "業種", sorted(cs, key=tv_, reverse=True)[:60]))

        def getp(c):
            t_ = yahoo_ticker(mkt, c)
            return prices.get(t_) if t_ in prices else extra.get(t_)
        try:   # v155：「地図」のページと、各銘柄の売買代金の増え方
            mp_, att_ = map_data(prices, tick, uni, last_day, groups, getp, lambda u: str(u["code"]))
            for rs in (rows, rows2):
                for r in rs:
                    r["att"] = att_.get(str(r["code"]))
            mp_["att"] = att_   # v156：地図のファイルだけで銘柄の地図も描けるようにする
            with open(os.path.join(DOCS, f"{mkt}_map.json"), "w", encoding="utf-8") as f:
                json.dump(mp_, f, ensure_ascii=False, separators=(",", ":"))
            with open(os.path.join(DOCS, f"{mkt}.json"), "w", encoding="utf-8") as f:   # 銘柄の一覧はこの前に保存しているので、att を入れて保存し直す
                json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
            if is_jp and rows2:
                with open(os.path.join(DOCS, f"{mkt}_n225.json"), "w", encoding="utf-8") as f:
                    json.dump(out2, f, ensure_ascii=False, separators=(",", ":"))
            print("map", mp_["date"], {k: len(v) for k, v in mp_["kinds"].items()}, "att", len(att_))
        except Exception as e:  # noqa: BLE001
            print("map failed", repr(e), file=sys.stderr)
        gp = group_pages(groups, getp, names_, last_day)
        if gp:
            gp["market"], gp["date"] = mkt, str(last_day.date())
            for g in gp["groups"]:
                if g["kind"] == "新テーマ":
                    g["f"] = NEWF.get(g["name"], "")
            with open(os.path.join(DOCS, f"{mkt}_groups.json"), "w", encoding="utf-8") as f:
                json.dump(gp, f, ensure_ascii=False, separators=(",", ":"))
            IXC = {}   # v131：環境のカードの指数（TOPIX・日経225・S&P500）にマウスを乗せたときのチャート（各銘柄と同じもの）
            for nm_, df_ in ((("TOPIX" if is_jp else "S&P500"), idx), ("日経225", idx2 if is_jp else None)):
                if df_ is not None:
                    try:
                        IXC[nm_] = chart_data(df_[df_.index <= last_day], False, stock=False)
                        if (not is_jp) and IXM.get(nm_):   # v151：S&P500 の空売り残高＝構成銘柄の合計（FINRA、月2回。data/si_us.json）
                            try:
                                si_ = json.load(open(os.path.join(CACHE, "si_us.json"), encoding="utf-8"))
                                mem = IXM[nm_]
                                cnt = {d: sum(1 for c in mem if c in si_[d]) for d in si_}
                                mx = max(cnt.values()) if cnt else 0
                                ser_ = []
                                for d in sorted(si_):
                                    if cnt[d] < 0.9 * mx:
                                        continue
                                    hit = [si_[d][c] for c in mem if c in si_[d]]
                                    ser_.append([d[2:].replace("-", ""), int(sum(v[0] for v in hit)), int(sum(v[1] for v in hit))])
                                if ser_:
                                    IXC[nm_]["si"] = ser_
                                    IXC[nm_]["ixn"] = f"{nm_}の構成銘柄（{len(mem)}）の合計"
                            except Exception as e:  # noqa: BLE001
                                print("short interest missing", e, file=sys.stderr)
                        if is_jp and MGD and IXM.get(nm_):   # v151：指数の信用残（構成銘柄の合計。9割以上の銘柄に数字がある日だけ）
                            mem = IXM[nm_]
                            cnt = {d: sum(1 for c in mem if c in MG[d]) for d in MGD}
                            mx = max(cnt.values()) if cnt else 0
                            lim_ = str((last_day - pd.Timedelta(days=400)).date())
                            ser_ = []
                            for d in MGD:
                                if d < lim_ or cnt[d] < 0.9 * mx:
                                    continue
                                ss_ = sum(MG[d][c][0] for c in mem if c in MG[d])
                                bb_ = sum(MG[d][c][1] for c in mem if c in MG[d])
                                ser_.append([d[2:].replace("-", ""), int(ss_), int(bb_)])
                            IXC[nm_]["mg"] = ser_
                            IXC[nm_]["ix"] = 1
                            IXC[nm_]["ixn"] = f"{nm_}の構成銘柄（{len(mem)}）の合計"
                            if IXV.get(nm_):
                                vv_ = pd.concat(IXV[nm_], axis=1).sum(axis=1, min_count=1)
                                D_t = pd.to_datetime([f"20{x:06d}" for x in IXC[nm_]["t"]], format="%Y%m%d")
                                IXC[nm_]["mv"] = [None if not (x == x) else int(x) for x in vv_.reindex(D_t).to_numpy()]
                    except Exception as e:  # noqa: BLE001
                        print("index chart failed", nm_, e, file=sys.stderr)
            if GCH:   # v129：ランキングのテーマ・業種にマウスを乗せたときのチャート。市場の指数（TOPIX・S&P500）を同じ日から重ねて比べる
                t0_ = next(iter(GCH.values()))["t"]
                D_ = pd.to_datetime([f"20{x:06d}" for x in t0_], format="%Y%m%d")
                bm_ = idx["close"].reindex(D_, method="ffill")
                with open(os.path.join(DOCS, f"{mkt}_gcharts.json"), "w", encoding="utf-8") as f:
                    json.dump({"date": str(last_day.date()), "bmName": "TOPIX" if is_jp else "S&P500",
                               "bm": [None if not (x == x) else round(float(x), 2) for x in bm_.to_numpy()], "charts": GCH, "ix": IXC},
                              f, ensure_ascii=False, separators=(",", ":"))
                print("group charts", len(GCH))
            print("groups page", len(gp["groups"]), "members", len(gp["members"]))
    except Exception as e:  # noqa: BLE001
        print("groups page failed", e, file=sys.stderr)
    # v78：業種・テーマランキングのリーダー・資金の中心の銘柄にもチャート（ランキングでマウスを乗せたとき）
    rk_codes = {str(l["code"]) for x in sectors for l in x.get("lead", [])} | \
               {str(l["code"]) for x in themes for k in ("lead", "big") for l in x.get(k, [])}
    for code in sorted(rk_codes - set(charts)):
        if code in charts_x:
            charts[code] = charts_x.pop(code)
            continue
        p = prices.get(yahoo_ticker(mkt, code))
        if p is None:
            continue
        try:
            pp = p[p.index <= last_day]
            try:
                fr = A.compute(pp, is_jp, idx, vixc, spy, gv, nxt, fgs)
                sm = small_flags(pp, shares_jp(uni.iloc[tick[yahoo_ticker(mkt, code)]], float(pp["close"].iloc[-1])), nxt) \
                    if is_jp and yahoo_ticker(mkt, code) in tick else None
                sg, sf = signal_days(fr, small=sm), first_days(pp, fr)
                sx = small_days(fr, sm) if sm is not None else []
            except Exception:  # noqa: BLE001
                sg, sf, sx = None, None, []
            charts[code] = chart_data(pp, is_jp, sig=sg)
            if sf is not None:
                charts[code]["sf"] = sf
            if sx:
                charts[code]["sx"] = sx
        except Exception as e:  # noqa: BLE001
            print("rank chart failed", code, e, file=sys.stderr)
    for code_, ch_ in list(charts.items()) + list(charts_x.items()):   # v126：信用残の推移（チャートの下に小さく）
        if code_ in MGS and MGS[code_]:
            ch_["mg"] = MGS[code_]
    # v128：見送りの銘柄のチャートは1銘柄1ファイル（マウスを乗せたときにその銘柄だけ読む）。build/ はリポジトリに入れず、ワークフローが charts-{mkt} ブランチに置く
    xdir = os.path.join(ROOT, "build", "charts", mkt)
    if os.path.isdir(xdir):
        shutil.rmtree(xdir)
    os.makedirs(xdir, exist_ok=True)
    for code_, ch_ in charts_x.items():
        with open(os.path.join(xdir, f"{code_}.json"), "w", encoding="utf-8") as f:
            json.dump({"date": out["date"], "c": ch_}, f, separators=(",", ":"))
    print("charts (見送り) files", len(charts_x))
    with open(os.path.join(DOCS, f"{mkt}_charts.json"), "w", encoding="utf-8") as f:  # サイトのチャート（マウスを乗せたときだけ読む）
        json.dump({"date": out["date"], "charts": charts}, f, separators=(",", ":"))
    print("charts", len(charts))
    # 判定の履歴（日付ごとの件数）
    hist_fn = os.path.join(DOCS, f"{mkt}_history.json")
    hist = json.load(open(hist_fn, encoding="utf-8")) if os.path.exists(hist_fn) else []
    hist = [h for h in hist if h["date"] != out["date"]] + [{"date": out["date"], "counts": out["counts"],
                                                            "top": [x["code"] for x in rows if x["judge"] >= 3][:30]}]
    with open(hist_fn, "w", encoding="utf-8") as f:
        json.dump(hist[-120:], f, ensure_ascii=False, separators=(",", ":"))
    print("done", mkt, out["date"], out["counts"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "jp")
