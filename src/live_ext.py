"""v186：米国株の時間外（プレマーケット・アフターマーケット）の値段（Yahoo Finance、約20分遅れ）。
場中の値段（live.py）と同じ銘柄（判定の付いた銘柄）だけ取り、サイトの「時間外」の列に使う。
出力：build/live/us_ext.json = {"d": 取引日, "s": "pre"/"post", "j": "M/D HH:MM"（最後の売買の日本時間）, "e": 出すのをやめる時刻（UNIX 秒）, "p": {コード: [値段, 比べる終値からの％]}}
比べる終値：プレ＝前の取引日の終値、アフター＝その日の終値。時間外の売買が無い銘柄は入れない。
日本株の夜間PTSは、運営会社（ジャパンネクスト証券）の規約で転載に同意が要るため取らない（サイトはリンクだけ）。
→ Actions が orphan ブランチ live-ext に置く（場中の live と同時に動くことがあるので、ブランチを分ける）"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NY, JST = ZoneInfo("America/New_York"), ZoneInfo("Asia/Tokyo")
OPEN, CLOSE, END = dt.time(9, 30), dt.time(16, 0), dt.time(20, 0)


def session(now: dt.datetime):
    """今（ニューヨーク時間）の時間外の区分。終わった直後（約20分遅れの分）はまだ取る。時間外でなければ None"""
    if now.weekday() >= 5:
        return None
    t = now.time()
    if dt.time(4, 0) <= t < OPEN:
        return "pre"
    return "post" if CLOSE <= t < dt.time(20, 40) else None


def expire(s: str, day: dt.date) -> int:
    """プレは通常取引が始まるまで。アフターは次の取引日のプレが出るまで（連休でも残るよう長め。新しい日の値段が出れば、サイトが先に消す）"""
    at = dt.datetime.combine(day, OPEN, NY) if s == "pre" else dt.datetime.combine(day + dt.timedelta(days=3 if day.weekday() == 4 else 1), OPEN, NY)
    return int(at.timestamp())


def quote(m5: pd.Series, dd: pd.Series, s: str, day: dt.date):
    """5分足の終値（ニューヨーク時間）と日足の終値 → (値段, ％, 最後の足の時刻)。その区分の売買が無ければ None"""
    lo, hi = (dt.time(4, 0), OPEN) if s == "pre" else (CLOSE, END)
    a = m5.dropna()
    a = a[[x.date() == day and lo <= x.time() < hi for x in a.index]]
    b = dd.dropna()
    bd = [x.date() for x in pd.to_datetime(b.index)]
    b = b[[x < day if s == "pre" else x == day for x in bd]]
    if not len(a) or not len(b) or not b.iloc[-1] > 0:
        return None
    p, base = float(a.iloc[-1]), float(b.iloc[-1])
    return round(p, 2), round((p / base - 1) * 100, 2), a.index[-1]


def main(force: str = ""):
    import yfinance as yf
    now = dt.datetime.now(NY)
    s = force or session(now)
    if not s:
        print("時間外ではない", now)
        return
    js = json.load(open(os.path.join(ROOT, "docs", "data", "us.json"), encoding="utf-8"))
    tick = {str(r["code"]).replace(".", "-"): str(r["code"]) for r in js["rows"]
            if (r.get("judge") or 0) >= 1 or (r.get("fj") or 0) >= 1 or (r.get("ipo") or {}).get("s") == "base" or (r.get("ipo") or {}).get("ago", 99) <= 5}
    if not tick:
        return
    m5 = yf.download(list(tick), period="5d" if force else "1d", interval="5m", prepost=True, auto_adjust=False, group_by="ticker", threads=True, progress=False)
    dd = yf.download(list(tick), period="10d", interval="1d", auto_adjust=False, group_by="ticker", threads=True, progress=False)
    if not len(m5):
        return
    m5.index = m5.index.tz_convert(NY)
    day = m5.index[-1].date()
    if day != now.date() and not force:   # 休場日
        print("今日の売買が無い", day)
        return
    out, last = {}, None
    for t, code in tick.items():
        try:
            q = quote(m5[t]["Close"], dd[t]["Close"], s, day)
        except KeyError:
            continue
        if q:
            out[code] = [q[0], q[1]]
            last = q[2] if last is None or q[2] > last else last
    print("us", s, day, last, f"{len(out)}/{len(tick)}")
    if not out:
        return
    j = last.tz_convert(JST)
    os.makedirs(os.path.join(ROOT, "build", "live"), exist_ok=True)
    json.dump({"d": str(day), "s": s, "j": f"{j.month}/{j.day} {j:%H:%M}", "e": expire(s, day), "p": out},
              open(os.path.join(ROOT, "build", "live", "us_ext.json"), "w"), separators=(",", ":"))


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "")
    except Exception as e:  # noqa: BLE001
        print("live_ext failed", e, file=sys.stderr)
