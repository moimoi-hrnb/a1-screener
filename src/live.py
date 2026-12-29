"""v142：場中の今の値段（約20分遅れ、Yahoo Finance）を、判定の付いた銘柄（見送り以外と、見送り（参考）の合図）だけ取る。
サイトの「今の騰落率」の列に使う（判定の確からしさを場中に確かめるため）。
出力：build/live/{mkt}_live.json = {"d": 取引日, "t": "HH:MM"（その市場の時刻）, "p": {コード: [今の値段, 前日比％]}}
→ Actions が orphan ブランチ live に置く（main の履歴を増やさない・サイトの再公開もしない）"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import zoneinfo

import pandas as pd
import yfinance as yf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TZ = {"jp": "Asia/Tokyo", "us": "America/New_York"}


def main(mkt):
    js = json.load(open(os.path.join(ROOT, "docs", "data", f"{mkt}.json"), encoding="utf-8"))
    rows = [r for r in js["rows"] if (r.get("judge") or 0) >= 1 or (r.get("fj") or 0) >= 1 or (r.get("ipo") or {}).get("s") == "base" or (r.get("ipo") or {}).get("ago", 99) <= 5]
    sfx = ".T" if mkt == "jp" else ""
    tick = {(str(r["code"]).replace(".", "-") if mkt == "us" else f"{r['code']}{sfx}"): str(r["code"]) for r in rows}
    if not tick:
        return
    out = {"p": {}}
    m5 = yf.download(list(tick), period="1d", interval="5m", auto_adjust=False, group_by="ticker", threads=True, progress=False)
    dd = yf.download(list(tick), period="7d", interval="1d", auto_adjust=False, group_by="ticker", threads=True, progress=False)
    tz = zoneinfo.ZoneInfo(TZ[mkt])
    last_t = None
    for t, code in tick.items():
        try:
            a = (m5[t] if isinstance(m5.columns, pd.MultiIndex) else m5)["Close"].dropna()
            b = (dd[t] if isinstance(dd.columns, pd.MultiIndex) else dd)["Close"].dropna()
        except KeyError:
            continue
        if not len(a) or len(b) < 2:
            continue
        ts = a.index[-1].tz_convert(tz) if a.index.tz is not None else a.index[-1]
        day = ts.date()
        bd = [x.date() for x in pd.to_datetime(b.index)]
        prev = float(b.iloc[-2]) if bd[-1] == day else float(b.iloc[-1])   # 前の取引日の終値
        p = float(a.iloc[-1])
        out["p"][code] = [round(p, 2), round((p / prev - 1) * 100, 2)]
        if last_t is None or ts > last_t:
            last_t = ts
    if last_t is None:
        return
    out["d"], out["t"] = str(last_t.date()), last_t.strftime("%H:%M")
    os.makedirs(os.path.join(ROOT, "build", "live"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "build", "live", f"{mkt}_live.json"), "w"), separators=(",", ":"))
    print(mkt, out["d"], out["t"], len(out["p"]))


if __name__ == "__main__":
    for m in (sys.argv[1:] or ["jp"]):
        try:
            main(m)
        except Exception as e:  # noqa: BLE001
            print("live failed", m, e, file=sys.stderr)
