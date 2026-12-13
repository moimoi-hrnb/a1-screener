"""JPX の銘柄別信用取引残高（週末：syumatsuYYYYMMDD00.pdf、2026年9月から日々：YYYYMMDD_mtall.pdf）が、過去どこまで取れるかを調べる。"""
import datetime as dt
import json
import os
import time

import requests

B = "https://www.jpx.co.jp/markets/statistics-equities/margin/tvdivq0000001rnl-att/"
H = {"User-Agent": "a1-screener-research"}
out = {}
d = dt.date(2008, 1, 4)
while d < dt.date(2026, 12, 12):
    ok = None
    for back in range(0, 4):  # 金曜が休みなら前の日
        x = d - dt.timedelta(days=back)
        u = B + f"syumatsu{x:%Y%m%d}00.pdf"
        try:
            r = requests.head(u, headers=H, timeout=20, allow_redirects=True)
            if r.status_code == 200 and "pdf" in r.headers.get("content-type", ""):
                ok = u
                break
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.15)
    out[str(d)] = ok
    d += dt.timedelta(days=28 if d.year < 2023 else 7)
for x in [dt.date(2026, 9, 18) + dt.timedelta(days=i) for i in range(0, 90)]:
    u = B + f"{x:%Y%m%d}_mtall.pdf"
    try:
        r = requests.head(u, headers=H, timeout=20)
        if r.status_code == 200:
            out["daily " + str(x)] = u
    except Exception:  # noqa: BLE001
        pass
os.makedirs("research/margin", exist_ok=True)
json.dump(out, open("research/margin/probe.json", "w"), indent=1)
have = [k for k, v in out.items() if v]
print(len(out), "checked,", len(have), "found; first", have[:3], "last", have[-3:])
