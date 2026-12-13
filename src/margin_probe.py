"""JPX の銘柄別信用取引残高（週末：syumatsuYYYYMMDD00.pdf、2026年9月から日々：YYYYMMDD_mtall.pdf）が、過去どこまで取れるかを調べる（2回目：GET で中身まで確かめる）。"""
import datetime as dt
import json
import os
import time

import requests

B = "https://www.jpx.co.jp/markets/statistics-equities/margin/tvdivq0000001rnl-att/"
H = {"User-Agent": "a1-screener-research"}
log = {}


def get(u):
    try:
        r = requests.get(u, headers=H, timeout=30, stream=True)
        head = next(r.iter_content(8), b"")
        r.close()
        return r.status_code, r.headers.get("content-type", ""), head[:5].decode("latin1")
    except Exception as e:  # noqa: BLE001
        return None, str(e)[:80], ""


for name in ["syumatsu2024042600.pdf", "syumatsu2025122600.pdf", "syumatsu2026091800.pdf", "syumatsu2026091100.pdf", "20261210_mtall.pdf"]:
    log[name] = get(B + name)
    print(name, log[name], flush=True)
found = []
d = dt.date(2010, 1, 1)
while d < dt.date(2026, 9, 20):
    if d.weekday() == 4:
        for back in range(0, 3):
            x = d - dt.timedelta(days=back)
            s = get(B + f"syumatsu{x:%Y%m%d}00.pdf")
            if s[0] == 200 and s[2].startswith("%PDF"):
                found.append(str(x))
                break
            time.sleep(0.1)
        d += dt.timedelta(days=7 if d.year >= 2020 else 91)
    else:
        d += dt.timedelta(days=1)
log["found_weekly"] = found
os.makedirs("research/margin", exist_ok=True)
json.dump(log, open("research/margin/probe.json", "w"), indent=1)
print(len(found), found[:5], found[-5:])
