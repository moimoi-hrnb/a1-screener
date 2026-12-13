"""JPX の銘柄別信用取引残高の過去ファイルがどこまで取れるか（3回目：英語のページ・ディレクトリも調べる）。"""
import datetime as dt
import json
import os
import re
import time

import requests

H = {"User-Agent": "Mozilla/5.0"}
log = {"pages": {}, "dirs": {}}


def get(u):
    try:
        r = requests.get(u, headers=H, timeout=30, stream=True)
        head = next(r.iter_content(8), b"")
        r.close()
        return r.status_code, head[:5].decode("latin1")
    except Exception as e:  # noqa: BLE001
        return None, str(e)[:60]


# 1. 信用取引残高のページに載っているファイル（日本語・英語）
for u in ["https://www.jpx.co.jp/markets/statistics-equities/margin/index.html",
          "https://www.jpx.co.jp/markets/statistics-equities/margin/05.html",
          "https://www.jpx.co.jp/english/markets/statistics-equities/margin/index.html",
          "https://www.jpx.co.jp/english/markets/statistics-equities/margin/05.html"]:
    try:
        t = requests.get(u, headers=H, timeout=30).text
        links = sorted(set(re.findall(r'href="([^"]+\.(?:pdf|xls|xlsx|csv|zip))"', t)))
        log["pages"][u] = links[:400]
        print(u, len(links), links[:6], links[-6:], flush=True)
    except Exception as e:  # noqa: BLE001
        print(u, e)
dirs = sorted({l.rsplit("/", 1)[0] for v in log["pages"].values() for l in v})
print("dirs", dirs)
# 2. 2026-09-25 以降の日々のファイル（全銘柄 mtall・日々公表 mtdaily）が、どのディレクトリに残っているか
days = []
d = dt.date(2026, 9, 24)
while d <= dt.date(2026, 12, 12):
    if d.weekday() < 5:
        days.append(d)
    d += dt.timedelta(days=1)
for base in dirs:
    full = "https://www.jpx.co.jp" + base + "/" if base.startswith("/") else base + "/"
    res = {}
    for kind in ("mtall", "mtdaily"):
        ok = []
        for x in days[::3] + days[-6:]:
            s = get(full + f"{x:%Y%m%d}_{kind}.pdf")
            if s[0] == 200 and s[1].startswith("%PDF"):
                ok.append(str(x))
            time.sleep(0.05)
        res[kind] = ok
    log["dirs"][full] = res
    print(full, {k: (len(v), v[:2], v[-2:]) for k, v in res.items()}, flush=True)
os.makedirs("research/margin", exist_ok=True)
json.dump(log, open("research/margin/probe.json", "w"), indent=1, ensure_ascii=False)
