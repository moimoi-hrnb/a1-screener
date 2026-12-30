"""J-Quants（ご本人の契約）で一括取得できるデータの一覧：種類・期間・ファイル数・大きさだけを出す。中身は取らない・保存しない"""
import os
import sys
import time

import requests

KEY = os.environ["JQUANTS_API_KEY"].strip()
EP = ["/equities/master", "/equities/bars/daily", "/equities/valuation", "/fins/summary", "/equities/earnings-calendar", "/equities/investor-types", "/indices/bars/daily/topix", "/indices/bars/daily",
      "/derivatives/bars/daily/options/225", "/derivatives/bars/daily/futures", "/derivatives/bars/daily/options", "/markets/margin-interest", "/markets/short-ratio",
      "/markets/short-sale-report", "/markets/margin-alert", "/markets/breakdown", "/markets/calendar", "/fins/dividend", "/fins/details", "/equities/bars/minute", "/equities/trades"]
for ep in EP:
    for i in range(5):
        r = requests.get("https://api.jquants.com/v2/bulk/list", params={"endpoint": ep}, headers={"x-api-key": KEY}, timeout=60)
        if r.status_code != 429:
            break
        time.sleep(20 * (i + 1))
    if r.status_code != 200:
        print(ep, "status", r.status_code, r.text[:160].replace(KEY, "***"))
    else:
        L = r.json().get("data") or []
        k = sorted(str(x.get("Key") or x.get("key")) for x in L)
        sz = sum(float(x.get("Size") or x.get("size") or 0) for x in L)
        print(ep, len(L), "files", round(sz / 1e6, 1), "MB", k[0] if k else "", k[-1] if k else "", list(L[0]) if L else "")
    sys.stdout.flush()
    time.sleep(1.5)
