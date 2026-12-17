"""v151：米国株の空売り残高（short interest、FINRA の consolidatedShortInterest、鍵なしの Query API）。
月2回（月の半ばと月末の決済日）。2022年6月から全取引所の銘柄がそろう。
S&P500・NDX100 の構成銘柄（data/universe_us.csv）だけを data/si_us.json に {決済日: {銘柄: [空売り残高, 1日の平均出来高]}} でためる。
新しい決済日だけを取りに行く（直近2回は訂正があるので取り直す）。出典：FINRA（非商用・出典を明記）
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "si_us.json")
URL = "https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest"
H = {"Content-Type": "application/json", "Accept": "application/json"}
START = "2022-06-01"


def post(body):
    for i in range(5):
        try:
            r = requests.post(URL, headers=H, data=json.dumps(body), timeout=90)
            if r.status_code == 200:
                return r.json()
            print("status", r.status_code, r.text[:200], file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            print("error", e, file=sys.stderr)
        time.sleep(10 * (i + 1))
    return None


def main():
    mem = {u["code"] for u in csv.DictReader(open(os.path.join(ROOT, "data", "universe_us.csv"), encoding="utf-8")) if u.get("idx")}
    try:
        js = json.load(open(OUT, encoding="utf-8"))
    except (OSError, ValueError):
        js = {}
    # 決済日の一覧（AAPL の履歴から）
    h = post({"limit": 5000, "fields": ["settlementDate"], "compareFilters": [{"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": "AAPL"}]}) or []
    dates = sorted({x["settlementDate"] for x in h if x.get("settlementDate", "") >= START})
    have = sorted(js)
    todo = [d for d in dates if d not in js] + [d for d in have[-2:] if d in dates]
    print("dates", len(dates), "have", len(have), "todo", len(todo), flush=True)
    for d in todo:
        rec, off = {}, 0
        while True:
            page = post({"limit": 5000, "offset": off, "fields": ["symbolCode", "currentShortPositionQuantity", "averageDailyVolumeQuantity"],
                         "compareFilters": [{"compareType": "EQUAL", "fieldName": "settlementDate", "fieldValue": d}]})
            if page is None:
                break
            for x in page:
                s = x.get("symbolCode")
                if s in mem:
                    rec[s] = [int(x.get("currentShortPositionQuantity") or 0), int(x.get("averageDailyVolumeQuantity") or 0)]
            if len(page) < 5000:
                break
            off += 5000
            time.sleep(1)
        if len(rec) >= 0.8 * len(mem):
            js[d] = rec
        print(d, len(rec), flush=True)
        time.sleep(1)
    json.dump({k: js[k] for k in sorted(js)}, open(OUT, "w", encoding="utf-8"), separators=(",", ":"))
    print("saved", len(js), "dates")


if __name__ == "__main__":
    main()
