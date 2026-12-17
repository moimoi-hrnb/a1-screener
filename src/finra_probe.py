"""v151 下調べ：FINRA の Query API（空売り残高＝short interest）が鍵なしで取れるか。ログは件数と列名だけ"""
import json

import requests

H = {"Content-Type": "application/json", "Accept": "application/json"}
for ds in ("consolidatedShortInterest", "EquityShortInterest"):
    url = f"https://api.finra.org/data/group/otcMarket/name/{ds}"
    try:
        r = requests.post(url, headers=H, data=json.dumps({"limit": 5, "compareFilters": [{"compareType": "EQUAL", "fieldName": "symbolCode", "fieldValue": "AAPL"}]}), timeout=30)
        print(ds, "status", r.status_code, r.headers.get("content-type"), len(r.text))
        try:
            js = r.json()
            if isinstance(js, list) and js:
                print("  columns", sorted(js[0].keys()))
                print("  dates", [x.get("settlementDate") for x in js])
            else:
                print("  body", str(js)[:300])
        except Exception:  # noqa: BLE001
            print("  text", r.text[:300])
    except Exception as e:  # noqa: BLE001
        print(ds, "error", e)
try:
    r = requests.post("https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest", headers=H,
                      data=json.dumps({"limit": 5000, "fields": ["symbolCode", "settlementDate", "currentShortPositionQuantity", "averageDailyVolumeQuantity"],
                                       "sortFields": ["-settlementDate"]}), timeout=60)
    js = r.json()
    print("bulk", r.status_code, len(js) if isinstance(js, list) else str(js)[:200], "record-total", r.headers.get("record-total"))
    if isinstance(js, list) and js:
        print("  latest", js[0].get("settlementDate"), "oldest in page", js[-1].get("settlementDate"))
except Exception as e:  # noqa: BLE001
    print("bulk error", e)
