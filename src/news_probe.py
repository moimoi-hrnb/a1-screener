"""v154 下調べ：GDELT（無料・鍵なしのニュースのデータ）で、テーマごとの話題の量が取れるか。ログは件数だけ。
結果（2026-12-24）：Actions からは回数制限（429）で安定して取れず、日本語の「半導体」「量子コンピュータ」は空 → 使わない"""
import time

import requests

U = "https://api.gdeltproject.org/api/v2/doc/doc"
Q = [("半導体 日本語", "半導体 sourcelang:japanese", "3m"), ("防衛 日本語", "防衛 株 sourcelang:japanese", "3m"),
     ("量子 日本語", "量子コンピュータ sourcelang:japanese", "3m"), ("semiconductor 英語", '"semiconductor stocks" sourcelang:english', "3m"),
     ("quantum 英語", '"quantum computing" stocks sourcelang:english', "3m"), ("半導体 2018年から", "半導体 sourcelang:japanese", None)]
for name, q, span in Q:
    p = {"query": q, "mode": "timelinevolraw", "format": "json"}
    p.update({"timespan": span} if span else {"startdatetime": "20180101000000", "enddatetime": "20201231000000"})
    for k in range(4):
        try:
            r = requests.get(U, params=p, timeout=60)
            try:
                d = r.json()["timeline"][0]["data"]
                v = [x["value"] for x in d]
                print(f"OK {name}: {r.status_code} 点{len(v)} {d[0]['date'][:8]}〜{d[-1]['date'][:8]} 1日平均{sum(v) / len(v):.1f}件 直近7日{sum(v[-7:]) / 7:.1f}件 0件の日{sum(x == 0 for x in v)}", flush=True)
                break
            except Exception:  # noqa: BLE001
                print(f"NG {name}: {r.status_code} {r.text[:120]!r}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"NG {name}: {type(e).__name__}", flush=True)
        time.sleep(20)
    time.sleep(8)
