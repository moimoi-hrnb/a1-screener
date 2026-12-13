"""JPX の銘柄別信用取引残高（週末：syumatsuYYYYMMDD00.pdf / 2026年9月から日々：YYYYMMDD_mtall.pdf）の過去分が、
インターネットアーカイブ（web.archive.org）にどれだけ残っているかを調べる（4回目）。JPX のサイトには直近5日分しか残らないため。"""
import json
import os
import re
import time

import requests

H = {"User-Agent": "Mozilla/5.0"}
log = {}
for pat in ["jpx.co.jp/english/markets/statistics-equities/margin/", "jpx.co.jp/markets/statistics-equities/margin/", "jpx.co.jp/english/markets/statistics-equities/", "jpx.co.jp/markets/equities/margin-daily/"]:
    u = "https://web.archive.org/cdx/search/cdx"
    for i in range(4):
        try:
            r = requests.get(u, params={"url": pat, "matchType": "prefix", "output": "json",
                                         "fl": "original,timestamp,statuscode,mimetype,length",
                                         "filter": ["statuscode:200", "original:.*\\.(pdf|xls|xlsx|csv)$"],
                                         "collapse": "urlkey", "limit": "200000"}, headers=H, timeout=300)
            rows = r.json()[1:] if r.text.strip().startswith("[") else []
            break
        except Exception as e:  # noqa: BLE001
            print("retry", i, e, flush=True)
            rows = []
            time.sleep(20)
    files = {}
    for o, ts, st, mt, ln in rows:
        m = re.search(r"(syumatsu(\d{8})\d*|(\d{8})_mtall)\.(pdf|xls|xlsx|csv)", o)
        if m:
            files[m.group(2) or m.group(3)] = files.get(m.group(2) or m.group(3), []) + [[o, ts, mt, ln]]
    ds = sorted(files)
    by_year = {}
    for d in ds:
        by_year[d[:4]] = by_year.get(d[:4], 0) + 1
    from collections import Counter
    pc = Counter(re.sub(r"\d", "9", x[0].split("?")[0].rsplit("/", 2)[-2] + "/" + x[0].split("?")[0].rsplit("/", 1)[-1]) for x in rows)
    print("patterns", pc.most_common(40), flush=True)
    print(pat, "rows", len(rows), "dates", len(ds), ds[:3], ds[-3:], by_year, flush=True)
    log[pat] = {"rows": len(rows), "by_year": by_year, "files": files}
# 1つ実際に取ってみて、PDF の中身が取れるか
for pat, v in log.items():
    for d in sorted(v["files"])[-3:]:
        o, ts, *_ = v["files"][d][0]
        try:
            r = requests.get(f"https://web.archive.org/web/{ts}id_/{o}", headers=H, timeout=120)
            print("get", d, r.status_code, len(r.content), r.content[:5], flush=True)
        except Exception as e:  # noqa: BLE001
            print("get fail", d, e)
    break
os.makedirs("research/margin", exist_ok=True)
json.dump(log, open("research/margin/probe.json", "w"), ensure_ascii=False)
