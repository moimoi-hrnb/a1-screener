"""TOPIX（指数そのもの）の日足が取れる先を試す。"""
import io
import os
import urllib.request

OUT = os.path.join(os.path.dirname(__file__), "..", "research", "probe_topix.txt")
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
URLS = [
    "https://stooq.com/q/d/l/?s=^tpx&i=d",
    "https://stooq.pl/q/d/l/?s=^tpx&i=d",
    "https://query1.finance.yahoo.com/v8/finance/chart/%5ETOPX?range=10y&interval=1d",
    "https://query1.finance.yahoo.com/v8/finance/chart/998405.T?range=10y&interval=1d",
    "https://production.dataviz.cnn.io/index/fearandgreed/graphdata/2024-01-01",
]
lines = []
for u in URLS:
    try:
        with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30) as r:
            b = r.read()
        lines.append(f"OK {u} {len(b)} {b[:200]!r} ... {b[-120:]!r}")
    except Exception as e:  # noqa: BLE001
        lines.append(f"NG {u} {e}")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
