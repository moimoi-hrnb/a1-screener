"""平均建値の過去分がどこかに残っていないかの確かめ（1回だけ）。JPX のサーバーに残っている PDF・インターネットアーカイブ・市場全体の金額（過去推移表）。出力：research/margin/cost_probe.md、research/margin/total_*.csv"""
from __future__ import annotations

import datetime as dt
import io
import os
import time

import pandas as pd
import requests

H = {"User-Agent": "a1-screener"}
B = "https://www.jpx.co.jp/{}markets/statistics-equities/margin/"
OUT = "research/margin"
R = ["# 平均建値の過去分の探索（自動生成）", ""]
os.makedirs(OUT, exist_ok=True)
hit = {}
d = dt.date(2026, 9, 18)
while d <= dt.date.today():
    if d.weekday() < 5:
        for en in ("", "english/"):
            u = B.format(en) + f"tvdivq0000001rnl-att/{d:%Y%m%d}_mtall.pdf"
            try:
                r = requests.head(u, headers=H, timeout=30, allow_redirects=True)
                if r.status_code == 200:
                    hit.setdefault(str(d), []).append(en or "ja")
            except requests.RequestException as e:
                print(u, type(e).__name__)
            time.sleep(.3)
    d += dt.timedelta(days=1)
R += ["## JPX のサーバーに残っている日次 PDF", "", f"{len(hit)}日：" + "、".join(f"{k}（{'/'.join(v)}）" for k, v in hit.items()), ""]
try:
    import sys
    sys.path.insert(0, "src")
    import margin_hist
    F = margin_hist.cdx()
    k = sorted(q for q in F if q >= "20260918")
    R += ["## インターネットアーカイブ", "", f"2026-09-18 以降 {len(k)}日：" + "、".join(k), f"全体 {len(F)}日（{min(F) if F else '-'}〜）", ""]
except Exception as e:  # noqa: BLE001
    R += [f"アーカイブの検索に失敗：{type(e).__name__}", ""]
for n in ("20261201_mtcurrent_hist.xlsx", "20260925_mtgk.xls", "20260925_mtsk.xls"):
    try:
        r = requests.get(B.format("") + "tvdivq0000001rq1-att/" + n, headers=H, timeout=120)
        R.append(f"## {n}：{r.status_code} {len(r.content):,} bytes")
        if r.status_code != 200:
            continue
        for sh, q in pd.read_excel(io.BytesIO(r.content), sheet_name=None, header=None).items():
            R += [f"- シート {sh}：{q.shape}", "```", q.head(9).to_csv(index=False)[:2500], "…", q.dropna(how="all").tail(3).to_csv(index=False)[:900], "```"]
            q.to_csv(f"{OUT}/total_{n.split('.')[0]}_{len(R)}.csv", index=False)
    except Exception as e:  # noqa: BLE001
        R.append(f"{n} 失敗：{type(e).__name__} {str(e)[:200]}")
open(f"{OUT}/cost_probe.md", "w", encoding="utf-8").write("\n".join(R) + "\n")
