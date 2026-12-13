"""JPX の銘柄別信用取引残高（2026年9月から毎営業日：YYYYMMDD_mtall.pdf、申込日の翌営業日16時ごろ公表）を取り込む。
data/margin_jp.json に {"days": {"YYYY-MM-DD": {"コード": [売残, 買残]}}} の形でためる（JPX のサイトには直近5日分しか残らないので、毎日ためていく）。
--dump：最新のPDFの文字を research/margin/sample.txt に書く（形の確かめ用）。"""
from __future__ import annotations

import datetime as dt
import io
import json
import os
import re
import sys

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FN = os.path.join(ROOT, "data", "margin_jp.json")
B = "https://www.jpx.co.jp/markets/statistics-equities/margin/tvdivq0000001rnl-att/"
H = {"User-Agent": "a1-screener"}


def pdf_text(b: bytes) -> list[str]:
    import pdfplumber
    out = []
    with pdfplumber.open(io.BytesIO(b)) as pdf:
        for pg in pdf.pages:
            out += (pg.extract_text() or "").splitlines()
    return out


NUM = r"(?:▲\s?)?[\d,]+"


def parse(lines: list[str]) -> dict:
    """1行＝1銘柄。コード（5桁、末尾0）と ISIN の後の数字を読む。数字の並びは research/margin/sample.txt で確かめた形に合わせる。"""
    out = {}
    for ln in lines:
        m = re.search(r"\s(\d{3}[0-9A-Z]0)\s+JP[0-9A-Z]{10}\s+(.*)$", ln)
        if not m:
            continue
        code = m.group(1)[:4]
        nums = [int(x.replace("▲", "-").replace(" ", "").replace(",", "")) for x in re.findall(NUM, m.group(2))]
        out[code] = nums
    return out


def latest_dates(n=8):
    d = dt.date.today()
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d -= dt.timedelta(days=1)
    return out


def main():
    dump = "--dump" in sys.argv
    js = json.load(open(FN, encoding="utf-8")) if os.path.exists(FN) else {"days": {}, "cols": None}
    got = 0
    for d in latest_dates():
        key = str(d)
        if key in js["days"] and not dump:
            continue
        r = requests.get(B + f"{d:%Y%m%d}_mtall.pdf", headers=H, timeout=60)
        if r.status_code != 200 or not r.content.startswith(b"%PDF"):
            continue
        lines = pdf_text(r.content)
        if dump:
            os.makedirs(os.path.join(ROOT, "research", "margin"), exist_ok=True)
            open(os.path.join(ROOT, "research", "margin", "sample.txt"), "w", encoding="utf-8").write("\n".join(lines[:200]))
            print("\n".join(lines[:60]))
            return
        rec = parse(lines)
        if len(rec) < 500:
            print("parse failed?", key, len(rec), file=sys.stderr)
            continue
        js["days"][key] = rec
        got += 1
        print("margin", key, len(rec))
    days = sorted(js["days"])[-260:]
    js["days"] = {k: js["days"][k] for k in days}
    os.makedirs(os.path.dirname(FN), exist_ok=True)
    json.dump(js, open(FN, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("new days", got, "kept", len(days))


if __name__ == "__main__":
    main()
