"""J-Quants の代わりに、JPX（日本取引所グループ）が無料で公開しているファイルから毎日取ってためる（v189）。
・業種別の空売り比率（PDF、毎営業日、13か月分）／空売り残高報告（Excel、毎営業日、13か月分）／投資部門別の売買（Excel、毎週、2016年〜）／決算発表の予定（Excel）
・信用残は margin_fetch.py（JPX、毎営業日）、株価・指数は Yahoo、上場銘柄は jpx_list が、すでに無料で取っている
・ためる場所：build/jpxfree/*.json.gz → 合言葉で暗号化して orphan ブランチ jpx-free（.github/workflows/jpx_free.yml）。古い分は JPX から消えるので、毎日ためる
形：short_ratio {日: {業種: [実注文, 価格規制あり, 価格規制なし, 合計]（百万円）}}／short_pos {日: [Excel の行]}／investor {ファイル名: {シート: [行]}}／earnings {ファイル名: [行]}"""
from __future__ import annotations

import gzip
import io
import json
import os
import re
import sys
import time
from urllib.parse import urljoin

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "build", "jpxfree")
H = {"User-Agent": "Mozilla/5.0"}
J = "https://www.jpx.co.jp"
S = requests.Session()


def get(u):
    for i in range(4):
        try:
            r = S.get(u, headers=H, timeout=90)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException as e:
            print("retry", type(e).__name__)
        time.sleep(4 * (i + 1))
    return None


def links(page, pat, back):
    """その頁とバックナンバーの頁から、名前が pat に合うファイルの URL"""
    pages, out = [page] + [urljoin(page, b) for b in back], {}
    for p in pages:
        h = get(p)
        if not h:
            continue
        for u in re.findall(r'href="([^"]+)"', h.decode("utf-8", "replace")):
            m = re.search(pat, u)
            if m:
                out.setdefault(m.group(1), urljoin(p, u))
        time.sleep(.4)
    return out


def load(n):
    f = os.path.join(DIR, n + ".json.gz")
    return json.load(gzip.open(f, "rt", encoding="utf-8")) if os.path.exists(f) else {}


def save(n, d):
    os.makedirs(DIR, exist_ok=True)
    with gzip.open(os.path.join(DIR, n + ".json.gz"), "wt", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, separators=(",", ":"))


def iso(s):
    s = s if len(s) == 8 else "20" + s
    return f"{s[:4]}-{s[4:6]}-{s[6:]}"


def ratio_text(t):
    """業種別集計の PDF の文字 → {業種: [実注文, 規制あり, 規制なし, 合計]}"""
    out = {}
    for ln in t.split("\n"):
        m = re.match(r"^\s*(\S+?)\s+([\d,]+)\s+[\d.]+%\s+([\d,]+)\s+[\d.]+%\s+([\d,]+)\s+[\d.]+%\s+([\d,]+)\s*$", ln)
        if m:
            out[m.group(1)] = [int(x.replace(",", "")) for x in m.groups()[1:]]
    return out


def cells(b):
    """Excel（xls・xlsx）→ {シート: [行]}。空の行は捨てる"""
    import pandas as pd
    out = {}
    for n, d in pd.read_excel(io.BytesIO(b), sheet_name=None, header=None, dtype=object).items():
        rows = []
        for r in d.itertuples(index=False):
            v = [None if x is None or x != x else (x if isinstance(x, (int, float, str)) else str(x)) for x in r]
            while v and v[-1] is None:
                v.pop()
            if v:
                rows.append(v)
        out[str(n)] = rows
    return out


BK = [f"00-archives-{i:02d}.html" for i in range(1, 13)]


def run():
    import pdfplumber
    d = load("short_ratio")
    for k, u in sorted(links(J + "/markets/statistics-equities/short-selling/index.html", r"/(\d{6})-g\.pdf", BK).items()):
        if iso(k) in d:
            continue
        b = get(u)
        if b:
            with pdfplumber.open(io.BytesIO(b)) as p:
                r = ratio_text("\n".join(x.extract_text() or "" for x in p.pages))
            if len(r) >= 33:
                d[iso(k)] = r
            else:
                print("short_ratio 形が違う", k, len(r))
        time.sleep(.3)
    save("short_ratio", d)
    print("short_ratio", len(d), min(d, default=""), max(d, default=""))

    d = load("short_pos")
    for k, u in sorted(links(J + "/markets/public/short-selling/index.html", r"/(\d{8})_Short_Positions\.xlsx?", BK).items()):
        if iso(k) in d:
            continue
        b = get(u)
        if b:
            d[iso(k)] = next(iter(cells(b).values()))
        time.sleep(.3)
    save("short_pos", d)
    print("short_pos", len(d), min(d, default=""), max(d, default=""), "行", sum(map(len, d.values())))

    d = load("investor")
    for k, u in sorted(links(J + "/markets/statistics-equities/investor-type/index.html", r"/((?:stock|val)[^/]*?\d{6,8}[^/]*\.xlsx?)", ["00-00-archives-%02d.html" % i for i in range(0, 12)] + BK).items()):
        if k in d:
            continue
        b = get(u)
        if b:
            d[k] = cells(b)
        time.sleep(.3)
    save("investor", d)
    print("investor", len(d), min(d, default=""), max(d, default=""))

    d = {}
    for k, u in links(J + "/listing/event-schedules/financial-announcement/index.html", r"/(kessan[^/]*\.xlsx?)", []).items():
        b = get(u)
        if b:
            d[k] = [r for v in cells(b).values() for r in v]
    if d:
        save("earnings", d)
    print("earnings", len(d), "行", sum(map(len, d.values())))
    if "--shape" in sys.argv:   # 作るとき：頁の構造（リンクの形）だけ見る
        for p in ("/markets/statistics-equities/short-selling/index.html", "/markets/public/short-selling/index.html", "/markets/statistics-equities/investor-type/index.html"):
            h = (get(J + p) or b"").decode("utf-8", "replace")
            print(p, sorted(set(re.findall(r'(?:href|value)="([^"]*archives[^"]*)"', h)))[:15])
        x = load("short_pos")
        if x:
            print([len(r) for r in x[max(x)][:12]], [str(c)[:20] for c in x[max(x)][6]][:16] if len(x[max(x)]) > 6 else "")


if __name__ == "__main__":
    run()
