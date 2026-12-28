"""JPX の銘柄別信用取引残高の過去ファイル（インターネットアーカイブ web.archive.org に残っている分）を取り込む。
JPX のサイトには直近5日分しか残らない（2026年9月まで週1回 syumatsuYYYYMMDD00.pdf、以後毎営業日 YYYYMMDD_mtall.pdf）。
build/mhist/raw/{日付}.pdf にためる（Actions のキャッシュ）。--dump：形式の違う年のPDFの先頭を research/margin/old_*.txt に書く。
data/margin_hist_jp.json：{"days": {"YYYY-MM-DD": {"コード": [売残, 買残]}}}（合計＝制度＋一般、株数。株探の信用残と同じ数字）"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "build", "mhist", "raw")
OUT = os.path.join(ROOT, "data", "margin_hist_jp.json")
H = {"User-Agent": "Mozilla/5.0"}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def cdx():
    files = {}
    for pfx in ("jpx.co.jp/markets/statistics-equities/margin/*", "jpx.co.jp/english/markets/statistics-equities/margin/*"):
        for d, v in cdx1(pfx).items():
            files.setdefault(d, []).extend(v)
    return files


def cdx1(pfx):
    for i in range(5):
        try:
            r = requests.get("https://web.archive.org/cdx/search/cdx",
                             params={"url": pfx, "output": "json",
                                     "fl": "original,timestamp,statuscode", "filter": "statuscode:200", "limit": "200000"},
                             headers=H, timeout=180)
            rows = r.json()[1:]
            break
        except Exception as e:  # noqa: BLE001
            print("cdx retry", i, e, flush=True)
            time.sleep(30)
    else:
        return {}
    files = {}
    for o, ts, _ in rows:
        m = re.search(r"(?:syumatsu(\d{8})00|(\d{8})_mtall)\.pdf$", o)
        if m:
            d = m.group(1) or m.group(2)
            files.setdefault(d, []).append((o, ts))
    return files


def download(files):
    os.makedirs(RAW, exist_ok=True)
    n = 0
    for d in sorted(files, reverse=True):   # 新しい順。日足（1年）と日証金（2023-12〜）に重なる分だけ
        if d < "20231101":
            continue
        fn = os.path.join(RAW, d + ".pdf")
        if os.path.exists(fn) and os.path.getsize(fn) > 10000:
            continue
        for o, ts in sorted(files[d], key=lambda z: z[1], reverse=True)[:3]:
            ok = False
            for i in range(6):
                try:
                    r = requests.get(f"https://web.archive.org/web/{ts}id_/{o}", headers=H, timeout=180)
                except Exception as e:  # noqa: BLE001
                    print("get err", d, e, flush=True)
                    time.sleep(20)
                    continue
                if r.status_code == 429:
                    time.sleep(30 * (i + 1))
                    continue
                if r.status_code == 200 and r.content.startswith(b"%PDF"):
                    open(fn, "wb").write(r.content)
                    ok = True
                break
            time.sleep(4)
            if ok:
                n += 1
                print("got", d, os.path.getsize(fn), flush=True)
                break
    print("downloaded", n, "have", len(os.listdir(RAW)), flush=True)


def main():
    if "--parse" not in sys.argv and "--check" not in sys.argv:
        files = cdx()
        print("archive dates", len(files), flush=True)
        download(files)
    from margin_fetch import pdf_text, parse
    if "--check" in sys.argv:   # 7203・9984 の行をそのまま出す（形式の確かめ）
        os.makedirs(os.path.join(ROOT, "research", "margin"), exist_ok=True)
        L = []
        for f in sorted(os.listdir(RAW)):
            if f[:8] < "20240101":
                continue
            lines = pdf_text(open(os.path.join(RAW, f), "rb").read())
            L.append(f"## {f} lines={len(lines)} head={lines[1][:80] if len(lines) > 1 else ''}")
            L += [ln for ln in lines if re.search(r"(72030|99840)\s*JP", ln)]
        open(os.path.join(ROOT, "research", "margin", "check.txt"), "w", encoding="utf-8").write("\n".join(L))
        return
    if "--dump" in sys.argv:
        ds = sorted(f[:8] for f in os.listdir(RAW))
        pick = {}
        for d in ds:
            pick.setdefault(d[:4], d)
        os.makedirs(os.path.join(ROOT, "research", "margin"), exist_ok=True)
        for y, d in pick.items():
            if y < "2023":
                continue
            lines = pdf_text(open(os.path.join(RAW, d + ".pdf"), "rb").read())
            open(os.path.join(ROOT, "research", "margin", f"old_{d}.txt"), "w", encoding="utf-8").write("\n".join(lines[:120]))
            print(d, "lines", len(lines), "parsed(new fmt)", len(parse(lines)), flush=True)
        return
    js = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {"days": {}}
    for f in sorted(os.listdir(RAW)):
        d = f[:8]
        if d < "20231101":
            continue
        key = f"{d[:4]}-{d[4:6]}-{d[6:]}"
        if key in js["days"] and "--parse" not in sys.argv:
            continue
        lines = pdf_text(open(os.path.join(RAW, f), "rb").read())
        rec = parse_any(lines)
        print(key, len(rec), flush=True)
        if len(rec) > 500:
            js["days"][key] = rec
    # 日々の形式（2026年9月から）は「前日比」を持つので、次の日の前日比とつながるか確かめ、つながらない日（JPX が後で訂正したとみられる日）は外す
    DIF = {}
    for f in sorted(os.listdir(RAW)):
        d = f[:8]
        if d < "20260901":
            continue
        DIF[f"{d[:4]}-{d[4:6]}-{d[6:]}"] = diffs(pdf_text(open(os.path.join(RAW, f), "rb").read()))
    ks = sorted(DIF)
    for a_, b_ in zip(ks, ks[1:]):
        if (pd_bd(a_, b_) != 1) or a_ not in js["days"]:
            continue
        A, B = js["days"][a_], DIF[b_]
        n = ok = 0
        for c, (s_, b2, ds, db) in B.items():
            if c in A:
                n += 1
                ok += (A[c][1] == b2 - db) and (A[c][0] == s_ - ds)
        rate = ok / max(1, n)
        print("chain", a_, "->", b_, f"{rate:.0%}")
        if n > 500 and rate < 0.5:
            print("drop", a_, "(次の日の前日比とつながらない)")
            js["days"].pop(a_, None)
            js.setdefault("dropped", []).append(a_)
    json.dump(js, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("days", len(js["days"]))


def pd_bd(a, b):
    """a から b までの営業日数（土日だけ除く）"""
    x, y = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    n = 0
    while x < y:
        x += dt.timedelta(days=1)
        n += x.weekday() < 5
    return n


def diffs(lines):
    """日々の形式：{コード: [売残, 買残, 売残の前日比, 買残の前日比]}"""
    from margin_fetch import TOK
    out = {}
    num = lambda s: int(s.replace("▲", "-").replace(" ", "").replace(",", ""))  # noqa: E731
    for ln in lines:
        m = re.search(r"(\d{3}[0-9A-Z]0)\s*[A-Z]{2}[0-9A-Z]{10}\s*株数\s*Shs\.\s*(.*)$", ln)
        if not m:
            continue
        tk = TOK.findall(m.group(2))
        if len(tk) < 6:
            continue
        try:
            out[m.group(1)[:4]] = [num(tk[0]), num(tk[3]), num(tk[1]), num(tk[4])]
        except ValueError:
            continue
    return out


def parse_any(lines):
    """2026年9月からの日々の形式（margin_fetch.parse）か、それまでの週末の形式
    （「B 銘柄名 普通株式 13010 JP… 売残 前週比 買残 前週比 …」）を読む。返り値：{コード4桁: [売残, 買残]}。日々の形式は [売残, 買残, 売残（制度）, 買残（制度）, 売りの平均建値, 買いの平均建値]"""
    from margin_fetch import parse, TOK
    r = parse(lines)
    if len(r) >= 500:
        return r
    out = {}
    num = lambda s: int(s.replace("▲", "-").replace(" ", "").replace(",", ""))  # noqa: E731
    for ln in lines:
        m = re.search(r"\s(\d{3}[0-9A-Z]0)\s+JP[0-9A-Z]{10}\s+(.*)$", ln)
        if not m:
            continue
        tk = TOK.findall(m.group(2))
        if len(tk) < 12:
            continue
        try:
            out[m.group(1)[:4]] = [num(tk[0]), num(tk[2])]
        except ValueError:
            continue
    return out


if __name__ == "__main__":
    main()
