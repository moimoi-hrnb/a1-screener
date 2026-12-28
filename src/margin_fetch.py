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


TOK = re.compile(r"▲\s?[\d,]+|[\d,]+\.\d+%|\*|-|[\d,]+")


def parse(lines: list[str]) -> dict:
    """株数の行（「コード ISIN株数 Shs. …」）を読む。並び（research/margin/sample.txt で確かめた形）：
    売残 合計・前日比・上場株数比、買残 合計・前日比・上場株数比、売残 一般・前日比、売残 制度・前日比、買残 一般・前日比、買残 制度・前日比。
    v174：次の金額の行（「…金額 Val. …」）は建てたときの値段の合計（円）。株数で割ると、いま残っている建玉の平均建値になる。
    返り値：{コード4桁: [売残, 買残, 売残（制度）, 買残（制度）, 売りの平均建値, 買いの平均建値]}（金額が無い・残高0は None）"""
    out = {}
    num = lambda s: int(s.replace("▲", "-").replace(" ", "").replace(",", ""))  # noqa: E731
    for ln in lines:
        m = re.search(r"(\d{3}[0-9A-Z]0)\s*[A-Z]{2}[0-9A-Z]{10}\s*(株数\s*Shs|金額\s*Val)\.\s*(.*)$", ln)
        if not m:
            continue
        tk = TOK.findall(m.group(3))
        if len(tk) < 14:
            continue
        if m.group(2).startswith("金額"):
            q = out.get(m.group(1)[:4])
            try:
                if q:
                    q[4], q[5] = (float(f"{num(tk[k]) / n:.5g}") if n > 0 and num(tk[k]) > 0 else None for k, n in ((0, q[0]), (3, q[1])))
            except ValueError:
                pass
            continue
        try:
            sell, buy = num(tk[0]), num(tk[3])
            s_std, b_std = num(tk[8]), num(tk[12])
        except ValueError:
            continue
        out[m.group(1)[:4]] = [sell, buy, s_std, b_std, None, None]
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
        if key in js["days"] and not dump and any(len(v) >= 6 for v in js["days"][key].values()):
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
    weekly_archive(js["days"])
    days = sorted(js["days"])[-260:]
    js["days"] = {k: js["days"][k] for k in days}
    os.makedirs(os.path.dirname(FN), exist_ok=True)
    json.dump(js, open(FN, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("new days", got, "kept", len(days))


WK = os.path.join(ROOT, "data", "margin_weekly_jp.json")


def weekly_archive(days):
    """v146：週ごとの控え（その週の最後の日の 売残・買残）を消さずにためる。margin_jp.json は260日で古い日を消すので、
    J-Quants（2026-12-11 まで）より後の分を毎月の検証（research_margin3・4）が使えるように。JPX の公開データ"""
    try:
        wk = json.load(open(WK, encoding="utf-8"))
    except (OSError, ValueError):
        wk = {}
    allr = dict(wk)
    allr.update({k: {c: v[:2] + v[4:6] for c, v in recs.items()} for k, recs in days.items()})   # v174：平均建値も残す
    fri = lambda k: dt.date.fromisoformat(k) + dt.timedelta(days=(4 - dt.date.fromisoformat(k).weekday()) % 7)  # noqa: E731
    best = {}
    for k in sorted(allr):
        best[fri(k)] = k   # その週の最後の日
    wk = {k: allr[k] for k in best.values()}
    json.dump({k: wk[k] for k in sorted(wk)}, open(WK, "w", encoding="utf-8"), separators=(",", ":"))
    print("weekly archive", len(wk))


FLAGS = os.path.join(ROOT, "data", "jpx_flags.json")
BD = "https://www.jpx.co.jp/markets/statistics-equities/margin/tvdivq0000001r92-att/"


def daily_flags():
    """v131：日々公表銘柄・規制銘柄（JPX が信用取引の過熱で指定する銘柄。YYYYMMDD_mtdaily.pdf）。
    行の先頭の印「規」＝規制銘柄（増担保など）、「日」＝日々公表銘柄。data/jpx_flags.json に最新の日の一覧を置く。"""
    for d in latest_dates():
        r = requests.get(BD + f"{d:%Y%m%d}_mtdaily.pdf", headers=H, timeout=60)
        if r.status_code != 200 or not r.content.startswith(b"%PDF"):
            continue
        lines = pdf_text(r.content)
        f = {}
        for ln in lines:
            m = re.search(r"(\d{3}[0-9A-Z]0)\s*JP[0-9A-Z]{10}", ln)
            if not m:
                continue
            head = ln[:m.start()]
            k = re.match(r"^\s*(?:[A-Z]\s+)?((?:[規日監株喚○]\s*)+)", head)
            mk = k.group(1) if k else ""
            f[m.group(1)[:4]] = "規" if "規" in mk else ("日" if "日" in mk else "")
        f = {c: v for c, v in f.items() if v}
        if len(f) < 3:
            print("flags parse failed?", d, len(f), lines[:5], file=sys.stderr)
            continue
        json.dump({"date": str(d), "f": f}, open(FLAGS, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
        print("jpx flags", d, len(f), sum(1 for v in f.values() if v == "規"))
        return


if __name__ == "__main__":
    main()
    try:
        daily_flags()
    except Exception as e:  # noqa: BLE001
        print("daily flags failed", e, file=sys.stderr)
