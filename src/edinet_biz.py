"""v135：分野・テーマ(新) の元になる「各社の事業の中身」を EDINET の有価証券報告書から集める。
・書類一覧 API（type=2）で直近 DAYS 日の提出書類を見て、有価証券報告書（docTypeCode 120）と訂正（130）のうち各社の最新を選ぶ
・書類の CSV（type=5）から「事業の内容」（DescriptionOfBusinessTextBlock）と「経営方針・経営環境及び対処すべき課題等」を読む
・本文は Actions のキャッシュ（build/edinet_biz/biz.json）にだけ置き、リポジトリには置かない（テーマの判定結果だけを置く）
・1回で取りに行くのは MAXDOC 社まで。新しい有報が出た会社から順に、毎週少しずつ入れ替える
・出典：EDINET（金融庁）。キーは Secret「EDINET_API_KEY」（ファイルにもログにも書かない）"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import os
import re
import sys
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edinet_fetch import API, KEY, get, code_map  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "build", "edinet_biz")
DAYS = int(os.environ.get("BIZ_DAYS", "400"))
MAXDOC = int(os.environ.get("BIZ_MAXDOC", "1400"))
TAGS = {"DescriptionOfBusinessTextBlock": ("biz", 8000),
        "BusinessPolicyBusinessEnvironmentIssuesToAddressEtcTextBlock": ("pol", 6000)}


def clean(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"&[a-z]+;|&#\d+;", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def texts(doc_id: str) -> dict:
    r = get(f"{API}/documents/{doc_id}", type=5)
    if r is None or not r.content.startswith(b"PK"):
        return {}
    z = zipfile.ZipFile(io.BytesIO(r.content))
    out = {}
    for n in z.namelist():
        if not n.lower().endswith(".csv") or "jpcrp" not in n:
            continue
        raw = z.read(n)
        try:
            txt = raw.decode("utf-16")
        except UnicodeDecodeError:
            txt = raw.decode("utf-8", errors="replace")
        for row in csv.reader(io.StringIO(txt), delimiter="\t"):
            if len(row) < 9:
                continue
            for tag, (k, lim) in TAGS.items():
                if row[0].endswith(tag) and k not in out:
                    out[k] = clean(row[8])[:lim]
    return out


ASOF = os.environ.get("BIZ_ASOF", "")   # v139：過去の時点（例 2019-06-30）。その日から DAYS 日さかのぼった有報を集める（検証用、biz_{ASOF}.json）


def main():
    if not KEY:
        print("EDINET_API_KEY が無いので何もしない")
        return
    os.makedirs(os.path.join(DIR, "days"), exist_ok=True)
    cm = code_map()
    today = dt.date.fromisoformat(ASOF) if ASOF else dt.date.today()
    latest = {}   # code -> (date, docID, name)
    for k in range(DAYS):
        d = today - dt.timedelta(days=k)
        fn = os.path.join(DIR, "days", f"{d}.json")
        if os.path.exists(fn) and (k > 3 or ASOF):
            docs = json.load(open(fn))
        else:
            r = get(f"{API}/documents.json", date=str(d), type=2)
            if r is None:
                continue
            docs = [{"id": x["docID"], "t": x.get("docTypeCode"), "e": x.get("edinetCode"), "s": x.get("secCode"), "n": x.get("filerName")}
                    for x in r.json().get("results", []) if x.get("docTypeCode") in ("120", "130")]
            json.dump(docs, open(fn, "w"))
            time.sleep(0.2)
        for x in docs:
            c = (x.get("s") or "")[:4] or cm.get(x.get("e") or "", "")
            if c and c not in latest:
                latest[c] = (str(d), x["id"], x.get("n"))
    print("companies with 有報 in", DAYS, "days:", len(latest), flush=True)
    fn = os.path.join(DIR, f"biz_{ASOF}.json" if ASOF else "biz.json")
    biz = json.load(open(fn, encoding="utf-8")) if os.path.exists(fn) else {}
    todo = [c for c, (d, i, n) in latest.items() if biz.get(c, {}).get("id") != i]
    todo.sort(key=lambda c: (c in biz, latest[c][0]))   # まだ無い会社から
    print("to fetch", len(todo), flush=True)
    n = 0
    for c in todo[:MAXDOC]:
        d, i, name = latest[c]
        t = texts(i)
        if t.get("biz"):
            biz[c] = {"id": i, "d": d, "n": name, **t}
            n += 1
        time.sleep(0.25)
        if n % 100 == 0 and n:
            json.dump(biz, open(fn, "w", encoding="utf-8"), ensure_ascii=False)
            print("fetched", n, flush=True)
    json.dump(biz, open(fn, "w", encoding="utf-8"), ensure_ascii=False)
    print("biz companies", len(biz), "new", n)


if __name__ == "__main__":
    main()
