"""v133：EDINET（金融庁）の大量保有報告書・変更報告書を取り込む（data/lvh_jp.json）。

・API キーは GitHub の Secret「EDINET_API_KEY」から（無ければ何もしない）。キーはファイルにもログにも書かない。
・書類一覧 API（type=2）で、提出日ごとに書類種別 350（大量保有報告書・変更報告書）と 360（訂正）を集め、
  発行者（対象の会社）の EDINET コードを証券コードに直す（EDINET コードリスト：公開の zip）。
・保有割合は、書類の CSV（type=5、XBRL から変換）の「株券等保有割合」と「直前の報告書に記載された株券等保有割合」から。
・新しい日から順に。1回の実行で CSV を取りに行くのは MAXDOC 件まで（毎日少しずつ過去へさかのぼる）。
・EDINET のデータは公共データ利用規約に沿って使える（出典：EDINET（金融庁））。
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import os
import sys
import time
import zipfile

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FN = os.path.join(ROOT, "data", "lvh_jp.json")
API = "https://api.edinet-fsa.go.jp/api/v2"
KEY = os.environ.get("EDINET_API_KEY", "")
START = dt.date(2021, 7, 1)
MAXDOC = int(os.environ.get("EDINET_MAXDOC", "6000"))
H = {"User-Agent": "Mozilla/5.0"}


def get(url, **params):
    params["Subscription-Key"] = KEY
    n403 = 0
    for i in range(3 + 6):
        try:
            r = requests.get(url, params=params, headers=H, timeout=60)
            if r.status_code == 200:
                return r
            if r.status_code == 401:
                print("EDINET: キーが受け付けられませんでした（status 401）", file=sys.stderr)
                sys.exit(0)
            if r.status_code == 403:   # v140：取りすぎの一時的な拒否もある（2つの取り込みが重なったとき）。間をあけて6回まで
                n403 += 1
                if n403 > 6:
                    print("EDINET: 403 が続くのでやめる", file=sys.stderr)
                    sys.exit(0)
                print("EDINET: 403、", 60 * n403, "秒待つ", file=sys.stderr)
                time.sleep(60 * n403)
                continue
        except requests.RequestException as e:
            print("retry", i, type(e).__name__, file=sys.stderr)
        if i >= 2 and n403 == 0:
            break
        time.sleep(3 + 5 * min(i, 3))
    return None


def code_map() -> dict:
    """EDINET コード → 証券コード（4桁）。"""
    r = requests.get("https://disclosure2dl.edinet-fsa.go.jp/searchdocument/codelist/Edinetcode.zip", headers=H, timeout=120)
    z = zipfile.ZipFile(io.BytesIO(r.content))
    name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
    txt = z.read(name).decode("cp932", errors="replace").splitlines()
    import unicodedata
    rows = list(csv.reader(txt))
    hi = next(i for i, x in enumerate(rows[:5]) if any("証券コード" in unicodedata.normalize("NFKC", c) for c in x))
    hdr = [unicodedata.normalize("NFKC", c).upper() for c in rows[hi]]
    rows = rows[hi:]
    ie = next(i for i, c in enumerate(hdr) if "EDINETコード" in c)
    ic = next(i for i, c in enumerate(hdr) if "証券コード" in c)
    out = {}
    for x in rows[1:]:
        if len(x) > max(ie, ic) and x[ic].strip():
            out[x[ie].strip()] = x[ic].strip()[:4]
    print("edinet code map", len(out))
    return out


def ratios(doc_id: str) -> dict:
    """書類の CSV から保有割合（%）・直前の保有割合・保有目的を読む。"""
    r = get(f"{API}/documents/{doc_id}", type=5)
    if r is None or not r.content.startswith(b"PK"):
        return {}
    z = zipfile.ZipFile(io.BytesIO(r.content))
    out = {}
    for n in z.namelist():
        if not n.lower().endswith(".csv"):
            continue
        raw = z.read(n)
        try:
            txt = raw.decode("utf-16")
        except UnicodeDecodeError:
            txt = raw.decode("utf-8", errors="replace")
        for row in csv.reader(io.StringIO(txt), delimiter="\t"):
            if len(row) < 9:
                continue
            eid, ctx, val = row[0], row[2], row[8]
            if eid.endswith("HoldingRatioOfShareCertificatesEtcPerLastReport"):
                k = "p"
            elif eid.endswith("HoldingRatioOfShareCertificatesEtc"):
                k = "r"
            elif eid.endswith("PurposeOfHolding"):
                out.setdefault("purpose", val[:200])
                continue
            else:
                continue
            try:
                v = float(val)
            except ValueError:
                continue
            v = v * 100 if v <= 1.0 else v   # 割合が 0.052 のように入っているときは % に
            # 共同保有のときは提出者の合計（コンテキストに Total を含むもの）を優先
            if "Total" in ctx or k not in out:
                out[k] = round(v, 3)
    return out


def main():
    if not KEY:
        print("EDINET_API_KEY が無いので何もしない")
        return
    js = json.load(open(FN, encoding="utf-8")) if os.path.exists(FN) else {"docs": {}, "days": []}
    done_days = set(js["days"])
    cmap = code_map()
    today = dt.date.today()
    n_doc = 0
    d = today
    while d >= START and n_doc < MAXDOC:
        key = str(d)
        if d.weekday() < 5 and (key not in done_days or (today - d).days <= 3):
            r = get(f"{API}/documents.json", date=key, type=2)
            if r is not None:
                res = r.json().get("results") or []
                for x in res:
                    if x.get("docTypeCode") not in ("350", "360") or x.get("withdrawalStatus") == "1":
                        continue
                    code = cmap.get(x.get("issuerEdinetCode") or "") or cmap.get(x.get("subjectEdinetCode") or "")
                    if not code:
                        continue
                    did = x["docID"]
                    if did in js["docs"] and "r" in js["docs"][did]:
                        continue
                    rec = {"d": (x.get("submitDateTime") or key)[:10], "c": code, "f": (x.get("filerName") or "")[:60],
                           "fe": x.get("edinetCode") or "", "t": x.get("docTypeCode"), "desc": (x.get("docDescription") or "")[:40]}
                    try:
                        rec.update(ratios(did))
                    except Exception as e:  # noqa: BLE001
                        print("csv failed", did, type(e).__name__, file=sys.stderr)
                    js["docs"][did] = rec
                    n_doc += 1
                    time.sleep(0.3)
                    if n_doc >= MAXDOC:
                        break
                if n_doc < MAXDOC:
                    done_days.add(key)
            time.sleep(0.3)
        d -= dt.timedelta(days=1)
    js["days"] = sorted(done_days)
    js["src"] = "EDINET（金融庁）"
    os.makedirs(os.path.dirname(FN), exist_ok=True)
    json.dump(js, open(FN, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    have = [v for v in js["docs"].values() if "r" in v]
    print("lvh docs", len(js["docs"]), "with ratio", len(have), "new", n_doc, "oldest day", min(done_days) if done_days else None)


if __name__ == "__main__":
    main()
