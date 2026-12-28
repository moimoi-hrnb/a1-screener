"""v141：J-Quants API（スタンダード、ご本人の契約）から、JPX の銘柄別信用取引残高（株探の信用残と同じ数字）を過去10年分まとめて取る。
・GET https://api.jquants.com/v2/markets/margin-interest?date=YYYY-MM-DD（その申込日の全銘柄）。2026-09-24 までは週末（ふつう金曜）、以後は毎営業日
・キーは Secret「JQUANTS_API_KEY」（ファイルにもログにも書かない）
・J-Quants のデータは個人の利用に限るので、生データは Actions のキャッシュ（build/jq/）にだけ置き、リポジトリには置かない。
  サイト用は合言葉（Secret「TAISYAKU_PASS」、日証金と同じ）で暗号化して orphan ブランチ jqm-jp に置く（--publish）
・--probe：1日分だけ取って、返ってくる項目名を出す（中身の数字は出さない）
出力：build/jq/margin/{YYYY-MM-DD}.json（{コード: [売残, 買残, 売残一般, 売残制度, 買残一般, 買残制度(, 金額：売残, 買残, 売残一般, 売残制度, 買残一般, 買残制度)]}）。金額は 2026-09-25 申込分から（J-Quants の仕様。それより前はどこにも無い）
・--values：金額がまだ入っていない日（2026-09-25 以降）だけ取り直して、控えを暗号化して置く"""
from __future__ import annotations

import base64
import datetime as dt
import gzip
import json
import os
import sys
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "build", "jq", "margin")
API = "https://api.jquants.com/v2/markets/margin-interest"
KEY = os.environ.get("JQUANTS_API_KEY", "").strip()
START = dt.date(2016, 12, 15)   # v145：Standard は10年分。それより前は毎回エラーで待たされるので取らない


def get(params):
    out, pk = [], None
    for _ in range(50):
        q = dict(params)
        if pk:
            q["pagination_key"] = pk
        for i in range(6):
            try:
                r = requests.get(API, params=q, headers={"x-api-key": KEY}, timeout=60)
            except requests.RequestException as e:
                print("retry", type(e).__name__, file=sys.stderr)
                time.sleep(5 * (i + 1))
                continue
            if r.status_code == 200:
                break
            if r.status_code in (401, 403):
                print("J-Quants: キーが受け付けられませんでした（status", r.status_code, "）", r.text[:200].replace(KEY, "***"), file=sys.stderr)
                sys.exit(1)
            if r.status_code == 429:
                time.sleep(30 * (i + 1))
                continue
            print("status", r.status_code, r.text[:200].replace(KEY, "***"), file=sys.stderr)
            if r.status_code == 400:   # 契約の範囲外など：待っても変わらない
                return None
            time.sleep(5 * (i + 1))
        else:
            return None
        js = r.json()
        data = js.get("data") or js.get("margin_interest") or next((v for v in js.values() if isinstance(v, list)), [])
        out += data
        pk = js.get("pagination_key")
        if not pk:
            return out
    return out


def pickcols(rec):
    """項目名の違い（v1：ShortMarginTradeVolume…、v2：ShrtVol…）を吸収して [売残, 買残, 売一般, 売制度, 買一般, 買制度]"""
    k = {x.lower(): x for x in rec}

    def f(*names):
        for n in names:
            if n.lower() in k and rec[k[n.lower()]] is not None:
                return int(float(rec[k[n.lower()]]))
        return None
    return [f("ShrtVol", "ShortMarginTradeVolume"), f("LongVol", "LongMarginTradeVolume"),
            f("ShrtNegVol", "ShortNegotiableMarginTradeVolume"), f("ShrtStdVol", "ShortStandardizedMarginTradeVolume"),
            f("LongNegVol", "LongNegotiableMarginTradeVolume"), f("LongStdVol", "LongStandardizedMarginTradeVolume")] + (
        [f(x) for x in ("ShrtVal", "LongVal", "ShrtNegVal", "ShrtStdVal", "LongNegVal", "LongStdVal")] if f("LongVal") is not None or f("ShrtVal") is not None else [])   # v177：金額（約定代金、2026-09-25 申込分から）


def dates():
    """取りに行く日：2026-09-24 までは金曜（祝日なら前の営業日の分が金曜付けで無いこともあるので木曜も）、以後は平日"""
    d, out = START, []
    today = dt.date.today()
    while d <= today:
        if d < dt.date(2026, 9, 25):
            if d.weekday() in (3, 4):
                out.append(d)
        elif d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def _aes():
    pw = os.environ.get("TAISYAKU_PASS", "")
    if not pw:
        return None
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    return AESGCM(PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=b"a1-screener-taisyaku-v1", iterations=200000).derive(pw.encode()))


def restore(path):
    """v145：Actions のキャッシュは7日使わないと消えるので、暗号化した控え（jqm-jp の _raw.txt）から生データを戻す（J-Quants 解約後も毎月の検証を続けるため）"""
    A = _aes()
    if not A or not os.path.exists(path):
        print("restore: 合言葉か控えが無い")
        return
    b = base64.b64decode(open(path).read())
    js = json.loads(gzip.decompress(A.decrypt(b[:12], b[12:], None)))
    os.makedirs(DIR, exist_ok=True)
    for d, rec in js.items():
        json.dump(rec, open(os.path.join(DIR, f"{d}.json"), "w"), separators=(",", ":"))
    print("restored days", len(js))
    e = os.path.join(os.path.dirname(path), "_est.txt")   # v177：平均建値の推定
    if os.path.exists(e):
        b = base64.b64decode(open(e).read())
        json.dump(json.loads(gzip.decompress(A.decrypt(b[:12], b[12:], None))), open(os.path.join(ROOT, "build", "jq", "est.json"), "w"), separators=(",", ":"))


def main():
    if "--restore" in sys.argv:
        restore(sys.argv[sys.argv.index("--restore") + 1])
        return
    if "--publish-only" in sys.argv:   # v151：J-Quants に問い合わせず、手元（キャッシュか控え）の分だけで暗号化して置き直す（解約後も使える）
        days = sorted(f[:10] for f in os.listdir(DIR) if f.endswith(".json")) if os.path.isdir(DIR) else []
        days = [d for d in days if json.load(open(os.path.join(DIR, f"{d}.json")))]
        print("publish-only days", len(days))
        if days:
            publish(days)
        return
    if not KEY:
        print("JQUANTS_API_KEY が無いので何もしない")
        return
    os.makedirs(DIR, exist_ok=True)
    if "--probe" in sys.argv:
        rs = get({"date": "2026-12-11"}) or []
        print("rows", len(rs), "keys", sorted(rs[0].keys()) if rs else None)
        if rs:
            print("parsed sample ok:", all(v is not None for v in pickcols(rs[0])[:2]))
        rs = get({"date": "2020-01-10"}) or []
        print("2020-01-10 rows", len(rs))
        return
    have = {f[:10] for f in os.listdir(DIR)}
    todo = [d for d in dates() if str(d) not in have or d >= dt.date.today() - dt.timedelta(days=10)]
    if "--values" in sys.argv:
        def noval(d):
            try:
                return not any(len(v) >= 12 for v in json.load(open(os.path.join(DIR, f"{d}.json"))).values())
            except (OSError, ValueError):
                return True
        todo = [d for d in dates() if d >= dt.date(2026, 9, 25) and noval(d)]
    print("dates to fetch", len(todo), flush=True)
    n = 0
    for d in todo:
        rs = get({"date": str(d)})
        if rs is None:
            continue
        if not rs:
            if d < dt.date.today() - dt.timedelta(days=10):
                json.dump({}, open(os.path.join(DIR, f"{d}.json"), "w"))   # その日の分は無い（木曜など）
            continue
        rec = {}
        for x in rs:
            c5 = str(x.get("Code", ""))
            if len(c5) == 5 and c5[4] != "0":   # 優先株などは外す（普通株だけ）
                continue
            c = c5[:4]
            v = pickcols(x)
            if c and v[0] is not None and v[1] is not None:
                rec[c] = v
        json.dump(rec, open(os.path.join(DIR, f"{d}.json"), "w"), separators=(",", ":"))
        n += 1
        if n % 50 == 0:
            print("fetched", n, d, len(rec), flush=True)
        time.sleep(0.4)
    days = sorted(f[:10] for f in os.listdir(DIR) if os.path.getsize(os.path.join(DIR, f)) > 5)
    print("margin days", len(days), days[:1], days[-1:], "new", n)
    vd = [d for d in days if d >= "2026-09-25" and any(len(v) >= 12 for v in json.load(open(os.path.join(DIR, f"{d}.json"))).values())]
    print("days with value", len(vd), vd[:1], vd[-1:])
    if "--publish" in sys.argv:
        publish(days)


def publish(days):
    """サイト用：銘柄ごとの [日付, 売残, 買残] を合言葉で暗号化（日証金と同じ方式：PBKDF2-SHA256 20万回・AES-GCM）"""
    pw = os.environ.get("TAISYAKU_PASS", "")
    if not pw:
        print("TAISYAKU_PASS が無いので暗号化して置かない")
        return
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=b"a1-screener-taisyaku-v1", iterations=200000).derive(pw.encode())
    A = AESGCM(key)
    by = {}
    for d in days:
        for c, v in json.load(open(os.path.join(DIR, f"{d}.json"))).items():
            by.setdefault(c, []).append([d.replace("-", "")[2:], v[0], v[1]])
    out = os.path.join(ROOT, "build", "jqm_pub")
    os.makedirs(out, exist_ok=True)
    for c, rows in by.items():
        raw = gzip.compress(json.dumps(rows, separators=(",", ":")).encode())
        iv = os.urandom(12)
        open(os.path.join(out, f"{c}.txt"), "w").write(base64.b64encode(iv + A.encrypt(iv, raw, None)).decode())
    # v177：平均建値。a_{コード}.txt＝{"r": 実際 [[日付, 売り, 買い]], "e": 推定 [[日付, 売り, 買い]]}（当時の株数での値段。推定は research_cost3.py が build/jq/est.json に書く）
    av = {}
    for d in days:
        if d < "2026-09-25":
            continue
        for c, v in json.load(open(os.path.join(DIR, f"{d}.json"))).items():
            if len(v) >= 8:
                q = [float(f"{x / n:.5g}") if x and n else None for x, n in ((v[6], v[0]), (v[7], v[1]))]
                if any(q):
                    av.setdefault(c, {"r": [], "e": []})["r"].append([d.replace("-", "")[2:], *q])
    ef = os.path.join(ROOT, "build", "jq", "est.json")
    est = json.load(open(ef)) if os.path.exists(ef) else {}
    for c, e in est.items():
        av.setdefault(c, {"r": [], "e": []})["e"] = e
    for c, o in list(av.items()) + ([("_est", est)] if est else []):
        raw = gzip.compress(json.dumps(o, separators=(",", ":")).encode())
        iv = os.urandom(12)
        open(os.path.join(out, f"a_{c}.txt" if c != "_est" else "_est.txt"), "w").write(base64.b64encode(iv + A.encrypt(iv, raw, None)).decode())
    print("avg cost files", len(av), "with estimate", len(est))
    # v151：指数（TOPIX・日経225）の信用残＝今の構成銘柄の合計（data/universe_jp.csv の idx）。9割以上の銘柄に数字がある日だけ
    try:
        import csv
        mem = {"topix": set(), "n225": set()}
        for u in csv.DictReader(open(os.path.join(ROOT, "data", "universe_jp.csv"), encoding="utf-8")):
            if "TOPIX" in (u.get("idx") or ""):
                mem["topix"].add(u["code"])
            if "日経225" in (u.get("idx") or ""):
                mem["n225"].add(u["code"])
        for k, cs in mem.items():
            rows, cnt = [], {}
            per = {}
            for d in days:
                rec = json.load(open(os.path.join(DIR, f"{d}.json")))
                hit = [rec[c] for c in cs if c in rec]
                per[d] = hit
            mx = max((len(v) for v in per.values()), default=0)
            for d, hit in per.items():
                if mx and len(hit) >= 0.9 * mx:
                    rows.append([d.replace("-", "")[2:], int(sum(v[0] for v in hit)), int(sum(v[1] for v in hit))])
            raw = gzip.compress(json.dumps(rows, separators=(",", ":")).encode())
            iv = os.urandom(12)
            open(os.path.join(out, f"_ix_{k}.txt"), "w").write(base64.b64encode(iv + A.encrypt(iv, raw, None)).decode())
            print("index", k, len(cs), "codes", len(rows), "days")
    except Exception as e:  # noqa: BLE001
        print("index sums failed", e)
    # v145：生データの控え（全日分、暗号化）。キャッシュが消えても --restore で戻せる
    allr = {f[:10]: json.load(open(os.path.join(DIR, f))) for f in sorted(os.listdir(DIR)) if f.endswith(".json")}
    raw = gzip.compress(json.dumps(allr, separators=(",", ":")).encode())
    iv = os.urandom(12)
    open(os.path.join(out, "_raw.txt"), "w").write(base64.b64encode(iv + A.encrypt(iv, raw, None)).decode())
    print("published (encrypted)", len(by), "codes", "raw days", len(allr))


if __name__ == "__main__":
    main()
