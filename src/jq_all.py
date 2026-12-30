"""J-Quants（ご本人の契約・Standard）で取れるデータを、期間の端から端まですべて取る（一括ダウンロード）。
・キーは Secret JQUANTS_API_KEY。生データは build/jqall/ だけに置き、Actions のキャッシュには合言葉で暗号化して入れる（リポジトリ・ログ・docs/ に出さない）
・中身を読めるのは契約の期間だけ。契約が終わったら、このキャッシュと build/jq・jqm-jp も含めて消す
・--check：件数・期間・抜けている営業日を出す（中身の数字は出さない）→ research/jq_inventory.md"""
import csv
import gzip
import io
import json
import os
import sys
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "build", "jqall")
KEY = os.environ.get("JQUANTS_API_KEY", "").strip()
B = "https://api.jquants.com/v2"
EP = {"/equities/master": "上場銘柄一覧（上場廃止も含む）", "/equities/bars/daily": "株価・出来高・売買代金（日足）", "/equities/valuation": "バリュエーション指標", "/fins/summary": "決算・業績予想・配当",
      "/equities/investor-types": "投資部門別の売買", "/indices/bars/daily/topix": "TOPIX", "/indices/bars/daily": "指数（業種別など）", "/derivatives/bars/daily/options/225": "日経225オプション",
      "/markets/margin-interest": "信用残", "/markets/short-ratio": "業種別の空売り比率", "/markets/short-sale-report": "空売り残高報告", "/markets/margin-alert": "日々公表の信用残",
      "/markets/calendar": "取引カレンダー"}


def api(path, **q):
    for i in range(8):
        try:
            r = requests.get(B + path, params=q, headers={"x-api-key": KEY}, timeout=90)
        except requests.RequestException as e:
            print("retry", type(e).__name__)
            time.sleep(5 * (i + 1))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (400, 401, 403):
            raise SystemExit(f"{path} status {r.status_code}")
        time.sleep(15 * (i + 1) if r.status_code == 429 else 4 * (i + 1))
    raise SystemExit(f"{path} 取れませんでした")


def fetch():
    bad = 0
    for ep in EP:
        L = api("/bulk/list", endpoint=ep).get("data") or []
        got = 0
        for x in L:
            f = os.path.join(DIR, x["Key"].replace("..", ""))
            if os.path.exists(f) and os.path.getsize(f) == int(x["Size"]):
                got += 1
                continue
            os.makedirs(os.path.dirname(f), exist_ok=True)
            for i in range(4):
                js = api("/bulk/get", key=x["Key"])
                url = js.get("url") or (js.get("data") or {}).get("url")
                try:
                    r = requests.get(url, timeout=300)
                    if r.status_code == 200:
                        gzip.decompress(r.content)   # 壊れていないか
                        open(f, "wb").write(r.content)
                        got += 1
                        break
                    print("dl", r.status_code)
                except (requests.RequestException, OSError, EOFError) as e:
                    print("dl retry", type(e).__name__)
                time.sleep(3 * (i + 1))
            time.sleep(.5)
        bad += len(L) - got
        print(ep, got, "/", len(L))
        sys.stdout.flush()
    rows, pk = [], None   # 決算発表の予定（一括に無い。今日の分だけ）
    while True:
        js = api("/equities/earnings-calendar", **({"pagination_key": pk} if pk else {}))
        rows += js.get("data") or []
        pk = js.get("pagination_key")
        if not pk:
            break
    os.makedirs(DIR, exist_ok=True)
    json.dump(rows, open(os.path.join(DIR, "earnings_calendar.json"), "w"), ensure_ascii=False)
    print("earnings-calendar", len(rows))
    if bad:
        raise SystemExit(f"取れていないファイル {bad}")


def check():
    out = ["# J-Quants 取り込みの確かめ", "", "件数・期間・抜けだけ。中身の数字は載せない。", "", "| データ | 行数 | 最初の日 | 最後の日 | 日の数 | 抜けている営業日 |", "|---|---|---|---|---|---|"]
    S, C, codes = {}, {}, {}
    for ep in EP:
        rows, days, d0 = 0, set(), os.path.join(DIR, ep.strip("/"))
        for r, dn, fs in os.walk(d0):
            if ep in ("/indices/bars/daily", "/derivatives/bars/daily/options") and r == d0:
                dn[:] = [x for x in dn if x in ("historical", "live")]
            for f in fs:
                with gzip.open(os.path.join(r, f), "rt", encoding="utf-8-sig", newline="") as z:
                    R = csv.reader(z)
                    H = next(R, [])
                    C[ep] = H
                    k = next((H.index(x) for x in ("Date", "DiscDate", "PubDate", "CalcDate") if x in H), None)
                    c = H.index("Code") if "Code" in H else None
                    for q in R:
                        rows += 1
                        if k is not None:
                            days.add(q[k])
                            if ep == "/equities/master" and c is not None:
                                codes[q[c]] = max(codes.get(q[c], ""), q[k])
        S[ep] = (rows, days)
    trade = S["/equities/bars/daily"][1]
    last = max(trade)
    for ep, nm in EP.items():
        n, d = S[ep]
        daily = ep in ("/equities/bars/daily", "/equities/master", "/equities/valuation", "/indices/bars/daily/topix", "/indices/bars/daily", "/derivatives/bars/daily/options/225", "/markets/short-ratio")
        miss = sorted(x for x in S["/indices/bars/daily/topix"][1] | trade if d and min(d) <= x <= max(d) and x not in d) if daily else None
        out.append(f"| {nm} | {n:,} | {min(d) if d else '—'} | {max(d) if d else '—'} | {len(d):,} | {'—（毎日ではない）' if miss is None else (str(len(miss)) + (' ' + '・'.join(miss[:5]) if miss else ''))} |")
    L = max(codes.values())
    gone = sum(v < last for v in codes.values())
    out += ["", f"上場銘柄一覧にある銘柄は {len(codes):,}。そのうち最後の営業日（{last}）より前に消えた銘柄（上場廃止など）は {gone:,}。一覧の最後の日 {L}。", "", "## 項目名", ""]
    out += [f"- {EP[e]}：{', '.join(C.get(e, []))}" for e in EP]
    open(os.path.join(ROOT, "research", "jq_inventory.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    check() if "--check" in sys.argv else fetch()
