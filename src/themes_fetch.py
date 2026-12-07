"""テーマの表を作る（日本株・米国株）。平日の毎日（日本株・米国株の更新の前）と手動で動かす。入れ替え（入った・外れた銘柄）を記録する。
土台は運用会社・指数会社が公開しているテーマETFの全保有銘柄（PCF・保有銘柄ファイル）。
ETF のないテーマは「自作」（THEMES_SELF）。取れなかった出どころは前回の銘柄を使い続ける（消さない）。

主力／関連：
- 3つ以上のテーマに入る銘柄は、組入比率がいちばん大きいテーマだけ「主力」、ほかは「関連」
- それ以外は「主力」。テーマの強さは主力の銘柄（5つ未満なら全員）で計算する（run.py）
出力：data/themes_jp.json、data/themes_us.json、research/themes_report.md（取れたか・銘柄数）
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import os
import re
import time
import unicodedata

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
      "Accept": "*/*"}
S = requests.Session()
S.headers.update(UA)
TODAY = dt.date.today()

# ───── 日本株 ─────
SOL = "https://solactive.com/downloads/etfservices/tse-pcf/single/{}.csv"
NF = "https://nextfunds.jp/lineup/{}/"
# テーマ名: [(出どころの種類, ETFコード, 説明)]
THEMES_JP = {
    "半導体": [("nf", "200A", "NF・日経半導体株指数"), ("sol", "2644", "Global X 半導体関連"), ("sol", "282A", "Global X 半導体トップ10")],
    "防衛": [("sol", "513A", "Global X 防衛テック")],
    "国土強靭化": [("sol", "651A", "Global X 国土強靭化")],
    "次世代インフラ（電線・通信・DC）": [("sol", "2847", "Global X 新成長インフラ")],
    "エンタメ・コンテンツ": [("nf", "586A", "NF・日経エンタメ・コンテンツ株指数"), ("sol", "2645", "Global X レジャー＆エンタメ")],
    "ゲーム・アニメ": [("sol", "2640", "Global X ゲーム＆アニメ")],
    "ロボット・フィジカルAI": [("sol", "2638", "Global X ロボティクス＆AI")],
    "デジタル・ネット": [("sol", "2626", "Global X デジタル・イノベーション")],
    "eコマース": [("sol", "2627", "Global X eコマース")],
    "クリーンテック・脱炭素": [("sol", "2637", "Global X クリーンテック")],
    "バイオ・医療機器": [("sol", "2639", "Global X バイオ＆メドテック")],
    "フィンテック": [("sol", "2836", "Global X フィンテック")],
    "金属・非鉄・レアアース": [("sol", "2646", "Global X メタルビジネス")],
    "商社・資源": [("sol", "609A", "Global X 総合商社＆資源")],
    "国策（成長戦略17分野）": [("nf", "605A", "NF・日本株政策フォーカス（アクティブ）")],
}
# 自作：政府の「17の戦略分野」などで ETF がないもの。銘柄は事業内容（有価証券報告書の事業の説明）で確かめたもの
THEMES_SELF_JP = {
    "量子コンピュータ": ["6702", "6701", "6501", "3687", "6864", "3915"],
    "宇宙": ["9348", "464A", "186A", "290A", "7011", "7013", "6503"],
    "原子力": ["7011", "7013", "6501", "5631", "9503", "9501"],
    "造船・海洋": ["7003", "7014", "7018", "7012", "7011"],
    "電力設備（データセンター電力）": ["5801", "5802", "5803", "5805", "6503", "6504", "6501", "6617", "6508", "6622"],
    "インバウンド": ["3099", "8233", "3086", "8242", "9603", "9722", "4661", "7532"],
}

# ───── 米国株 ─────
SPDR = "https://www.ssga.com/us/en/intermediary/library-content/products/fund-data/etfs/us/holdings-daily-us-en-{}.xlsx"
VANECK = "https://www.vaneck.com/us/en/etf/equity/{}/holdings/download/xlsx/"
VANECK_PAGE = {"smh": "https://www.vaneck.com/us/en/investments/semiconductor-etf-smh/holdings/",
               "nlr": "https://www.vaneck.com/us/en/investments/uranium-nuclear-energy-etf-nlr/holdings/"}
ARK = "https://assets.ark-funds.com/fund-documents/funds-etf-csv/{}"
FT = "https://www.ftportfolios.com/Retail/Etf/EtfHoldings.aspx?Ticker={}"
DEF = "https://www.defianceetfs.com/{}-full-holdings/"
AMP = "https://amplifyetfs.com/wp-json/wp/v2/fund-holding/{}"
GX = "https://assets.globalxetfs.com/funds/holdings/{}_full-holdings_{}.csv"
THEMES_US = {
    "半導体": [("vaneck", "smh", "VanEck SMH"), ("spdr", "xsd", "SPDR XSD")],
    "ソフトウェア": [("spdr", "xsw", "SPDR XSW")],
    "クラウド": [("ft", "SKYY", "First Trust SKYY"), ("gx", "clou", "Global X CLOU")],
    "サイバーセキュリティ": [("ft", "CIBR", "First Trust CIBR"), ("gx", "bug", "Global X BUG")],
    "AI・ロボット": [("gx", "botz", "Global X BOTZ"), ("gx", "aiq", "Global X AIQ"), ("ark", "ARK_AUTONOMOUS_TECH._&_ROBOTICS_ETF_ARKQ_HOLDINGS.csv", "ARK ARKQ")],
    "データセンター・AIインフラ": [("gx", "dtcr", "Global X DTCR")],
    "量子コンピュータ": [("def", "qtum", "Defiance QTUM")],
    "宇宙": [("ark", "ARK_SPACE_EXPLORATION_&_INNOVATION_ETF_ARKX_HOLDINGS.csv", "ARK ARKX")],
    "防衛・航空宇宙": [("spdr", "xar", "SPDR XAR"), ("gx", "shld", "Global X SHLD")],
    "原子力・ウラン": [("vaneck", "nlr", "VanEck NLR"), ("gx", "ura", "Global X URA")],
    "電力網": [("ft", "GRID", "First Trust GRID")],
    "インフラ（米国内投資）": [("gx", "pave", "Global X PAVE")],
    "電池・リチウム": [("gx", "lit", "Global X LIT")],
    "バイオ": [("spdr", "xbi", "SPDR XBI"), ("ark", "ARK_GENOMIC_REVOLUTION_ETF_ARKG_HOLDINGS.csv", "ARK ARKG")],
    "フィンテック・決済": [("gx", "finx", "Global X FINX"), ("ark", "ARK_BLOCKCHAIN_&_FINTECH_INNOVATION_ETF_ARKF_HOLDINGS.csv", "ARK ARKF")],
    "暗号資産関連": [("gx", "bkch", "Global X BKCH")],
    "住宅建設": [("spdr", "xhb", "SPDR XHB")],
    "地方銀行": [("spdr", "kre", "SPDR KRE")],
    "金属・鉱業": [("spdr", "xme", "SPDR XME")],
    "石油・ガス探査": [("spdr", "xop", "SPDR XOP")],
}
US_OK_SUFFIX = {"", "US", "UN", "UW", "UQ", "UR", "UA", "UP", "UV", "UF"}


def get(url, tries=3, wait=4):
    last = None
    for k in range(tries):
        try:
            r = S.get(url, timeout=60)
            if r.status_code == 429:
                time.sleep(wait * (k + 2))
                continue
            return r
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(wait)
    if last:
        raise last
    return r


def norm_w(rows):
    """rows: [(code, name, value)] → [(code, name, 比率)]"""
    tot = sum(max(v, 0) for _, _, v in rows) or 1.0
    return [(c, n, max(v, 0) / tot) for c, n, v in rows]


# ───── 日本の取り方 ─────
def jp_sol(code):
    r = get(SOL.format(code))
    r.raise_for_status()
    t = r.content.decode("utf-8", "ignore").splitlines()
    i = next(k for k, l in enumerate(t) if l.startswith("Code,Name"))
    rows = []
    for x in csv.reader(t[i + 1:]):
        if len(x) >= 7 and re.fullmatch(r"\d{3}[0-9A-Z]", x[0].strip()):
            rows.append((x[0].strip(), x[1].strip(), float(x[5] or 0) * float(x[6] or 0)))
    return norm_w(rows), SOL.format(code)


def jp_prices(codes):
    """TradingView の公開スクリーナーで東証の終値を取る（比率の計算用）。"""
    body = {"columns": ["close"], "symbols": {"tickers": [f"TSE:{c}" for c in codes]}}
    r = S.post("https://scanner.tradingview.com/japan/scan", json=body, timeout=60)
    r.raise_for_status()
    return {x["s"].split(":")[1]: float(x["d"][0] or 0) for x in r.json().get("data", [])}


def jp_nf_monthly(code, page):
    """アクティブETF（605A など）は PCF がないので、月次の保有銘柄ファイル（xlsx）の「銘柄一覧」から取る。"""
    m = re.search(r'//www\.nomura-am\.co\.jp/fund/monthly_holdings/[^"\s]+\.xlsx', page)
    if not m:
        raise RuntimeError("月次の保有銘柄ファイルが見つからない")
    u = "https:" + m.group(0)
    r = get(u)
    r.raise_for_status()
    sheets = pd.read_excel(io.BytesIO(r.content), sheet_name=None, header=None)
    rows = []
    for nm, df in sheets.items():
        for _, x in df.iterrows():
            vals = [str(v).strip() for v in x.tolist()]
            c = next((v for v in vals if re.fullmatch(r"\d{3}[0-9A-Z]", v)), None)
            if not c:
                continue
            nums = [float(v) for v in vals if re.fullmatch(r"\d+(\.\d+)?", v) and v != c]
            name = next((v for v in vals if re.search(r"[ぁ-んァ-ン一-龥Ａ-Ｚ]", v)), "")
            rows.append((c, name, max(nums) if nums else 1.0))
    seen, out = set(), []
    for c, n, w in rows:
        if c not in seen:
            seen.add(c)
            out.append((c, n, w))
    if len(out) < 5:
        raise RuntimeError(f"銘柄が少ない（{len(out)}）：シート {list(sheets)[:6]}")
    return norm_w(out), u


def jp_nf(code):
    r = get(NF.format(code))
    r.raise_for_status()
    if "/fund/etf/portfolio/" not in r.text:
        return jp_nf_monthly(code, r.text)
    links = sorted(set(re.findall(r'https://www\.nomura-am\.co\.jp/fund/etf/portfolio/[A-Z0-9]+-(\d{8})-00(\d)\.csv', r.text)))
    urls = sorted(set(re.findall(r'(https://www\.nomura-am\.co\.jp/fund/etf/portfolio/[A-Z0-9]+-\d{8}-001\.csv)', r.text)))
    if not urls:
        raise RuntimeError("PCF のリンクが見つからない")
    best = None
    for u in sorted(urls, reverse=True):  # 新しい日付から。今日より先の日付は使わない
        d = re.search(r"-(\d{8})-", u).group(1)
        if dt.datetime.strptime(d, "%Y%m%d").date() > TODAY + dt.timedelta(days=1):
            continue
        rr = get(u)
        if rr.status_code == 200 and len(rr.content) > 200:
            best = (u, rr.content)
            break
    if not best:
        raise RuntimeError(f"PCF が取れない {links[:3]}")
    u, b = best
    try:
        txt = b.decode("cp932")
    except UnicodeDecodeError:
        txt = b.decode("utf-8", "ignore")
    lines = list(csv.reader(txt.splitlines()))
    simple = [(x[0].strip(), x[1].strip(), float(re.sub(r"[^\d.]", "", x[2]) or 0)) for x in lines
              if len(x) >= 3 and re.fullmatch(r"\d{3}[0-9A-Z]", x[0].strip())]
    if simple:  # 野村の PCF：見出しなしで「コード,銘柄名,株数」。比率は株数×株価で出す
        px = jp_prices([c for c, _, _ in simple])
        return norm_w([(c, n, sh * px.get(c, 0.0)) for c, n, sh in simple]), u
    hi = next(k for k, l in enumerate(lines) if any(re.search(r"コード|Code", c) for c in l) and any(re.search(r"株数|Shares|数量", c) for c in l))
    h = lines[hi]
    ci = next(k for k, c in enumerate(h) if re.search(r"コード|Code", c))
    ni = next((k for k, c in enumerate(h) if re.search(r"銘柄名|Name", c)), ci + 1)
    si = next(k for k, c in enumerate(h) if re.search(r"株数|Shares|数量", c))
    pi = next((k for k, c in enumerate(h) if re.search(r"価格|株価|Price", c)), None)
    rows = []
    for x in lines[hi + 1:]:
        if len(x) <= max(ci, si):
            continue
        c = x[ci].strip()
        if not re.fullmatch(r"\d{3}[0-9A-Z]", c):
            continue
        sh = float(re.sub(r"[^\d.]", "", x[si]) or 0)
        pr = float(re.sub(r"[^\d.]", "", x[pi]) or 0) if pi is not None and pi < len(x) else 1.0
        rows.append((c, x[ni].strip() if ni < len(x) else "", sh * (pr or 1.0)))
    return norm_w(rows), u


# ───── 米国の取り方 ─────
def us_tick(t):
    t = str(t).strip().upper()
    if not t or t in ("NAN", "-", "CASH", "USD"):
        return None
    p = t.split()
    suf = p[1] if len(p) > 1 else ""
    if suf not in US_OK_SUFFIX:
        return None
    t = p[0].replace("/", ".")
    if not re.fullmatch(r"[A-Z][A-Z0-9.\-]{0,6}", t):
        return None
    return t.replace("-", ".")


def from_frame(df):
    cols = {str(c).strip().lower(): c for c in df.columns}
    tc = next((cols[k] for k in cols if k in ("ticker", "symbol", "identifier", "holding ticker", "stock ticker")), None)
    if tc is None:
        tc = next((cols[k] for k in cols if "ticker" in k or "symbol" in k), None)
    if tc is None:
        raise RuntimeError(f"ティッカーの列がない: {list(df.columns)[:10]}")
    wc = next((cols[k] for k in cols if "weight" in k or "% of net" in k or "net assets" in k or "weighting" in k), None)
    nc = next((cols[k] for k in cols if k in ("name", "security name", "company", "holding", "holding name", "description")), None)
    rows = []
    for _, x in df.iterrows():
        t = us_tick(x[tc])
        if not t:
            continue
        w = 1.0
        if wc is not None:
            try:
                w = float(re.sub(r"[^\d.\-]", "", str(x[wc])) or 0)
            except ValueError:
                w = 0.0
        rows.append((t, str(x[nc]) if nc is not None else "", w))
    if not rows:
        raise RuntimeError("銘柄が0")
    return norm_w(rows)


def header_frame(raw: pd.DataFrame):
    """先頭に説明の行があるシートから、'Ticker' などを含む行を見出しにする。"""
    for i in range(min(40, len(raw))):
        vals = [str(v).strip().lower() for v in raw.iloc[i].tolist()]
        if any(v in ("ticker", "symbol", "identifier") for v in vals):
            df = raw.iloc[i + 1:].copy()
            df.columns = [str(v).strip() for v in raw.iloc[i].tolist()]
            return df
    raise RuntimeError("見出しの行がない")


def us_xlsx(url):
    r = get(url)
    r.raise_for_status()
    raw = pd.read_excel(io.BytesIO(r.content), header=None)
    return from_frame(header_frame(raw)), url


def us_csv(url):
    r = get(url)
    r.raise_for_status()
    t = r.content.decode("utf-8", "ignore")
    lines = t.splitlines()
    i = next(k for k, l in enumerate(lines) if re.search(r"(^|,)\"?(ticker|symbol)\"?(,|$)", l, re.I))
    df = pd.read_csv(io.StringIO("\n".join(lines[i:])))
    return from_frame(df), url


def us_html(url):
    r = get(url)
    r.raise_for_status()
    tabs = pd.read_html(io.StringIO(r.text))
    best = None
    for tb in tabs:
        try:
            rows = from_frame(tb)
        except Exception:  # noqa: BLE001
            try:  # 見出しが <td> の表（First Trust など）
                rows = from_frame(header_frame(tb.astype(str)))
            except Exception:  # noqa: BLE001
                continue
        if best is None or len(rows) > len(best):
            best = rows
    if not best:
        raise RuntimeError("表が見つからない")
    return best, url


def us_amp(fid):
    url = AMP.format(fid)
    r = get(url)
    r.raise_for_status()
    j = r.json()
    html = json.dumps(j)
    try:
        h = (j.get("content") or {}).get("rendered") or ""
        if h:
            return us_html_text(h), url
    except Exception:  # noqa: BLE001
        pass
    tk = re.findall(r'"(?:ticker|symbol)"\s*:\s*"([^"]+)"', html, re.I)
    rows = [(us_tick(t), "", 1.0) for t in tk if us_tick(t)]
    if not rows:
        raise RuntimeError("銘柄が0")
    return norm_w(rows), url


def us_html_text(h):
    tabs = pd.read_html(io.StringIO(h))
    best = max((from_frame(tb) for tb in tabs), key=len)
    return best


def us_gx(t):
    for k in range(0, 12):
        d = (TODAY - dt.timedelta(days=k)).strftime("%Y%m%d")
        url = GX.format(t, d)
        r = get(url, tries=2)
        if r.status_code == 200 and len(r.content) > 300 and b"<html" not in r.content[:200].lower():
            lines = r.content.decode("utf-8", "ignore").splitlines()
            i = next(k2 for k2, l in enumerate(lines) if re.search(r"ticker", l, re.I))
            df = pd.read_csv(io.StringIO("\n".join(lines[i:])))
            return from_frame(df), url
        time.sleep(1)
    raise RuntimeError("Global X の保有銘柄ファイルが見つからない（直近12日）")


def fetch(kind, key):
    if kind == "sol":
        return jp_sol(key)
    if kind == "nf":
        return jp_nf(key)
    if kind == "spdr":
        return us_xlsx(SPDR.format(key))
    if kind == "vaneck":
        try:
            return us_xlsx(VANECK.format(key))
        except Exception:  # noqa: BLE001
            return us_html(VANECK_PAGE[key])
    if kind == "ark":
        return us_csv(ARK.format(key))
    if kind == "ft":
        return us_html(FT.format(key))
    if kind == "def":
        return us_html(DEF.format(key))
    if kind == "amp":
        return us_amp(key)
    if kind == "gx":
        return us_gx(key)
    raise ValueError(kind)


def build(mkt, themes, self_made):
    fn = os.path.join(DATA, f"themes_{mkt}.json")
    prev, oldmem = {}, {}
    try:
        old = json.load(open(fn, encoding="utf-8"))
        for th in old.get("themes", []):
            oldmem[th["name"]] = {m["code"]: m.get("name", "") for m in th.get("members", [])}
            for s in th.get("sources", []):
                prev[(th["name"], s["etf"])] = s
    except Exception:  # noqa: BLE001
        pass
    out, rep = [], []
    for name, srcs in themes.items():
        S_ = []
        for kind, key, label in srcs:
            try:
                rows, url = fetch(kind, key)
                pv = prev.get((name, label))
                if pv and len(rows) < 0.5 * len(pv.get("members", [])):  # 取れた銘柄が前回の半分未満なら壊れたファイルとみなす
                    raise RuntimeError(f"銘柄が前回の半分未満（{len(rows)}／{len(pv['members'])}）")
                S_.append({"etf": label, "url": url, "date": str(TODAY), "ok": True,
                           "members": [{"code": c, "name": n, "w": round(w, 5)} for c, n, w in rows]})
                rep.append(f"| {mkt} | {name} | {label} | 取れた | {len(rows)} |")
            except Exception as e:  # noqa: BLE001
                p = prev.get((name, label))
                if p:
                    p = dict(p, ok=False)
                    S_.append(p)
                    rep.append(f"| {mkt} | {name} | {label} | 取れず（前回 {p.get('date')} を使用）：{str(e)[:80]} | {len(p['members'])} |")
                else:
                    rep.append(f"| {mkt} | {name} | {label} | 取れず：{str(e)[:80]} | 0 |")
            time.sleep(1.5)
        out.append({"name": name, "kind": "ETF", "sources": S_})
    names = {}
    try:
        u = pd.read_csv(os.path.join(DATA, f"universe_{mkt}.csv"), dtype=str)
        names = dict(zip(u["code"], u["name"].fillna("")))
    except Exception:  # noqa: BLE001
        pass
    for name, codes in self_made.items():
        miss = [c for c in codes if names and c not in names]
        codes = [c for c in codes if not names or c in names]
        out.append({"name": name, "kind": "自作", "sources": [{"etf": "自作", "url": "", "date": str(TODAY), "ok": True,
                                                              "members": [{"code": c, "name": names.get(c, ""), "w": round(1 / len(codes), 5)} for c in codes]}]})
        rep.append(f"| {mkt} | {name} | 自作 | {'、'.join(f'{c} {names.get(c, "")}' for c in codes)}{('（一覧にない：' + '、'.join(miss) + '）') if miss else ''} | {len(codes)} |")
    # 銘柄ごとにまとめる：テーマ内の比率＝出どころの比率の平均、出どころの数
    for th in out:
        agg = {}
        ns = max(1, len([s for s in th["sources"] if s.get("members")]))
        for s in th["sources"]:
            for m in s.get("members", []):
                a = agg.setdefault(m["code"], {"code": m["code"], "name": m.get("name", ""), "w": 0.0, "src": 0})
                a["w"] += m["w"] / ns
                a["src"] += 1
                if not a["name"]:
                    a["name"] = m.get("name", "")
        th["members"] = sorted(agg.values(), key=lambda x: -x["w"])
    # 主力／関連
    # 比率は ETF のものだけで比べる（自作は等ウェイトで比率に意味がないので、自作のテーマでは全員「主力」）
    memb = {}
    for th in out:
        if th["kind"] == "自作":
            continue
        for m in th["members"]:
            memb.setdefault(m["code"], []).append((m["w"], th["name"]))
    for th in out:
        for m in th["members"]:
            ts = memb.get(m["code"], [])
            if th["kind"] == "自作" or not ts:
                m["role"] = "主力"
            else:
                top = max(ts)[1]
                m["role"] = "主力" if (len(ts) < 3 or top == th["name"]) else "関連"
            m["w"] = round(m["w"], 5)
    for th in out:
        for s in th["sources"]:
            s["n"] = len(s.get("members", []))
    js = {"market": mkt, "updated": str(TODAY), "themes": out}
    os.makedirs(DATA, exist_ok=True)
    json.dump(js, open(fn, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    # 入れ替えの記録（v72）：前回の表と比べて、テーマごとに入った銘柄・外れた銘柄を日付つきで残す（直近180日）
    cfn = os.path.join(DATA, f"themes_changes_{mkt}.json")
    try:
        log = json.load(open(cfn, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        log = []
    if oldmem:
        for th in out:
            now = {m["code"]: m.get("name", "") for m in th["members"]}
            was = oldmem.get(th["name"])
            if was is None:
                log.append({"date": str(TODAY), "theme": th["name"], "new": True, "add": [], "del": []})
                rep.append(f"| {mkt} | {th['name']} | 新しいテーマ | — | {len(now)} |")
                continue
            add = [{"code": c, "name": now[c]} for c in now if c not in was]
            dele = [{"code": c, "name": was[c]} for c in was if c not in now]
            if add or dele:
                log.append({"date": str(TODAY), "theme": th["name"], "add": add, "del": dele})
                rep.append(f"| {mkt} | {th['name']} | 入れ替え | 入 {len(add)}・出 {len(dele)} | {len(now)} |")
    lim = str(TODAY - dt.timedelta(days=180))
    log = [x for x in log if x["date"] >= lim]
    json.dump(log, open(cfn, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    return rep


# 新しいテーマETFの見つけ方（v72b）：名前に「テーマの言葉」があり、外国株・商品・指数連動のくくりでないもの。
# 中身（PCF）が取れるものは、日本株が8割以上か・いまのテーマとどれだけ重なるかまで確かめる。
ETF_THEME = re.compile(r"半導|AI|人工知能|ビッグデータ|防衛|宇宙|データセンター|インバウンド|観光|ロボ|自動運転|EV|電池|バッテリー|ウラン|原子力|"
                       r"量子|メモリ|ゲーム|アニメ|エンタメ|コンテンツ|デジタル|DX|クリーン|脱炭素|気候|水素|再エネ|インフラ|国土|強靭|バイオ|医療|"
                       r"メドテック|ヘルスケア|フィンテック|eコマース|テック|サイバー|セキュリティ|レアアース|メタル|商社|資源|造船|電線|電力|通信|"
                       r"クラウド|ドローン|スポーツ|農業|食料|物流|介護", re.I)
ETF_FOREIGN = re.compile(r"US|米|チャイナ|中国|グローバル(?!X)|除く日本|全世界|先進国|新興国|インド|サウジ|ブラジル|タイ|上海|CSI|FANG|QQQ|ナス|"
                         r"S&P|SP5|欧州|ASEAN|台湾|韓国|外国|インバース|ベア|ブル|レバ|カバード|カバコ|投資法人|REIT|TOPIX|MSCI|債", re.I)
ETF_SAME_IDX = re.compile(r"日経半導体株|日経エンタメ")  # すでに取り込んでいる指数と同じもの


def discover_jp(known: set[str]) -> list[dict]:
    """東証のETF・ETNのうち、テーマの表に入っていないテーマ型のものを探す（新しいテーマの見落としを防ぐ）。"""
    body = {"columns": ["name", "description"], "filter": [{"left": "exchange", "operation": "equal", "right": "TSE"},
                                                          {"left": "typespecs", "operation": "has", "right": ["etf"]}],
            "range": [0, 2000], "options": {"lang": "ja"}}
    r = S.post("https://scanner.tradingview.com/japan/scan", json=body, timeout=60)
    r.raise_for_status()
    try:
        cur = json.load(open(os.path.join(DATA, "themes_jp.json"), encoding="utf-8"))
        tsets = {t["name"]: {str(m["code"]) for m in t.get("members", [])} for t in cur.get("themes", [])}
    except Exception:  # noqa: BLE001
        tsets = {}
    out = []
    for x in r.json().get("data", []):
        code, name = str(x["d"][0]), unicodedata.normalize("NFKC", str(x["d"][1] or ""))
        if code in known or not ETF_THEME.search(name) or ETF_FOREIGN.search(name) or ETF_SAME_IDX.search(name):
            continue
        rec = {"code": code, "name": name, "pcf": False}
        try:
            q = S.get(SOL.format(code), timeout=30)
            if q.status_code == 200 and b"Code,Name" in q.content:
                t = q.content.decode("utf-8", "ignore").splitlines()
                k = next(i for i, l in enumerate(t) if l.startswith("Code,Name"))
                rows = [y for y in csv.reader(t[k + 1:]) if len(y) >= 2 and y[0].strip()]
                jp = {y[0].strip() for y in rows if re.fullmatch(r"\d{3}[0-9A-Z]", y[0].strip())}
                if len(jp) < 10 or len(jp) / max(len(rows), 1) < 0.8:
                    continue  # 外国株が中心（日本株が10銘柄未満か8割未満）
                best = max(((len(jp & v) / max(len(jp), 1), n) for n, v in tsets.items()), default=(0, ""))
                rec.update(pcf=True, n=len(jp), same=best[1] if best[0] >= 0.7 else "", ov=round(best[0], 2))
        except Exception:  # noqa: BLE001
            pass
        out.append(rec)
        time.sleep(0.3)
    return out


def main():
    rep = ["# テーマの表の取り込み（自動生成）", "", f"{TODAY}", "", "| 市場 | テーマ | 出どころ | 結果 | 銘柄数 |", "|---|---|---|---|---|"]
    rep += build("jp", THEMES_JP, THEMES_SELF_JP)
    rep += build("us", THEMES_US, {})
    try:  # 新しいテーマETFの候補（テーマの表に入っていない東証のETF）
        known = {k for v in THEMES_JP.values() for _, k, _ in v}
        cand = discover_jp(known)
        json.dump({"date": str(TODAY), "etfs": cand}, open(os.path.join(DATA, "themes_new_etf_jp.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, separators=(",", ":"))
        rep += ["", "## 表に入っていない東証のテーマ型ETF・ETN（確認して、テーマならTHEMES_JPに足す）", ""]
        for c in cand:
            if c.get("pcf"):
                note = f"（中身あり・日本株{c['n']}銘柄" + (f"・「{c['same']}」と{int(c['ov']*100)}%重なる" if c.get("same") else "・いまのテーマと別物") + "）"
            else:
                note = "（中身の一覧は取れない：名前だけで判断）"
            rep.append(f"- {c['code']} {c['name']}{note}")
    except Exception as e:  # noqa: BLE001
        rep += ["", f"新しいテーマETFの確認に失敗：{e}"]
    os.makedirs(os.path.join(ROOT, "research"), exist_ok=True)
    open(os.path.join(ROOT, "research", "themes_report.md"), "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
