"""v131：信用の買い・売りの偏り（貸借倍率＝融資残÷貸株残）と、その後の値動きの検証。

銘柄ごとの信用取引残高（JPX）の過去データは無料では手に入らないが、日本証券金融（日証金）は
制度信用の貸借取引残高（融資残＝買い方の残高、貸株残＝売り方の残高）を銘柄ごとに過去3年分、公開している。
貸借倍率は信用倍率と同じ向きの指標（制度信用のうち証券金融会社を通る分）なので、これで「倍率が高いと上値が重いか」を確かめる。

・日証金のサイトのご利用条件（私的利用の範囲）に合わせ、取得した生のデータはリポジトリにもサイトにも置かない
  （GitHub Actions のキャッシュの中だけ）。公開するのは集計した結果（research/taisyaku_eval.md）だけ。
・アクセスは1銘柄ずつ間をあけて（1回の実行で取りに行くのは前回から新しい分だけ）。
・申込日の残高は当日18時半ごろの速報なので、使えるのは翌営業日の終値から（先読みしない）。
・毎週金曜の残高で、20・60営業日後の騰落率（同じ日の全銘柄の中央値との差）と、20日以内の最大の上昇（上値の重さ）を区分ごとに比べる。
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import ROOT, download  # noqa: E402

CACHE = os.path.join(ROOT, "build", "taisyaku")
os.makedirs(CACHE, exist_ok=True)
H = {"User-Agent": "Mozilla/5.0"}
BASE = "https://www.taisyaku.jp"


def stock_list() -> list[str]:
    r = requests.get(f"{BASE}/data/meigara.csv", headers=H, timeout=60)
    t = r.content.decode("cp932", errors="replace").splitlines()
    out = []
    for line in t[2:]:
        x = line.split(",")
        if len(x) > 3 and x[3] in ("1", "2"):
            out.append(x[1].strip())
    return out


def fetch(code: str, frm: str, to: str) -> pd.DataFrame | None:
    s = requests.Session()
    s.headers.update(H)
    r = s.get(f"{BASE}/app/stock/detail/{code}-01", timeout=30)
    if r.status_code != 200:
        return None
    m = re.search(r'<form[^>]+action="([^"]*/search)"[^>]*>(.*?)</form>', r.text, re.S)
    if not m:
        return None
    fields = []
    for inp in re.finditer(r'<input([^>]*)>', m.group(2)):
        a = inp.group(1)
        nm = re.search(r'name="([^"]+)"', a)
        if not nm:
            continue
        tp = (re.search(r'type="([^"]+)"', a) or [None, "text"])[1]
        if tp in ("checkbox", "radio") and "checked" not in a:
            continue
        val = (re.search(r'value="([^"]*)"', a) or [None, ""])[1]
        fields.append((nm.group(1), val))
    fields = [(k, v) for k, v in fields if k not in ("mkYmdFrom", "mkYmdTo")] + [("mkYmdFrom", frm), ("mkYmdTo", to)]
    act = m.group(1) if m.group(1).startswith("http") else BASE + m.group(1)
    s.post(act, data=fields, timeout=30)
    c = s.get(f"{BASE}/app/stock/detail/{code}/csv", timeout=60)
    if c.status_code != 200 or len(c.content) < 100:
        return None
    df = pd.read_csv(io.StringIO(c.content.decode("cp932", errors="replace")), dtype=str)
    df = df.rename(columns={"申込日": "d", "融資残高（株）": "L", "貸株残高（株）": "S"})
    df = df[["d", "L", "S"]].copy()
    df["d"] = pd.to_datetime(df["d"], format="%Y%m%d", errors="coerce")
    for k in ("L", "S"):
        df[k] = pd.to_numeric(df[k].str.replace(",", ""), errors="coerce")
    return df.dropna().sort_values("d")


def collect(codes: list[str]):
    today = pd.Timestamp.now(tz="Asia/Tokyo").normalize().tz_localize(None)
    start = today - pd.DateOffset(years=3) + pd.Timedelta(days=3)
    n_new = 0
    last_bd = today - pd.Timedelta(days=1)
    while last_bd.weekday() >= 5:
        last_bd -= pd.Timedelta(days=1)
    for i, c in enumerate(codes):
        fn = os.path.join(CACHE, f"{c}.csv")
        old = pd.read_csv(fn, parse_dates=["d"]) if os.path.exists(fn) else None
        frm = start if old is None or not len(old) else max(start, old["d"].max() - pd.Timedelta(days=10))
        if old is not None and len(old) and old["d"].max() >= last_bd:
            continue   # 前の営業日（土日を除く）の分まであれば取りに行かない
        try:
            df = fetch(c, frm.strftime("%Y / %m / %d"), today.strftime("%Y / %m / %d"))
        except Exception as e:  # noqa: BLE001
            print("fetch failed", c, e, file=sys.stderr)
            df = None
        if df is not None and len(df):
            if old is not None:
                df = pd.concat([old, df]).drop_duplicates("d", keep="last").sort_values("d")
            df.to_csv(fn, index=False)
            n_new += 1
        time.sleep(0.6)
        if i % 200 == 0:
            print("taisyaku", i, len(codes), "updated", n_new, flush=True)
    print("taisyaku done, updated", n_new)


def analyze(codes: list[str]) -> list[str]:
    D = {}
    for c in codes:
        fn = os.path.join(CACHE, f"{c}.csv")
        if os.path.exists(fn):
            d = pd.read_csv(fn, parse_dates=["d"]).set_index("d")
            if len(d) > 100:
                D[c] = d
    print("analyze stocks", len(D))
    px = download([f"{c}.T" for c in D], period="4y")
    C = pd.DataFrame({t[:-2]: p["close"] for t, p in px.items() if p is not None and len(p)}).sort_index()
    C = C[~C.index.duplicated()]
    tv = pd.DataFrame({t[:-2]: (p["close"] * p["volume"]).rolling(20).mean() for t, p in px.items() if p is not None and len(p)}).reindex(C.index)
    idx = C.index
    fr = sorted({d for d in idx if d.weekday() == 4 and d >= idx[0] + pd.Timedelta(days=30)})
    rows = []
    for c, d in D.items():
        if c not in C.columns:
            continue
        L_ = d["L"].reindex(idx, method="ffill", limit=5)
        S_ = d["S"].reindex(idx, method="ffill", limit=5)
        for f in fr:
            p = idx.get_loc(f)
            if p + 1 >= len(idx):
                continue
            Lv, Sv = L_.iat[p], S_.iat[p]
            if not (Lv == Lv) or not (Sv == Sv) or Lv + Sv <= 0:
                continue
            e = p + 1   # 翌営業日の終値から
            c0 = C[c].iat[e]
            if not (c0 == c0) or not (tv[c].iat[e] >= 5e7):
                continue
            L4 = L_.iat[p - 20] if p >= 20 else np.nan
            r = {"d": f, "c": c, "ratio": (Lv / Sv) if Sv > 0 else np.inf, "lchg": (Lv / L4 - 1) if L4 and L4 == L4 and L4 > 0 else np.nan}
            for h in (20, 60):
                r[f"f{h}"] = (C[c].iat[e + h] / c0 - 1) if e + h < len(idx) else np.nan
            seg = C[c].iloc[e + 1:e + 21]
            r["up20"] = (seg.max() / c0 - 1) if len(seg) >= 15 else np.nan
            rows.append(r)
    X = pd.DataFrame(rows)
    for k in ("f20", "f60", "up20"):
        X[k + "x"] = X[k] - X.groupby("d")[k].transform("median")
    X["bk"] = pd.cut(X["ratio"].replace(np.inf, 1e9), [-1, 1, 3, 10, 1e8, 2e9], right=False,
                     labels=["1倍未満（売り長）", "1〜3倍", "3〜10倍", "10倍以上", "貸株0（売りなし）"])
    L = ["# 貸借倍率（日証金の融資残÷貸株残）と、その後の値動き（自動生成）", "",
         f"データ：日証金の銘柄別の貸借取引残高（{X['d'].min().date()}〜{X['d'].max().date()}、毎週金曜、{X['c'].nunique()}銘柄、売買代金20日平均5,000万円以上）。",
         "超過＝同じ日の全銘柄の中央値との差（%）。日ごとの平均をとってから平均（同じ日の銘柄どうしの相関で件数を水増ししない）。［］は95%の幅。", ""]
    per = [("全期間", "2000", "2100"), ("2024年", "2024", "2025"), ("2025年", "2025", "2026"), ("2026年", "2026", "2027")]

    def cell(g, k):
        m = g.groupby("d")[k].mean().dropna()
        if len(m) < 5:
            return "—"
        se = m.std(ddof=1) / np.sqrt(len(m))
        return f"{m.mean()*100:+.2f}［{(m.mean()-1.96*se)*100:+.2f}〜{(m.mean()+1.96*se)*100:+.2f}］"
    for title, key in (("20営業日後の騰落率（超過）", "f20x"), ("60営業日後の騰落率（超過）", "f60x"), ("20日以内の最大の上昇（超過）＝上値の重さ", "up20x")):
        L += [f"## {title}", "", "| 区分 | 件数 | " + " | ".join(p[0] for p in per) + " |", "|---|---|" + "---|" * len(per)]
        for bk, g in X.groupby("bk", observed=True):
            L.append(f"| {bk} | {len(g)} | " + " | ".join(cell(g[(g['d'] >= a) & (g['d'] < b)], key) for _, a, b in per) + " |")
        L.append("")
    Y = X.dropna(subset=["lchg"])
    q = Y.groupby("d")["lchg"].transform(lambda s: s.rank(pct=True))
    L += ["## 融資残（買い方）の4週間の増減", "", "同じ日の全銘柄の中で、融資残の増え方が上位2割・下位2割。", "",
          "| 区分 | 件数 | 20日後（超過） | 60日後（超過） |", "|---|---|---|---|"]
    for nm, m in (("融資残が減った（下位2割）", q <= 0.2), ("融資残が増えた（上位2割）", q >= 0.8)):
        g = Y[m]
        L.append(f"| {nm} | {len(g)} | {cell(g, 'f20x')} | {cell(g, 'f60x')} |")
    L.append("")
    return L


SALT = b"a1-screener-taisyaku-v1"


def publish(codes: list[str]) -> None:
    """v132：サイトの「日証金の貸借残」用。ご本人だけが見られるように、合言葉（GitHub の Secret：TAISYAKU_PASS）から作った鍵で暗号化して
    tsk-jp ブランチに置く（AES-256-GCM、鍵は PBKDF2-SHA256 20万回。中身は gzip した JSON）。合言葉が無ければ何もしない。
    サイトは、ご本人がブラウザに入れた合言葉で、ブラウザの中でだけ読み解く。合言葉を知らない人には読めない（日証金の私的利用の条件に合わせる）。"""
    pw = os.environ.get("TAISYAKU_PASS", "")
    if not pw:
        print("TAISYAKU_PASS がないので、サイト用のファイルは作らない")
        return
    import base64
    import gzip
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=SALT, iterations=200_000).derive(pw.encode("utf-8"))
    aes = AESGCM(key)

    def enc(obj) -> str:
        iv = os.urandom(12)
        raw = gzip.compress(json.dumps(obj, separators=(",", ":")).encode("utf-8"))
        return base64.b64encode(iv + aes.encrypt(iv, raw, None)).decode("ascii")
    out = os.path.join(ROOT, "build", "tsk_pub")
    if os.path.isdir(out):
        import shutil
        shutil.rmtree(out)
    os.makedirs(out)
    latest = {}
    for c in codes:
        fn = os.path.join(CACHE, f"{c}.csv")
        if not os.path.exists(fn):
            continue
        d = pd.read_csv(fn, parse_dates=["d"]).dropna().sort_values("d").tail(270)
        if len(d) < 5:
            continue
        rec = {"d": [int(x.strftime("%y%m%d")) for x in d["d"]], "L": [int(x) for x in d["L"]], "S": [int(x) for x in d["S"]]}
        open(os.path.join(out, f"{c}.txt"), "w").write(enc(rec))
        Lv, Sv = rec["L"][-1], rec["S"][-1]
        L4 = rec["L"][-21] if len(rec["L"]) > 20 else None
        latest[c] = [rec["d"][-1], Lv, Sv, (round(Lv / L4 - 1, 3) if L4 else None)]
    open(os.path.join(out, "all.txt"), "w").write(enc(latest))
    print("published (encrypted)", len(latest))


def main():
    codes = stock_list()
    uni = set(pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)["code"])
    codes = [c for c in codes if c in uni]
    print("stocks", len(codes))
    collect(codes)
    publish(codes)
    if "--analyze" in sys.argv or not os.path.exists(os.path.join(ROOT, "research", "taisyaku_eval.md")):
        L = analyze(codes)
        open(os.path.join(ROOT, "research", "taisyaku_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
        print("\n".join(L))


if __name__ == "__main__":
    main()
