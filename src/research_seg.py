"""検証：市場区分・時価総額・売買代金で、買う候補（判定4）の成績が変わるか（2000〜2026）。

- 対象：サイトと同じ範囲。日本株は東証の普通株すべて（data/universe_jp.csv、市場区分つき）、米国株は data/universe_us.csv。
- 合図・売り方・費用は research_cloud.py と同じ（日本株 +25%利確か60営業日、米国株 Stage 3・4 か180営業日、損切り−25%、費用0.2%）。
- 合図の日の値：売買代金＝20日平均（日本株は億円、米国株は百万ドル）。時価総額＝今の時価総額×（合図の日の終値÷今の終値）の概算。
- 市場区分は「今の」区分（2022年4月より前は旧区分のため、過去は今の区分で読み替えた参考値）。上場廃止の銘柄は入っていない。
- ★＝月足パラボリックが上向きになって3か月以内（A）。
出力：research/seg_summary.md、research/seg_trades.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A  # noqa: E402
import research_cloud as RC  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
os.makedirs(OUT, exist_ok=True)
PER = [("全期間", "2000-01-01", "2100-01-01"), ("2000–14", "2000-01-01", "2015-01-01"),
       ("2015–19", "2015-01-01", "2020-01-01"), ("2020–26", "2020-01-01", "2100-01-01")]
YEARS = list(range(2020, 2027))


def b_mcap_jp(x):  # 億円
    if not x == x:
        return None
    return "〜300億" if x < 300 else "300億〜1000億" if x < 1000 else "1000億〜3000億" if x < 3000 else "3000億〜1兆" if x < 10000 else "1兆〜"


def b_tv_jp(x):  # 億円
    if not x == x:
        return None
    return "10〜30億" if x < 30 else "30〜100億" if x < 100 else "100億〜"


def b_mcap_us(x):  # 十億ドル
    if not x == x:
        return None
    return "〜100億ドル" if x < 10 else "100億〜500億ドル" if x < 50 else "500億〜2000億ドル" if x < 200 else "2000億ドル〜"


def b_tv_us(x):  # 百万ドル
    if not x == x:
        return None
    return "〜1億ドル" if x < 100 else "1億〜5億ドル" if x < 500 else "5億ドル〜"


ORD = {"seg": ["プライム", "スタンダード", "グロース"],
       "mcapB": ["〜300億", "300億〜1000億", "1000億〜3000億", "3000億〜1兆", "1兆〜",
                 "〜100億ドル", "100億〜500億ドル", "500億〜2000億ドル", "2000億ドル〜"],
       "tvB": ["10〜30億", "30〜100億", "100億〜", "〜1億ドル", "1億〜5億ドル", "5億ドル〜"],
       "idxB": ["S&P500・NDX100", "その他の大型株"]}


def main():
    vixc = RC.dl(["^VIX"])["^VIX"]["close"]
    res = {}
    for mkt in ("jp", "us"):
        is_jp = mkt == "jp"
        uni = pd.read_csv(os.path.join(ROOT, "data", f"universe_{mkt}.csv"), dtype=str)
        uni["mcap"] = pd.to_numeric(uni.get("mcap"), errors="coerce")
        if is_jp:
            idx = RC.dl(["1306.T"])["1306.T"]
            iw = RC.dl(["IWF", "IWD"], adjusted=True)
            gv = A.gv_states((iw["IWF"]["close"] / iw["IWD"]["close"]).dropna())
            spy = None
            tmap = {f"{c}.T": r for c, r in zip(uni["code"], uni.to_dict("records"))}
        else:
            idx = RC.dl(["^GSPC"])["^GSPC"]
            spy = RC.dl(["SPY"])["SPY"]["close"]
            gv = None
            tmap = {str(c).replace(".", "-"): r for c, r in zip(uni["code"], uni.to_dict("records"))}
        print(mkt, "universe", len(tmap), flush=True)
        prices = RC.dl(list(tmap))
        print(mkt, "downloaded", len(prices), flush=True)
        rows = []
        for k, (t, df) in enumerate(prices.items()):
            try:
                rs = RC.run_stock(df, is_jp, idx, vixc, spy, gv)
            except Exception as e:  # noqa: BLE001
                print("fail", t, e, file=sys.stderr)
                continue
            if not rs:
                continue
            u = tmap[t]
            c = df["close"]
            tv20 = (df["volume"] * c).rolling(20, min_periods=20).mean() / (1e8 if is_jp else 1e6)
            cnow = float(c.iloc[-1])
            mnow = u.get("mcap")
            for r in rs:
                d = pd.Timestamp(r["date"])
                ct = float(c.loc[d])
                tv = float(tv20.loc[d])
                mc = (mnow * ct / cnow) / (1e8 if is_jp else 1e9) if (mnow == mnow and mnow and cnow > 0) else float("nan")
                a = r.get("A_sar")
                rec = {"tic": t, "date": r["date"], "ed": r["ed"], "xd": r["xd"], "ret": r["ret"], "ep": r["ep"], "up": r["up"],
                       "star": a is not None and a[1] <= 2, "tv": tv, "mcap": mc}
                if is_jp:
                    rec["seg"] = u.get("seg") or ""
                    rec["topix"] = "TOPIX" in str(u.get("idx") or "")
                    rec["mcapB"], rec["tvB"] = b_mcap_jp(mc), b_tv_jp(tv)
                else:
                    rec["idxB"] = "S&P500・NDX100" if str(u.get("idx") or "") not in ("", "nan") else "その他の大型株"
                    rec["mcapB"], rec["tvB"] = b_mcap_us(mc), b_tv_us(tv)
                rows.append(rec)
            if k % 200 == 0:
                print(mkt, k, len(rows), flush=True)
        res[mkt] = rows
        print(mkt, "trades", len(rows), flush=True)
        with open(os.path.join(OUT, "seg_trades.json"), "w") as f:
            json.dump(res, f)
    write_summary(res)


def st(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return "—"
    m = x.mean() * 100
    if len(x) < 2:
        return f"{m:+.1f}（1回）"
    ci = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) * 100
    return f"{m:+.1f}±{ci:.1f}（{len(x)}回・勝{(x > 0).mean() * 100:.0f}%）"


def yr(x):
    x = np.asarray(x, float)
    return "—" if len(x) == 0 else f"{x.mean() * 100:+.1f}（{len(x)}）"


def write_summary(res):
    L = ["# 市場区分・時価総額・売買代金ごとの成績（自動生成）", "",
         "買う候補（判定4）1回の平均損益％。±は95%の幅（平均のぶれ）、（回数・勝率）。",
         "時価総額は合図の日の概算。市場区分は今の区分（過去は読み替えの参考値）。上場廃止の銘柄は入っていない。", ""]
    for mkt, rows in res.items():
        df = pd.DataFrame(rows)
        if df.empty:
            continue
        df["y"] = df["date"].str[:4].astype(int)
        L.append(f"## {'日本株' if mkt == 'jp' else '米国株'}（買う候補 {len(df)} 回）")
        L.append("")
        keys = [("seg", "市場区分"), ("mcapB", "時価総額"), ("tvB", "売買代金（20日平均）")] if mkt == "jp" else \
               [("idxB", "指数"), ("mcapB", "時価総額"), ("tvB", "売買代金（20日平均）")]
        subsets = [("すべて", df)]
        if mkt == "jp":
            subsets += [("★あり（A）", df[df["star"]]), ("★なし", df[~df["star"]])]
        for key, title in keys:
            for sname, sdf in subsets:
                L.append(f"### {title}・{sname}")
                L.append("| 区分 | " + " | ".join(p[0] for p in PER) + " |")
                L.append("|---|" + "---|" * len(PER))
                cats = [c for c in ORD[key] if c in set(sdf[key].dropna())]
                for cat in ["（全体）"] + cats:
                    g = sdf if cat == "（全体）" else sdf[sdf[key] == cat]
                    cells = [st(g[(g["date"] >= a) & (g["date"] < b)]["ret"]) for _, a, b in PER]
                    L.append(f"| {cat} | " + " | ".join(cells) + " |")
                L.append("")
                L.append(f"単年（平均％と回数）・{title}・{sname}")
                L.append("| 区分 | " + " | ".join(str(y) for y in YEARS) + " |")
                L.append("|---|" + "---|" * len(YEARS))
                for cat in ["（全体）"] + cats:
                    g = sdf if cat == "（全体）" else sdf[sdf[key] == cat]
                    L.append(f"| {cat} | " + " | ".join(yr(g[g["y"] == y]["ret"]) for y in YEARS) + " |")
                L.append("")
        if mkt == "jp":
            L.append("### ★あり−★なし の差（区分ごと、全期間／2020–26）")
            L.append("| 切り口 | 区分 | 全期間 | 2020–26 |")
            L.append("|---|---|---|---|")
            for key, title in keys:
                for cat in [c for c in ORD[key] if c in set(df[key].dropna())]:
                    g = df[df[key] == cat]
                    out = []
                    for a in ("2000-01-01", "2020-01-01"):
                        h = g[g["date"] >= a]
                        s1, s0 = h[h["star"]]["ret"], h[~h["star"]]["ret"]
                        out.append("—" if len(s1) < 2 or len(s0) < 2 else f"{(s1.mean() - s0.mean()) * 100:+.1f}（★{len(s1)}回）")
                    L.append(f"| {title} | {cat} | {out[0]} | {out[1]} |")
            L.append("")
    with open(os.path.join(OUT, "seg_summary.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
