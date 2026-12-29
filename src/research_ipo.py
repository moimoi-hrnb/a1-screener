"""IPO base（上場後はじめてのベース）の上抜けで買う検証。式は src/ipo.py（サイトと同じ）。

- 対象：TradingView の公開スクリーナーに上場日（ipo_offer_date）があり、Yahoo の足の始まりが上場日と合う銘柄。持株会社化などの「テクニカル上場」（月の最初の取引日の上場で、社名が Holdings・Group など）は除く。米国は時価総額1億ドル以上・SPAC（社名に Acquisition など）を除く
- 今も上場している銘柄だけ（つぶれた・買収された銘柄が無い）。成績そのものは実際より良く出るので、「同じころに上場1年以内だったほかの銘柄を、同じ時期に買った場合」との差で見る（比べる相手にも同じ偏りがある）
- 上抜けた翌日の寄りで買い、20・60・120営業日後の引けまで。売り方の比べに「買値から−8%で切る（終値で判定、翌日の寄りで売る）」も出す。費用は引いていない
- 区切りの数字は計算の前に固定（長さ7本以上・深さ50%まで・1年以内）。ほかの区切りは、形が偶然でないかの確かめ
出力：research/ipo_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import pickle
import re
import sys

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ipo as I  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "build", "ipo")
HZ = (20, 60, 120)
PER = [("全期間", 2001, 2026), ("〜2012", 2001, 2012), ("2013–19", 2013, 2019), ("2020–26", 2020, 2026), ("2023–26", 2023, 2026)]
TECH = re.compile(r"holding|\bHD\b|group|\bFG\b|financial", re.I)
SPAC = re.compile(r"acquisition|spac\b|blank check|capital corp\.? (i|v|x)+", re.I)


def listing(m):
    out = []
    flt = [{"left": "type", "operation": "equal", "right": "stock"}, {"left": "ipo_offer_date", "operation": "nempty"}]
    if m == "jp":
        flt.append({"left": "exchange", "operation": "equal", "right": "TSE"})
    else:
        flt.append({"left": "market_cap_basic", "operation": "egreater", "right": 1e8})
    for a in range(0, 12000, 1000):
        r = requests.post(f"https://scanner.tradingview.com/{'japan' if m == 'jp' else 'america'}/scan", timeout=60, headers={"User-Agent": "Mozilla/5.0"},
                          json={"columns": ["name", "description", "ipo_offer_date", "ipo_offer_price", "market_cap_basic", "exchange"], "filter": flt, "range": [a, a + 1000], "sort": {"sortBy": "ipo_offer_date", "sortOrder": "desc"}})
        r.raise_for_status()
        d = r.json().get("data", [])
        out += [x["d"] for x in d]
        if len(d) < 1000:
            break
    q = pd.DataFrame(out, columns=["code", "name", "date", "price", "mcap", "ex"])
    q["date"] = pd.to_datetime(q["date"], unit="s").dt.normalize()
    return q[~q["ex"].isin(["OTC"])].drop_duplicates("code")


def load(m):
    fn = os.path.join(CACHE, f"{m}.pkl")
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    os.makedirs(CACHE, exist_ok=True)
    import research_cloud as RC
    import run as RUN
    q = listing(m)
    tk = lambda c: f"{c}.T" if m == "jp" else c.replace(".", "-").replace("/", "-")  # noqa: E731
    q["t"] = q["code"].map(tk)
    use = q[(q["date"] >= "2001-01-01")]
    px = RUN.download(list(use["t"]), period="max")   # RC.dl は300本未満の銘柄を捨てるので使わない
    ix = RC.dl(["1306.T" if m == "jp" else "^GSPC"])["1306.T" if m == "jp" else "^GSPC"]
    pickle.dump((q, px, ix), open(fn, "wb"), protocol=5)
    return q, px, ix


def fwd(o, c, t, k):
    return (c[t + k] / o[t + 1] - 1) * 100 if t + k < len(c) and o[t + 1] > 0 else np.nan


def stop8(o, c, t, k):
    b = o[t + 1]
    for i in range(t + 1, min(t + k, len(c) - 1)):
        if c[i] <= b * .92:
            return (o[i + 1] / b - 1) * 100
    return fwd(o, c, t, k)


def main():
    R = ["# IPO base の上抜けの検証（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        q, px, ix = load(m)
        ic = ix["close"]
        up = (ic > ic.rolling(200).mean())
        if m == "us":
            q = q[~q["name"].str.contains(SPAC)]
        R += [f"## {'日本株' if m == 'jp' else '米国株'}", "", f"一覧 {len(q):,}銘柄、うち公開価格あり {int(q['price'].notna().sum()):,}。年ごとの数（公開価格あり／なし）：" + "、".join(f"{y}年 {int(g['price'].notna().sum())}／{int(g['price'].isna().sum())}" for y, g in q[q['date'] >= '2001'].groupby(q["date"].dt.year)), ""]
        cal = ix.index
        first = set(cal[np.r_[True, cal.to_period("M")[1:] != cal.to_period("M")[:-1]]])
        tech = q["date"].isin(first) & q["name"].str.contains(TECH) & (m == "jp")
        tech |= (q["date"] >= "2026-01-01") & q["price"].isna()
        R += [f"テクニカル上場とみて外した数 {int(tech.sum())}（2026年は公開価格が無いもの：" + "・".join(q[(q['date'] >= '2026-01-01') & q['price'].isna()]["code"]) + f"。2026年で月初×社名の決まりだと {list(q[(q['date'] >= '2026-01-01') & q['date'].isin(first) & q['name'].str.contains(TECH)]['code'])}）", ""]
        q = q[~tech]
        S, short, late = {}, [], 0
        for r in q[q["date"] >= "2001-01-01"].itertuples():
            d = px.get(r.t)
            if d is None or len(d) < 2:
                short.append((r.code, str(r.date.date()), 0 if d is None else len(d)))
                continue
            d = d[(d["volume"] > 0) | (d["high"] > d["low"])]
            if len(d) < 2 or abs((d.index[0] - r.date).days) > 7:
                late += 1
                if r.date >= pd.Timestamp("2026-06-01"):
                    short.append((r.code, str(r.date.date()), len(d)))
                continue
            S[r.code] = (r, d)
        R += [f"上場日から足がそろう銘柄 {len(S):,}、足の始まりが上場日と7日超ずれる銘柄 {late:,}（使わない）。最近の上場で Yahoo に足が無い・足りない銘柄：{short[:40]}", ""]
        ev, pool = [], []
        VAR = {"基本（7本以上・深さ50%まで・取っ手あり）": {}, "取っ手を使わない": {"handle": False}, "15本以上": {"lmin": 15}, "25本以上": {"lmin": 25}, "深さ35%まで": {"dmax": .35}, "深さ25%まで": {"dmax": .25}, "5本以上": {"lmin": 5}}
        for code, (r, d) in S.items():
            o, h, lo, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
            if not (np.isfinite(o).all() and np.isfinite(c).all() and (c > 0).all()):
                continue
            for i in range(7, min(len(c) - 1, I.AGE), 5):
                pool.append((d.index[i], code, i, *[fwd(o, c, i, k) for k in HZ], *[stop8(o, c, i, k) for k in HZ]))
            for n, kw in VAR.items():
                _, e = I.base(o, h, lo, c, v, **kw)
                if e is None or e["t"] + 1 >= len(c):
                    continue
                t = e["t"]
                tv = c[t] * np.mean(v[max(0, t - 20):t + 1])
                ev.append({"var": n, "code": code, "date": d.index[t], **e, "tv": tv / (1e8 if m == "jp" else 1e6), "o1": c[t] / o[0] - 1, "ext": c[t] / e["pv"] - 1,
                           "mk": bool(up.asof(d.index[t])) if d.index[t] >= up.index[200] else np.nan, **{f"f{k}": fwd(o, c, t, k) for k in HZ}, **{f"s{k}": stop8(o, c, t, k) for k in HZ}})
        P = pd.DataFrame(pool, columns=["date", "code", "age"] + [f"f{k}" for k in HZ] + [f"s{k}" for k in HZ]).sort_values("date")
        E = pd.DataFrame(ev)
        cols = [f"f{k}" for k in HZ] + [f"s{k}" for k in HZ]
        for k in cols:
            a, b = np.nanpercentile(P[k], [.5, 99.5])
            P[k], E[k] = P[k].clip(a, b), E[k].clip(a, b)
        dt = P["date"].to_numpy()
        cs = {k: np.r_[0, np.nancumsum(P[k].to_numpy())] for k in cols}
        cn = {k: np.r_[0, np.cumsum(P[k].notna().to_numpy())] for k in cols}
        a = np.searchsorted(dt, (E["date"] - pd.Timedelta(days=21)).to_numpy())
        b = np.searchsorted(dt, (E["date"] + pd.Timedelta(days=21)).to_numpy(), side="right")
        for k in cols:
            n = cn[k][b] - cn[k][a]
            with np.errstate(all="ignore"):
                E["x" + k] = E[k] - np.where(n >= 30, (cs[k][b] - cs[k][a]) / n, np.nan)
        E["y"], E["mon"] = E["date"].dt.year, E["date"].dt.to_period("M").astype(str)

        def cell(z, k):
            z = z[z["x" + k].notna()]
            if len(z) < 20:
                return f"—（{len(z)}）"
            g = z.groupby("mon")["x" + k].agg(["sum", "size"])
            mu = z["x" + k].mean()
            se = (((g["sum"] - mu * g["size"]) ** 2).sum()) ** .5 / len(z)
            return f"{z[k].mean():+.1f}・勝{(z[k] > 0).mean() * 100:.0f}%・中央{z[k].median():+.1f}（差 {mu:+.1f}、t{mu / se:+.1f}、{len(z)}）"

        def tab(title, rows, ks):
            for k in ks:
                R.extend([f"**{title}：{k[1:]}営業日後{'（−8%で切る）' if k[0] == 's' else ''}**", "", "| 組 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)])
                for n, z in rows:
                    R.append(f"| {n} | " + " | ".join(cell(z[z["y"].between(p, r_)], k) for _, p, r_ in PER) + " |")
                R.append("")
        R += ["表の見方：平均・勝率・中央値（差＝同じころ（前後3週）の、上場1年以内のほかの銘柄の平均との差、t、数）", ""]
        B = E[E["var"] == list(VAR)[0]]
        R += [f"基本の上抜け {len(B):,}件。上場から上抜けまで 中央値{B['t'].median():.0f}本、ベースの長さ 中央値{B['len'].median():.0f}本、深さ 中央値{B['d'].median() * 100:.0f}%、取っ手あり {(B['k'] == 'k').mean() * 100:.0f}%", ""]
        R += ["比べる相手（上場1年以内の銘柄を5本ごとに買った場合）：" + "、".join(f"{k}日 平均{P['f%d' % k].mean():+.1f}・勝{(P['f%d' % k].dropna() > 0).mean() * 100:.0f}%" for k in HZ), ""]
        tab("形の区切り", [(n, E[E["var"] == n]) for n in VAR], ["f20", "f60", "f120", "s60", "s120"])
        big = B["tv"] >= (1 if m == "jp" else 10)
        F = [("すべて", B), ("売買代金が十分（日本1億円・米国1000万ドル以上）", B[big]), ("買いポイントが取っ手", B[B["k"] == "k"]), ("買いポイントが上場来高値", B[B["k"] == "h"]),
             ("出来高1.5倍以上", B[B["vr"] >= 1.5]), ("出来高1.5倍未満", B[B["vr"] < 1.5]), ("出来高3倍以上", B[B["vr"] >= 3]),
             ("深さ20%まで", B[B["d"] <= .2]), ("深さ20〜35%", B[B["d"].between(.2, .35, inclusive="right")]), ("深さ35〜50%", B[B["d"] > .35]),
             ("長さ7〜14本", B[B["len"] < 15]), ("長さ15〜34本", B[B["len"].between(15, 34)]), ("長さ35本以上", B[B["len"] >= 35]),
             ("左の高値が上場25本以内", B[B["p"] <= 25]), ("左の高値が26本以降", B[B["p"] > 25]),
             ("初日の始値より上", B[B["o1"] > 0]), ("初日の始値以下", B[B["o1"] <= 0]),
             ("相場が200日線の上", B[B["mk"] == True]), ("相場が200日線の下", B[B["mk"] == False]),  # noqa: E712
             ("上抜けの日に買いポイントから5%以内", B[B["ext"] <= .05]), ("5%を超えて上", B[B["ext"] > .05])]
        tab("条件ごと", F, ["f60", "f120", "s60"])
        # 今の状態（式の確かめ）
        now = []
        for code, (r, d) in S.items():
            if len(d) > I.AGE or len(d) < 2:
                continue
            o, h, lo, c, v = (d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
            s, e = I.base(o, h, lo, c, v)
            now.append((s["s"], code))
        R += ["いま上場1年以内の銘柄の状態：" + str(pd.Series([s for s, _ in now]).value_counts().to_dict()), ""]
        if m == "us":
            for t in ("CRWV", "CRCL", "ARM", "RDDT", "PLTR", "SNOW", "GOOGL", "META"):
                if t in S:
                    d = S[t][1]
                    s, e = I.base(*(d[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")))
                    R.append(f"- 例 {t}：上場 {d.index[0].date()}、" + (f"上抜け {d.index[e['t']].date()} 買いポイント {e['pv']:.2f}（{'取っ手' if e['k'] == 'k' else '上場来高値'}）、長さ{e['len']}本・深さ{e['d'] * 100:.0f}%・出来高{e['vr']:.1f}倍、60日後 {fwd(d['open'].to_numpy(float), d['close'].to_numpy(float), e['t'], 60):+.0f}%" if e else f"{s}"))
            R.append("")
        else:
            import yfinance as yf
            for t in ("657A.T", "664A.T", "669A.T", "676A.T"):
                z = []
                for kw in ({"period": "1mo"}, {"period": "3mo"}, {"start": "2026-11-01"}, {"period": "1mo", "interval": "1h"}):
                    try:
                        z.append(f"{kw}={len(yf.Ticker(t).history(**kw))}")
                    except Exception as e:  # noqa: BLE001
                        z.append(f"{kw}={type(e).__name__}")
                R.append(f"- Yahoo の足 {t}：" + "、".join(z))
            R.append("")
        print(m, "done", flush=True)
    open(os.path.join(ROOT, "research", "ipo_eval.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
