"""v131：SNS などで話題になって「熱しやすく冷めやすい」銘柄を、株価と売買代金から見分けられるかの検証。

X（旧Twitter）などの投稿数は無料では取れない（X の API は有料）ため、話題になったときに必ず起きる
「売買代金の急増」と「株価の急騰」を代わりの印にする（日々の株価だけで、全銘柄・過去6年を検証できる）。

  売買代金の急増 tvr ＝ 直近5日の平均売買代金 ÷ その前60日の売買代金の中央値
  株価の急騰     r20 ＝ 20日の騰落率
  過熱（強）     tvr ≥ 3 かつ r20 ≥ +30%
  過熱（弱）     tvr ≥ 2 かつ r20 ≥ +15%（強を除く）
  比較：勢いだけ r20 ≥ +30% だが tvr < 1.5（話題にならずに上がった）

1. 全銘柄の出来事の検証：過熱に入った最初の日（前の20日は過熱でない）から 20・60・120 営業日後の騰落率を、
   同じ日の全銘柄の中央値との差（超過）で見る。「冷めやすさ」＝60日以内に急騰前（20日前）の値段まで戻った割合、最大の下げ。
2. A1 の買う候補での検証：research/ext_trades.json（A1 の判定4の最初の日の取引）に、合図の日の過熱の状態を付けて、
   1回あたりの損益を区分ごとに比べる（全期間・2020年以降で向きが違えば分けて書く）。
結果：research/heat_eval.md・heat_eval.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from research_cloud import dl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
PERIODS = [("全期間", "2000-01-01", "2100-01-01"), ("2015–19", "2015-01-01", "2020-01-01"), ("2020–22", "2020-01-01", "2023-01-01"),
           ("2023–26", "2023-01-01", "2100-01-01")]


def feats(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"].astype(float)
    tv = c * df["volume"].astype(float)
    base = tv.rolling(60, min_periods=40).median().shift(5)
    tvr = tv.rolling(5).mean() / base.replace(0, np.nan)
    r20 = c / c.shift(20) - 1
    h2 = (tvr >= 3) & (r20 >= 0.30)
    h1 = (tvr >= 2) & (r20 >= 0.15) & ~h2
    mo = (r20 >= 0.30) & (tvr < 1.5)
    st = np.where(h2, 2, np.where(h1, 1, np.where(mo, -1, 0)))
    f = pd.DataFrame({"tvr": tvr, "r20": r20, "st": st, "c": c, "tv20": tv.rolling(20).mean()}, index=df.index)
    f["h10"] = pd.Series(st, index=df.index).rolling(10, min_periods=1).max()   # 直近10日の最も強い過熱
    f["hmo10"] = pd.Series(np.where(st == -1, 1, 0), index=df.index).rolling(10, min_periods=1).max()
    return f


def event_study(mkt: str, prices: dict) -> list[str]:
    F = {t: feats(df) for t, df in prices.items() if len(df) > 300}
    C = pd.DataFrame({t: f["c"] for t, f in F.items()}).sort_index()
    liq = pd.DataFrame({t: f["tv20"] for t, f in F.items()}).reindex(C.index)
    minliq = 1e8 if mkt == "jp" else 2e6   # 売買代金が小さすぎる銘柄は除く（20日平均 1億円・200万ドル）
    fw = {h: C.shift(-h) / C - 1 for h in (20, 60, 120)}
    med = {h: fw[h].where(liq >= minliq).median(axis=1) for h in fw}
    L = [f"## {mkt}：過熱に入った最初の日からの値動き（全銘柄、売買代金20日平均 {'1億円' if mkt == 'jp' else '200万ドル'}以上）", "",
         "超過＝同じ日の全銘柄の中央値との差（%）。戻り＝60日以内に急騰前（20日前）の値段まで下げた割合。最大の下げ＝60日以内の高値からの最大の下落の中央値。", ""]
    rows = []
    for t, f in F.items():
        s = f["st"]
        first = pd.Series(False, index=s.index)
        for k_ in (2, 1, -1):   # その区分に入った最初の日（前の20日にその区分の日がない）
            m_ = s == k_
            first |= m_ & (m_.shift(1, fill_value=False).astype(int).rolling(20, min_periods=1).max() == 0)
        for d in f.index[first]:
            if not (liq.at[d, t] >= minliq):
                continue
            k = s.at[d]
            i = C.index.get_loc(d)
            c0 = C.iat[i, C.columns.get_loc(t)]
            pre = C.iat[i - 20, C.columns.get_loc(t)] if i >= 20 else np.nan
            fut = C[t].iloc[i + 1:i + 61]
            back = float((fut <= pre).any()) if len(fut) >= 40 and pre == pre else np.nan
            mdd = float((fut / fut.cummax().clip(lower=c0) - 1).min()) if len(fut) >= 40 else np.nan
            r = {"d": d, "k": int(k), "back": back, "mdd": mdd}
            for h in fw:
                v = fw[h].at[d, t]
                r[f"x{h}"] = (v - med[h].at[d]) if v == v else np.nan
            rows.append(r)
    E = pd.DataFrame(rows)
    names = {2: "過熱（強）", 1: "過熱（弱）", -1: "比較：勢いだけ（売買代金は増えない）"}
    for pname, a, b in PERIODS:
        X = E[(E["d"] >= a) & (E["d"] < b)]
        if not len(X):
            continue
        L += [f"### {pname}", "", "| 区分 | 回数 | 20日後 超過 | 60日後 超過 | 120日後 超過 | 60日以内に急騰前まで戻った | 最大の下げ（中央値） |", "|---|---|---|---|---|---|---|"]
        for k in (2, 1, -1):
            g = X[X["k"] == k]
            if not len(g):
                continue
            cell = lambda col: f"{g[col].mean()*100:+.1f}（中央値 {g[col].median()*100:+.1f}）"  # noqa: E731
            L.append(f"| {names[k]} | {len(g)} | {cell('x20')} | {cell('x60')} | {cell('x120')} | {g['back'].mean()*100:.0f}% | {g['mdd'].median()*100:.1f}% |")
        L.append("")
    return L


def a1_trades(mkt: str, prices: dict, trades: list) -> tuple[list[str], dict]:
    F = {t: feats(df) for t, df in prices.items() if len(df) > 100}
    rows = []
    for r in trades:
        f = F.get(r["tic"])
        if f is None:
            continue
        d = pd.Timestamp(r["date"])
        if d not in f.index:
            continue
        x = f.loc[d]
        rows.append({"date": r["date"], "ret": r["ret"], "h10": x["h10"], "mo10": x["hmo10"], "tvr": x["tvr"], "r20": x["r20"]})
    T = pd.DataFrame(rows)
    L = [f"## {mkt}：A1 の買う候補（判定4の最初の日）の1回あたりの損益と、合図の日の過熱", "",
         "区分は直近10日でいちばん強い過熱。損益は今の A1 の売り方（research_avwap と同じ）。（）は回数と、それ以外との差［95%の幅］。", ""]
    out = {}
    labs = [("過熱（強）", lambda z: z["h10"] == 2), ("過熱（弱）", lambda z: z["h10"] == 1), ("過熱でない", lambda z: z["h10"] <= 0),
            ("比較：勢いだけ", lambda z: z["mo10"] == 1)]
    L.append("| 区分 | " + " | ".join(p[0] for p in PERIODS) + " |")
    L.append("|---|" + "---|" * len(PERIODS))
    for lab, fn in labs:
        cells = []
        for pname, a, b in PERIODS:
            sub = T[(T["date"] >= a) & (T["date"] < b)]
            m = fn(sub)
            g, o = sub.loc[m, "ret"], sub.loc[~m, "ret"]
            if len(g) < 5:
                cells.append("—")
                continue
            dd = g.mean() - o.mean()
            se = np.sqrt(g.var(ddof=1) / len(g) + o.var(ddof=1) / max(len(o), 2))
            cells.append(f"{g.mean()*100:+.2f}%（{len(g)}回、差 {dd*100:+.1f}［{(dd-1.96*se)*100:+.1f}〜{(dd+1.96*se)*100:+.1f}］）")
            out.setdefault(lab, {})[pname] = {"n": int(len(g)), "mean": float(g.mean()), "diff": float(dd), "se": float(se)}
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L.append("")
    return L, out


def main():
    trades = json.load(open(os.path.join(OUT, "ext_trades.json")))
    L = ["# SNS などでの過熱（売買代金の急増×株価の急騰）と、その後の値動き（自動生成）", "",
         "X などの投稿数は無料で取れないため、話題になったときに起きる売買代金の急増と株価の急騰を代わりの印にしています。", ""]
    res = {}
    for mkt in ("jp", "us"):
        uni = pd.read_csv(os.path.join(ROOT, "data", f"universe_{mkt}.csv"), dtype=str)
        tick = [f"{c}.T" if mkt == "jp" else str(c).replace(".", "-") for c in uni["code"]]
        tick = sorted(set(tick) | {r["tic"] for r in trades.get(mkt, [])})
        prices = {t: d[d.index >= "2014-01-01"] for t, d in dl(tick).items() if d is not None and len(d)}
        print(mkt, "prices", len(prices), flush=True)
        L += event_study(mkt, prices)
        l2, o2 = a1_trades(mkt, prices, trades.get(mkt, []))
        L += l2
        res[mkt] = o2
    open(os.path.join(OUT, "heat_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(res, open(os.path.join(OUT, "heat_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
