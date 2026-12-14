"""v134：信用残（JPX の実際の数字＝株探と同じ）の「良い状態・悪い状態」の検証。
データ：data/margin_hist_jp.json（インターネットアーカイブに残っている JPX のファイル：2024-04〜2026-10 の28日）＋ data/margin_jp.json（2026-12-04〜毎営業日）。
・信用残は申込日の翌営業日の夕方に公表 → 使えるのは申込日の2営業日後の終値から（先読みしない）
・その後 20・60 営業日の騰落率（分割・配当調整後）を、同じ日の全銘柄の中央値との差（超過）で比べる。あわせて 60日以内に −15% 以上下げた割合
・見る区分：
  1. 信用倍率（買残÷売残）
  2. 買残の重さ＝買残 ÷ 20日平均出来高（何日分の出来高か）
  3. 売残の重さ＝売残 ÷ 20日平均出来高
  4. 買残の1週間（5営業日）の増減（前の実際の数字が10営業日以内にある日だけ）
  5. 組み合わせ：株価が20日で+15%以上 × 買残の重さ、売り長（1倍未満）× 株価が50日線の上
出力：research/margin2_eval.md / .json（区分ごとの数字。サイトの「良い・悪い」の色の根拠）"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import ROOT, download  # noqa: E402

MG = {}
for fn in ("margin_hist_jp.json", "margin_jp.json"):
    p = os.path.join(ROOT, "data", fn)
    if os.path.exists(p):
        MG.update(json.load(open(p, encoding="utf-8"))["days"])
days = sorted(MG)
codes = sorted({c for d in days for c in MG[d]})
uni = set(pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)["code"])
codes = [c for c in codes if c in uni]
print("margin days", len(days), days[0], days[-1], "codes", len(codes), flush=True)
px = download([f"{c}.T" for c in codes], adjusted=True, period="3y")
C = pd.DataFrame({t[:-2]: p["close"] for t, p in px.items() if p is not None and len(p)}).sort_index()
V = pd.DataFrame({t[:-2]: p["volume"] for t, p in px.items() if p is not None and len(p)}).sort_index()
pxr = download([f"{c}.T" for c in codes], adjusted=False, period="3y")   # 出来高と株数の比は調整前でそろえる
Vr = pd.DataFrame({t[:-2]: p["volume"] for t, p in pxr.items() if p is not None and len(p)}).sort_index()
C = C[~C.index.duplicated()].ffill(limit=3)
V = V.reindex(C.index)
Vr = Vr[~Vr.index.duplicated()].reindex(C.index)
idx = C.index
AV = Vr.rolling(20, min_periods=15).mean()
MA50 = C.rolling(50, min_periods=40).mean()
R20 = C / C.shift(20) - 1
H = (20, 60)
recs = []
for k, d in enumerate(days):
    i0 = idx.searchsorted(pd.Timestamp(d), side="right") - 1   # 申込日（の直前の取引日）
    pos = i0 + 2                                                 # 2営業日後の終値から
    if i0 < 0 or pos >= len(idx):
        continue
    base = C.iloc[pos]
    fw = {h: (C.iloc[pos + h] / base - 1) if pos + h < len(idx) else None for h in H}
    dd60 = (C.iloc[pos + 1:pos + 61].min() / base - 1) if pos + 60 < len(idx) else None
    prev = None
    for dp in reversed(days[:k]):
        j = idx.searchsorted(pd.Timestamp(dp), side="right") - 1
        if 4 <= i0 - j <= 10:
            prev = MG[dp]
            break
    av, ma, r20, cl = AV.iloc[i0], MA50.iloc[i0], R20.iloc[i0], C.iloc[i0]
    for c, v in MG[d].items():
        if c not in C.columns or not (base.get(c) == base.get(c)) or not (av.get(c, np.nan) > 0):
            continue
        s, b = v[0], v[1]
        r = {"d": d, "c": c, "ratio": (b / s) if s > 0 else np.inf, "bd": b / av[c], "sd": s / av[c],
             "bw": ((b / prev[c][1] - 1) if prev and c in prev and prev[c][1] > 0 else np.nan),
             "r20": r20.get(c), "up50": cl.get(c) > ma.get(c) if ma.get(c) == ma.get(c) else None}
        for h in H:
            r[f"f{h}"] = None if fw[h] is None else fw[h].get(c)
        r["dd"] = None if dd60 is None else dd60.get(c)
        recs.append(r)
df = pd.DataFrame(recs)
for h in H:   # 同じ日の全銘柄の中央値との差
    df[f"x{h}"] = df[f"f{h}"] - df.groupby("d")[f"f{h}"].transform("median")
df["crash"] = df["dd"] <= -0.15
df["per"] = pd.to_datetime(df["d"]).dt.year.astype(str)

out = ["# 信用残（JPX の実際の数字）の良い状態・悪い状態の検証", "",
       f"データ：申込日 {days[0]}〜{days[-1]}（{len(days)}日分、インターネットアーカイブに残っていた JPX のファイル＋毎日ためた分）、{df['c'].nunique():,}銘柄、{len(df):,}点。",
       "超過＝その後の騰落率 − 同じ日の全銘柄の中央値（%）。急落＝60日以内に−15%以上下げた割合。±は標準誤差。期間別（年）も載せる。", ""]
RES = {}


def table(title, key, bins, labels):
    x = df.dropna(subset=[key]).copy()
    x["bk"] = pd.cut(x[key].replace(np.inf, 1e12), bins, right=False, labels=labels)
    L = [f"## {title}", "", "| 区分 | 点の数 | 20日後の超過 | 60日後の超過 | 60日で−15%急落 | 2024 | 2025 | 2026 |", "|---|---|---|---|---|---|---|---|"]
    res = {}
    for b, y in x.groupby("bk", observed=True):
        def ms(col):
            z = y[col].dropna() * 100
            return (z.mean(), z.std() / max(1, len(z)) ** .5, len(z)) if len(z) else (np.nan, np.nan, 0)
        m20, s20, _ = ms("x20")
        m60, s60, n60 = ms("x60")
        cr = y["crash"][y["dd"].notna()].mean() * 100
        yr = {p: y[y["per"] == p]["x20"].dropna().mean() * 100 for p in ("2024", "2025", "2026")}
        L.append(f"| {b} | {len(y):,} | {m20:+.2f}±{s20:.2f} | {m60:+.2f}±{s60:.2f} | {cr:.1f}% | " + " | ".join("—" if v != v else f"{v:+.2f}" for v in yr.values()) + " |")
        res[str(b)] = {"n": len(y), "x20": round(m20, 2), "x60": None if m60 != m60 else round(m60, 2), "crash": None if cr != cr else round(cr, 1), "yr": {k: (None if v != v else round(v, 2)) for k, v in yr.items()}}
    allc = x["crash"][x["dd"].notna()].mean() * 100
    L += ["", f"（全体：60日で−15%急落 {allc:.1f}%）", ""]
    RES[title] = res
    out.extend(L)


table("信用倍率（買残÷売残）", "ratio", [0, 1, 2, 3, 5, 10, 20, 1e11, 2e12], ["1倍未満（売り長）", "1〜2倍", "2〜3倍", "3〜5倍", "5〜10倍", "10〜20倍", "20倍以上", "売残0"])
table("買残の重さ（買残÷20日平均出来高＝何日分）", "bd", [0, 1, 3, 5, 10, 20, 1e9], ["1日分未満", "1〜3日分", "3〜5日分", "5〜10日分", "10〜20日分", "20日分以上"])
table("売残の重さ（売残÷20日平均出来高）", "sd", [0, 0.1, 0.3, 1, 3, 1e9], ["0.1日分未満", "0.1〜0.3日分", "0.3〜1日分", "1〜3日分", "3日分以上"])
table("買残の1週間の増減", "bw", [-10, -0.2, -0.05, 0.05, 0.2, 0.5, 1e9], ["−20%以上減", "−5〜−20%", "±5%", "+5〜+20%", "+20〜+50%", "+50%以上"])
hot = df[df["r20"] >= 0.15]
df2 = df.copy()
df["bd_hot"] = np.where(df["r20"] >= 0.15, df["bd"], np.nan)
table("20日で+15%以上上がった銘柄の、買残の重さ", "bd_hot", [0, 3, 10, 1e9], ["3日分未満", "3〜10日分", "10日分以上"])
df["ratio_up"] = np.where(df["up50"] == True, df["ratio"], np.nan)  # noqa: E712
table("50日線の上にある銘柄の、信用倍率", "ratio_up", [0, 1, 3, 10, 1e11, 2e12], ["1倍未満（売り長）", "1〜3倍", "3〜10倍", "10倍以上", "売残0"])
# v139：日ごとのばらつきを考えた確かめ方。同じ日の銘柄は一緒に動くので、日ごとに「その区分の平均 − ほかの平均」を出し、日の数で t 値を見る
out += ["## 日ごとに比べた確かめ（同じ日の銘柄をまとめて1点として数える）", "",
        "| 区分 | 見る先 | 日数 | 差の平均（％） | t 値 | 区分が勝った日の割合 | 2024 | 2025 | 2026 |", "|---|---|---|---|---|---|---|---|---|"]
for nm_, cond in (("売残が出来高の1日分以上（重い）", df["sd"] >= 1), ("買残が出来高の1日分未満（軽い）", df["bd"] < 1),
                  ("信用倍率1倍未満（売り長）", df["ratio"] < 1), ("信用倍率10倍以上", (df["ratio"] >= 10) & (df["ratio"] < 1e11))):
    for h in H:
        rows_ = []
        for d_, y in df.assign(cnd=cond).dropna(subset=[f"x{h}"]).groupby("d"):
            a_, b_ = y[y["cnd"]][f"x{h}"], y[~y["cnd"]][f"x{h}"]
            if len(a_) >= 20 and len(b_) >= 20:
                rows_.append((d_, (a_.mean() - b_.mean()) * 100))
        if len(rows_) < 3:
            continue
        z = pd.DataFrame(rows_, columns=["d", "v"])
        t = z["v"].mean() / (z["v"].std(ddof=1) / np.sqrt(len(z))) if len(z) > 2 and z["v"].std() > 0 else np.nan
        yr = {y_: z[z["d"].str[:4] == y_]["v"].mean() for y_ in ("2024", "2025", "2026")}
        out.append(f"| {nm_} | {h}日後 | {len(z)} | {z['v'].mean():+.2f} | {t:+.1f} | {(z['v'] > 0).mean():.0%} | " + " | ".join("—" if v != v else f"{v:+.2f}" for v in yr.values()) + " |")
out += ["", "t 値の目安：絶対値が2以上なら、偶然では出にくい差（日数が少ないので目安）", ""]
os.makedirs(os.path.join(ROOT, "research"), exist_ok=True)
open(os.path.join(ROOT, "research", "margin2_eval.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
json.dump(RES, open(os.path.join(ROOT, "research", "margin2_eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n".join(out))
