"""検証：騰落レシオ・移動平均線乖離率（21・25日）・VCS・高値期日（前回高値から制度信用の返済期限）で、A1 の買う候補の成績が変わるか。

GitHub Actions（research_ext.yml）から実行。結果は research/ext_*.md・json。
- 買う候補・売り方・費用は research_avwap.py と同じ（A1 の判定4の最初の日、翌日の寄りで買う）。
- 騰落レシオ：調べた銘柄すべて（日本株：TOPIX採用で時価総額1,000億円以上、米国株：S&P500・ナスダック100）の
  値上がり銘柄数÷値下がり銘柄数の合計（25日・10日）×100。東証全体の公表値とは銘柄が違う（近い値の目安）。
- 乖離率：終値÷移動平均−1（21日・25日の単純移動平均、21日の指数移動平均）。
- VCS：B17 Decision Panel の VCS（ご自身の Volatility Contraction Score と同じ式）。合図の日の値と、直近10日の最大。
- 高値期日：AVWAP STR auto の前回高値（その日に分かっていた起点）の日から6か月（制度信用の返済期限の目安）より前か後か、期限までの日数。
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A  # noqa: E402
import avwap_auto as AV  # noqa: E402
import research_avwap as RA  # noqa: E402
from research_cloud import dl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")


def vcs_series(df: pd.DataFrame) -> np.ndarray:
    """B17 Decision Panel の VCS を写したもの。"""
    h, lo, c, v = (df[k].astype(float) for k in ("high", "low", "close", "volume"))
    pc = c.shift(1)
    tr = pd.concat([h - lo, (h - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1)
    tr.iloc[0] = h.iloc[0] - lo.iloc[0]
    rATR = tr.rolling(13).mean() / tr.rolling(63).mean().clip(lower=1e-6)
    rStd = c.rolling(13).std(ddof=0) / c.rolling(63).std(ddof=0).clip(lower=1e-6)
    rVol = v.rolling(5).mean() / v.rolling(50).mean().clip(lower=1.0)
    eff = (c - c.shift(13)).abs() / tr.rolling(13).sum().clip(lower=1e-6)
    trF = (1 - eff).clip(lower=0)
    lowR = lo.rolling(13).min()
    lowB = lo.rolling(63).min().shift(13)
    isHL = lowB.isna() | (lowR >= lowB)
    raw = (1 - rATR.fillna(1)).clip(lower=0) * 2 * 0.4 + (1 - rStd.fillna(1)).clip(lower=0) * 2 * 0.4 + (1 - rVol.fillna(1)).clip(lower=0) * 0.2
    phys = (raw * trF * 100).clip(upper=100)
    sm = phys.ewm(span=3, adjust=False).mean()
    d = np.zeros(len(sm))
    smv = sm.to_numpy()
    for i in range(len(smv)):
        d[i] = (d[i - 1] + 1 if i else 1) if smv[i] >= 70 else 0
    tot = smv * 0.85 + np.minimum(15, d)
    out = np.where(isHL.to_numpy(), tot, tot * 0.75)
    return np.nan_to_num(out, nan=0.0)


def breadth(prices: dict) -> pd.DataFrame:
    """騰落レシオ（25日・10日）。"""
    cl = pd.DataFrame({t: d["close"] for t, d in prices.items()})
    ch = cl.diff()
    up = (ch > 0).sum(axis=1)
    dn = (ch < 0).sum(axis=1)
    n = cl.notna().sum(axis=1)
    out = pd.DataFrame({"up": up, "dn": dn, "n": n})
    out = out[out["n"] >= 50]
    out["adr25"] = out["up"].rolling(25).sum() / out["dn"].rolling(25).sum().clip(lower=1) * 100
    out["adr10"] = out["up"].rolling(10).sum() / out["dn"].rolling(10).sum().clip(lower=1) * 100
    return out


def extra_feats(df: pd.DataFrame, br: pd.DataFrame) -> pd.DataFrame:
    c = df["close"].astype(float)
    f = pd.DataFrame(index=df.index)
    f["d21"] = (c / c.rolling(21).mean() - 1) * 100
    f["d25"] = (c / c.rolling(25).mean() - 1) * 100
    f["e21"] = (c / c.ewm(span=21, adjust=False).mean() - 1) * 100
    v = vcs_series(df)
    f["vcs"] = v
    f["vcs10"] = pd.Series(v, index=df.index).rolling(10, min_periods=1).max().to_numpy()
    f["adr25"] = br["adr25"].reindex(df.index).to_numpy()
    f["adr10"] = br["adr10"].reindex(df.index).to_numpy()
    # 高値期日：前回高値（その日に分かっていた起点）の日から6か月
    dd = df.reset_index().rename(columns={df.index.name or "index": "date"})
    res = AV.run(dd)
    hb = np.asarray(res.hiBar, int)
    idx = df.index
    kd = np.full(len(df), np.nan)
    ka = np.full(len(df), np.nan)
    for t in range(len(df)):
        a = hb[t]
        if a < 0:
            continue
        dl_ = idx[a] + pd.DateOffset(months=6)
        kd[t] = (dl_ - idx[t]).days       # 期限までの日数（マイナスは過ぎた）
        ka[t] = t - a                     # 前回高値からの本数
    f["kd"] = kd
    f["ka"] = ka
    return f


def bins(x, edges, labels):
    for e, l in zip(edges, labels):
        if x < e:
            return l
    return labels[-1]


def summarize(res: dict):
    PER = RA.PERIODS
    specs = [
        ("騰落レシオ（25日）", "adr25", [70, 80, 100, 120, 130, 1e9], ["〜70", "70〜80", "80〜100", "100〜120", "120〜130", "130〜"]),
        ("騰落レシオ（10日）", "adr10", [60, 80, 100, 120, 150, 1e9], ["〜60", "60〜80", "80〜100", "100〜120", "120〜150", "150〜"]),
        ("乖離率 21日（単純）", "d21", [0, 5, 10, 15, 20, 1e9], ["〜0%", "0〜5%", "5〜10%", "10〜15%", "15〜20%", "20%〜"]),
        ("乖離率 25日（単純）", "d25", [0, 5, 10, 15, 20, 1e9], ["〜0%", "0〜5%", "5〜10%", "10〜15%", "15〜20%", "20%〜"]),
        ("乖離率 21日（指数）", "e21", [0, 5, 10, 15, 20, 1e9], ["〜0%", "0〜5%", "5〜10%", "10〜15%", "15〜20%", "20%〜"]),
        ("VCS（合図の日）", "vcs", [20, 40, 60, 70, 1e9], ["〜20", "20〜40", "40〜60", "60〜70", "70〜"]),
        ("VCS（直近10日の最大）", "vcs10", [40, 60, 70, 80, 1e9], ["〜40", "40〜60", "60〜70", "70〜80", "80〜"]),
        ("高値期日までの日数", "kd", [-90, -1, 30, 60, 120, 1e9], ["期限から90日超", "期限から90日以内", "期限まで30日以内", "30〜60日", "60〜120日", "120日超（高値から2か月未満）"]),
    ]
    out = {}
    L = ["# 騰落レシオ・乖離率・VCS・高値期日と A1 の買う候補の成績（自動生成）", "",
         "1回あたりの損益（%）と、その区分とそれ以外の差（95%の幅）。売り方は今の A1 と同じ。全期間と直近で向きが違うときは要注意。", ""]
    for mkt, rows in res.items():
        df = pd.DataFrame(rows)
        out[mkt] = {}
        L.append(f"## {mkt}（買う候補 {len(df)} 回）")
        for title, key, edges, labels in specs:
            L.append(f"### {title}")
            L.append("| 区分 | " + " | ".join(p[0] for p in PER) + " |")
            L.append("|---|" + "---|" * len(PER))
            out[mkt][key] = {}
            for lab in labels:
                cells = []
                for pname, a, b in PER:
                    sub = df[(df["date"] >= a) & (df["date"] < b) & df[key].notna()]
                    m = sub[key].map(lambda x: bins(x, edges, labels) == lab)
                    s = RA.stats(sub.loc[m, "ret"])
                    dd = RA.diff(sub.loc[m, "ret"], sub.loc[~m, "ret"])
                    out[mkt][key].setdefault(lab, {})[pname] = {"s": s, "diff": dd}
                    cells.append("—" if s["n"] == 0 else f"{s['mean']:+.2f}%（{s['n']}回{'' if dd is None else f'、差 {dd[0]:+.1f}［{dd[1]:+.1f}〜{dd[2]:+.1f}］'}）")
                L.append(f"| {lab} | " + " | ".join(cells) + " |")
            L.append("")
    with open(os.path.join(OUT, "ext_summary.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "ext_summary.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


VARIANTS = [
    ("今のまま", None, None),
    ("見送り：騰落レシオ25日 130以上", lambda r: (r["adr25"] or 0) >= 130, None),
    ("見送り：騰落レシオ25日 120以上", lambda r: (r["adr25"] or 0) >= 120, None),
    ("見送り：騰落レシオ25日 80未満", lambda r: r["adr25"] is not None and r["adr25"] < 80, None),
    ("見送り：乖離率25日 20%以上", lambda r: (r["d25"] or 0) >= 20, None),
    ("見送り：乖離率25日 15%以上", lambda r: (r["d25"] or 0) >= 15, None),
    ("見送り：乖離率21日 15%以上", lambda r: (r["d21"] or 0) >= 15, None),
    ("優先：乖離率25日 5%未満", None, lambda r: r["d25"] is not None and r["d25"] < 5),
    ("優先：VCS 直近10日に70以上", None, lambda r: (r["vcs10"] or 0) >= 70),
    ("見送り：VCS 直近10日が40未満", lambda r: (r["vcs10"] or 0) < 40, None),
    ("見送り：高値期日まで30日以内", lambda r: r["kd"] is not None and 0 <= r["kd"] <= 30, None),
    ("優先：高値期日を過ぎた", None, lambda r: r["kd"] is not None and r["kd"] < 0),
]


def main():
    res, closes, brs = {}, {}, {}
    vixc = dl(["^VIX"])["^VIX"]["close"]
    for mkt in ("jp", "us"):
        is_jp = mkt == "jp"
        uni = pd.read_csv(os.path.join(ROOT, "data", f"universe_{mkt}.csv"), dtype=str)
        if is_jp:
            uni["mcap"] = pd.to_numeric(uni.get("mcap"), errors="coerce")
            uni = uni[uni["idx"].fillna("").str.contains("TOPIX") & (uni["mcap"] >= 1.0e11)]
            idx = dl(["1306.T"])["1306.T"]
            iw = dl(["IWF", "IWD"], adjusted=True)
            gv = A.gv_states((iw["IWF"]["close"] / iw["IWD"]["close"]).dropna())
            spy = None
            tick = [f"{c}.T" for c in uni["code"]]
        else:
            uni = uni[uni["idx"].fillna("") != ""]
            idx = dl(["^GSPC"])["^GSPC"]
            spy = dl(["SPY"])["SPY"]["close"]
            gv = None
            tick = [str(c).replace(".", "-") for c in uni["code"]]
        prices = dl(tick)
        br = breadth(prices)
        brs[mkt] = br
        print(mkt, "universe", len(tick), "downloaded", len(prices), flush=True)
        allrows = []
        for i, (t, df) in enumerate(prices.items()):
            closes[(mkt, t)] = df["close"]
            try:
                rows = RA.run_stock(df, is_jp, idx, vixc, spy, gv)
                if not rows:
                    continue
                fx = extra_feats(df, br)
            except Exception as e:  # noqa: BLE001
                print("fail", t, e, file=sys.stderr)
                continue
            for r in rows:
                r["tic"] = t
                row = fx.loc[pd.Timestamp(r["date"])]
                for k in ("d21", "d25", "e21", "vcs", "vcs10", "adr25", "adr10", "kd", "ka"):
                    v = row[k]
                    r[k] = None if not (v == v) else float(v)
            allrows += rows
            if i % 200 == 0:
                print(mkt, i, len(allrows), flush=True)
        res[mkt] = allrows
    # 騰落レシオそのものの性質（指数の20日・60日後）も残す
    L = ["# 騰落レシオ（25日）と指数のその後（自動生成）", "", "指数：日本株 TOPIX連動ETF（1306）、米国株 S&P500。区分ごとの20日後・60日後の上昇率の平均（％、日数）。", ""]
    for mkt, br in brs.items():
        ix = (dl(["1306.T"])["1306.T"] if mkt == "jp" else dl(["^GSPC"])["^GSPC"])["close"]
        f20 = (ix.shift(-20) / ix - 1) * 100
        f60 = (ix.shift(-60) / ix - 1) * 100
        d = pd.DataFrame({"adr": br["adr25"], "f20": f20.reindex(br.index), "f60": f60.reindex(br.index)}).dropna()
        L.append(f"## {mkt}")
        L.append("| 区分 | 全期間 20日後 | 全期間 60日後 | 2020–26 20日後 | 2020–26 60日後 | 日数（全期間） |")
        L.append("|---|---|---|---|---|---|")
        for lab, lo_, hi_ in [("〜70", 0, 70), ("70〜80", 70, 80), ("80〜100", 80, 100), ("100〜120", 100, 120), ("120〜130", 120, 130), ("130〜", 130, 1e9)]:
            m = (d["adr"] >= lo_) & (d["adr"] < hi_)
            r_ = d[m & (d.index >= "2020-01-01")]
            L.append(f"| {lab} | {d.loc[m, 'f20'].mean():+.2f} | {d.loc[m, 'f60'].mean():+.2f} | {r_['f20'].mean():+.2f} | {r_['f60'].mean():+.2f} | {int(m.sum())} |")
        L.append("")
    with open(os.path.join(OUT, "ext_breadth.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    with open(os.path.join(OUT, "ext_trades.json"), "w") as f:
        json.dump(res, f)
    summarize(res)
    tmp = tempfile.mkdtemp()
    RA.OUT = tmp
    RA.VARIANTS = VARIANTS
    RA.portfolio(res, closes)
    for ext in ("md", "json"):
        shutil.move(os.path.join(tmp, f"avwap_port.{ext}"), os.path.join(OUT, f"ext_port.{ext}"))
    p = os.path.join(OUT, "ext_port.md")
    s = open(p, encoding="utf-8").read().replace("# AVWAP を使った見送り・優先の運用", "# 騰落レシオ・乖離率・VCS・高値期日を使った見送り・優先の運用", 1)
    open(p, "w", encoding="utf-8").write(s)


if __name__ == "__main__":
    main()
