"""v139 検証：分野・テーマ(新)（有報の「事業の内容」から判定）の強さで、A1 の合図の成績は変わるか（日本株）。
先読みを避けるため、その時点で出ていた有報で判定したテーマを使う：
  2019-07〜2022-06 の合図 → 2019-06-30 時点の有報（build/edinet_biz/themes_2019-06-30.json）
  2022-07〜2025-06 の合図 → 2022-06-30 時点（themes_2022-06-30.json）
  2025-07〜        の合図 → 今の判定（data/themes_new_jp.json。1年余りの先読みが少しある）
テーマの強さ＝構成銘柄の63日の騰落率の中央値を、テーマどうしで順位（0〜1）。合図の銘柄の値＝入っているテーマのうち最も強いテーマの順位
（サイトの「分野・テーマ(新)」の列の色と同じ。ただしテーマの辞書は今のもの＝テーマの選び方そのものに後知恵が少し入る）
比べるもの：同じ合図で、業種の強さ（3か月、サイトの secR3 と同じ作り方）
成績：同じ月の合図の平均との差（％）／対数平均（％）／回数
出力：research/themes_new_summary.md"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cloud as RC  # noqa: E402
import research_rank2 as R2  # noqa: E402

ROOT = R2.ROOT
OUT = R2.OUT
SNAP = [("2019-07-01", "2022-07-01", os.path.join(ROOT, "build", "edinet_biz", "themes_2019-06-30.json")),
        ("2022-07-01", "2025-07-01", os.path.join(ROOT, "build", "edinet_biz", "themes_2022-06-30.json")),
        ("2025-07-01", "2099-01-01", os.path.join(ROOT, "data", "themes_new_jp.json"))]


def members(fn):
    js = json.load(open(fn, encoding="utf-8"))
    return {th["t"]: [f"{m['code']}.T" for m in th["members"]] for ths in js["fields"].values() for th in ths}


def main():
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    df = df[df["date"] >= "2019-07-01"].reset_index(drop=True)
    snaps = []
    for a, z, fn in SNAP:
        if not os.path.exists(fn):
            print("missing", fn)
            return
        snaps.append((a, z, members(fn)))
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    sec = {f"{c}.T": s for c, s in zip(uni["code"], uni["sector"].fillna(""))}
    tick = sorted(set(sec) | set(df["tic"]) | {t for _, _, M in snaps for v in M.values() for t in v})
    prices = RC.dl(tick)
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    C = C[C.index >= pd.Timestamp("2018-06-01")].astype("float32")
    r63 = C / C.shift(63) - 1
    print("prices", C.shape, flush=True)
    # 業種の強さ
    cols = [c for c in C.columns if sec.get(c)]
    g = pd.Series({c: sec[c] for c in cols})
    med = r63[cols].T.groupby(g).median().T
    cnt = C[cols].notna().T.groupby(g).sum().T
    RS = med.where(cnt >= 5).rank(axis=1, pct=True)
    pos = C.index.get_indexer(pd.to_datetime(df["date"]))
    gi = RS.columns.get_indexer([sec.get(t, "") for t in df["tic"]])
    v = np.full(len(df), np.nan)
    ok = (pos >= 0) & (gi >= 0)
    v[ok] = RS.to_numpy()[pos[ok], gi[ok]]
    df["sec"] = v
    # テーマの強さ（その時点の有報で判定したテーマ）
    th = np.full(len(df), np.nan)
    nth = np.zeros(len(df))
    for a, z, M in snaps:
        names = [k for k, v in M.items() if len([t for t in v if t in r63.columns]) >= 5]
        med = pd.DataFrame({k: r63[[t for t in M[k] if t in r63.columns]].median(axis=1, skipna=True) for k in names})
        cnt = pd.DataFrame({k: C[[t for t in M[k] if t in C.columns]].notna().sum(axis=1) for k in names})
        TR = med.where(cnt >= 5).rank(axis=1, pct=True)
        inv = {}
        for k in names:
            for t in M[k]:
                inv.setdefault(t, []).append(k)
        sel = np.where((df["date"] >= a) & (df["date"] < z))[0]
        for i in sel:
            ks = inv.get(df.at[i, "tic"], [])
            nth[i] = len(ks)
            if not ks or pos[i] < 0:
                continue
            vals = TR.iloc[pos[i]][ks].dropna()
            if len(vals):
                th[i] = float(vals.max())
        print("snapshot", a, "themes", len(names), "signals", len(sel), "with theme", int(np.isfinite(th[sel]).sum()), flush=True)
    df["th"] = th
    lr = np.log1p(df["ret"].clip(-0.99, None))
    PER = [("2019-07〜2026", "2019-07-01", "2099"), ("2019-07〜2022-06", "2019-07-01", "2022-07-01"),
           ("2022-07〜2025-06", "2022-07-01", "2025-07-01"), ("2025-07〜", "2025-07-01", "2099")]

    def row(mask, lab):
        cells = []
        for _, a, z in PER:
            m = mask & (df["date"] >= a) & (df["date"] < z)
            n = int(m.sum())
            if n < 30:
                cells.append(f"—（{n}回）")
                continue
            yd = df.loc[m, "yd"] * 100
            cells.append(f"{yd.mean():+.2f}±{yd.std() / np.sqrt(n):.2f}／{lr[m].mean() * 100:+.1f}／{n}")
        return f"| {lab} | " + " | ".join(cells) + " |"
    H = "| 区分 | " + " | ".join(p[0] for p in PER) + " |"
    S = "|---|" + "---|" * len(PER)
    L = ["# 分野・テーマ(新) の強さの検証（その時点の有報で判定。自動生成）", "",
         f"日本株の A1 の合図 {len(df)} 回（2019-07〜）。テーマに入っている合図 {int(np.isfinite(th).sum())} 回。値＝同じ月の合図の平均との差（％）±標準誤差／対数平均（％）／回数。", ""]
    L += ["## (1) 分野・テーマ(新) の強さ（入っているテーマのうち最強の順位）の5段階", "", H, S]
    bins = [(0.8, 1.01, "上位20%"), (0.6, 0.8, "上位20〜40%"), (0.4, 0.6, "上位40〜60%"), (0.2, 0.4, "上位60〜80%"), (0, 0.2, "下位20%")]
    for lo, hi, lab in bins:
        L.append(row((df["th"] >= lo) & (df["th"] < hi), lab))
    L.append(row(df["th"].isna(), "テーマなし"))
    L += ["", "## (2) 上位40%（サイトの緑・絞り込み）とそれ以外", "", H, S,
          row(df["th"] > 0.6, "分野・テーマ(新) 上位40%"), row(df["th"] <= 0.6, "分野・テーマ(新) それ以外"),
          row(df["sec"] > 0.6, "（比較）業種 上位40%"), row(df["sec"] <= 0.6, "（比較）業種 それ以外"), ""]
    L += ["## (3) 業種と組み合わせ：業種の強さで分けたうえで、テーマの強さが足しになるか", "", H, S]
    for sl, sm in (("業種 上位40%", df["sec"] > 0.6), ("業種 それ以外", df["sec"] <= 0.6)):
        L.append(row(sm & (df["th"] > 0.6), f"{sl} × テーマ 上位40%"))
        L.append(row(sm & (df["th"] <= 0.6), f"{sl} × テーマ それ以外"))
        L.append(row(sm & df["th"].isna(), f"{sl} × テーマなし"))
    open(os.path.join(OUT, "themes_new_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
