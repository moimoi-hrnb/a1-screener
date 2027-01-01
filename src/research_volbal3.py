"""B24 の背景の最終点検（日本株）。「買われすぎ 30以上」「差5日以上」で問題ないか。

見ること（計算の前に固定）：
- 帯：50日の偏りが 15〜20・20〜25・25〜30・30〜40・40以上 のそれぞれ（逆算ではなく直接）
- 数字を動かす：25・35・40以上、数える期間 40日（30×0.8=24以上）・60日（36以上）
- 一部だけの効き目か：売買代金（10億円以上／未満）、25日線から+15%未満／以上、直近5日に3倍以上の出来高があった／無かった、紫になって5日以内／21日以上、上場して100〜250本目
- 緑（差5日以上）・赤（−5日以下）を、いまの B24 と同じ条件で（緑は偏り15未満だけ、紫を除く）
- 対象・買い方・差・期間・合格は research_volbal.py と同じ。合格＝2001–15年で |t|≥3、2016–26年で |t|≥3、向きが全部同じ
出力：research/volbal3_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volbal as R  # noqa: E402
import research_volbal2 as Q  # noqa: E402

_feats = R.feats


def feats(d, is_jp):
    f = _feats(d, is_jp)
    if f is None:
        return None
    f = f[[k for k in f.columns if k in ("el", "p20", "p60") or k.startswith("s_") or k in [f"f{h}" for h in R.HZ]]].copy()
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    c, v = d["close"].astype(float), d["volume"].astype(float)
    n, ex, _, _ = Q.parts(c, v)
    a, i, tv = v.rolling(50).mean(), np.arange(len(d)), (c * v).rolling(20).mean()
    day = (v / a - 1).clip(lower=0) * ((c > c.shift(1)).astype(int) - (c < c.shift(1)).astype(int))
    f["el"] = (tv >= 1e8) & (i >= 100) & ((c / c.shift(1) - 1).abs() < .6)
    old = pd.Series(i >= 250, index=d.index)
    for lo, hi in ((15, 20), (20, 25), (25, 30), (30, 40), (40, 1e9)):
        f[f"帯 {lo}〜{hi if hi < 1e9 else ''}"] = old & (ex >= lo) & (ex < hi)
    f["帯 15〜30（色を外した所）"] = old & (ex >= 15) & (ex < 30)
    for t in (15, 20, 25, 30, 35, 40):
        f[f"{t}以上"] = old & (ex >= t)
    f["40日で24以上"], f["60日で36以上"] = old & (day.rolling(40).sum() >= 24), old & (day.rolling(60).sum() >= 36)
    P = old & (ex >= 30)
    d25, sg = c / c.rolling(25).mean() - 1, (v / a >= 3).rolling(5).max().eq(1)
    run = P.astype(int).groupby((~P).cumsum()).cumsum()
    for k, m in (("売買代金10億円以上", tv >= 1e9), ("売買代金10億円未満", tv < 1e9), ("25日線から+15%未満", d25 < .15), ("25日線から+15%以上", d25 >= .15), ("直近5日に急増あり", sg), ("直近5日に急増なし", ~sg), ("紫になって5日以内", run.between(1, 5)), ("紫になって21日以上", run >= 21)):
        f[f"紫・{k}"] = P & m
    f["紫・上場して100〜250本目"] = ~old & (ex >= 30)
    f["（くらべ）25日線から+15%以上（紫でない）"] = old & ~P & (d25 >= .15)
    f["（くらべ）直近5日に急増あり（紫でない）"] = old & ~P & sg
    f["緑（B24と同じ）"], f["赤（B24と同じ）"] = old & (n >= 5) & (ex < 15), old & (n <= -5) & ~P
    f["色なし（B24）"] = old & ~P & ~f["緑（B24と同じ）"] & ~f["赤（B24と同じ）"]
    return f


def main():
    import run as RUN
    R.feats, R.RANK = feats, {}
    uni = pd.read_csv(os.path.join(R.ROOT, "data", "universe_jp.csv"), dtype=str)
    D = R.frame(RUN.download([f"{c}.T" for c in uni["code"]], period="max"), True)
    L = ["# B24 の背景の最終点検（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    P, k = D["30以上"], "x60"
    L += ["## 年ごと（紫＝30以上、60営業日後、全体との差）", "", "、".join(f"{y} {g[k].mean():+.1f}（{len(g):,}日・{g['date'].nunique()}営業日）" for y, g in D[P & D[k].notna()].groupby("y")), ""]
    r, _ = R.report(D, "日本株")
    open(os.path.join(R.ROOT, "research", "volbal3_eval.md"), "w", encoding="utf-8").write("\n".join(L + r) + "\n")
    print("\n".join(L + r))


if __name__ == "__main__":
    main()
