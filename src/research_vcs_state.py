"""TradingView の VCS（O9）に付ける札の成績。札の決め方は計算の前に固定：

- VCS は run.py の vcs_series（O9 と同じ式）、上昇トレンド・上抜けは vcsb.py（200日線の上で上向き・1年の高値から15%以内。10日高値を終値で初めて超えた日。前の日までの10日の VCS の最大が70以上）
- 値動きなし：20日の値幅の平均（ADR）が0.6%未満（買収などで止まった銘柄）。下の札より先に見る
- 抜けた：縮みのあとの上抜け（上昇トレンド）から、当日・1〜2日・3〜5日
- VCS 80以上・70〜79・60〜69・40〜59・40未満 × 上昇トレンドか、そうでないか（抜けたの期間を除く）
- 縮みの向き：VCS が5日前より+10以上・±10・−10以下（80以上の上昇トレンドで）
- 対象・買い方・差・合格は research_volbal.py と同じ（2001–15年で |t|≥3、2016–26年で |t|≥3、向きが全部同じ）。日本株と米国株
出力：research/vcs_state_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_ext as X  # noqa: E402
import research_volbal as R  # noqa: E402
import vcsb as VB  # noqa: E402

_feats = R.feats


def feats(d, is_jp):
    f = _feats(d, is_jp)
    if f is None:
        return None
    f = f[[k for k in f.columns if k in ("el", "p20", "p60") or k.startswith("s_") or k in [f"f{h}" for h in R.HZ]]].copy()
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    v = pd.Series(X.vcs_series(d), index=d.index)
    bo, up, _ = VB.parts(d)
    adr = ((d["high"] / d["low"] - 1) * 100).rolling(20).mean()
    dead = adr < .6
    e = bo & up & (v.shift(1).rolling(10).max() >= VB.MX)
    i = pd.Series(np.arange(len(d), dtype=float), index=d.index)
    ago = i - i.where(e).ffill()
    f["値動きなし（ADR 0.6%未満）"] = dead
    f["抜けた：当日"], f["抜けた：1〜2日後"], f["抜けた：3〜5日後"], f["抜けた：当日〜5日後"] = ~dead & (ago == 0), ~dead & ago.between(1, 2), ~dead & ago.between(3, 5), ~dead & (ago <= 5)
    f["抜けた：当日〜5日後で、まだ上昇トレンド"] = ~dead & (ago <= 5) & up
    f["（くらべ）縮みのない上抜け：当日"] = ~dead & bo & up & (v.shift(1).rolling(10).max() < VB.MX)
    rest = ~dead & ~(ago <= 5)
    for n, lo, hi in (("80以上", 80, 999), ("70〜79", 70, 80), ("60〜69", 60, 70), ("40〜59", 40, 60), ("40未満", -1, 40)):
        m = (v >= lo) & (v < hi)
        f[f"上昇トレンド・VCS {n}"], f[f"上昇でない・VCS {n}"] = rest & m & up, rest & m & ~up
    c5 = v - v.shift(5)
    q = rest & (v >= 80) & up
    f["上昇・80以上で、縮み中（5日で+10以上）"], f["上昇・80以上で、横ばい"], f["上昇・80以上で、ゆるみ（−10以下）"] = q & (c5 >= 10), q & (c5.abs() < 10), q & (c5 <= -10)
    return f


def main():
    import run as RUN
    R.feats, R.RANK = feats, {}
    L = ["# VCS の札の成績（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(R.ROOT, "data", f"universe_{m}.csv"), dtype=str)
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        px = RUN.download(tk, period="max")
        D = R.frame(px, m == "jp")
        px = None
        r, _ = R.report(D, "日本株" if m == "jp" else "米国株")
        L += r
        D = None
        open(os.path.join(R.ROOT, "research", "vcs_state_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
