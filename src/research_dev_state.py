"""TradingView の MA Deviation（B28）に付ける札の成績。札の決め方は計算の前に固定：

- 乖離率＝終値÷21日の単純移動平均−1。中心＝乖離率の42日平均、帯＝中心±2σ（母標準偏差。ta.stdev と同じ）。お手本の公開コード（MA Deviation）の初期値と同じ
- ＋2σ超え・−2σ割れ（日ごと、今日入った・続いて何日目・今日戻った）
- 帯の中を、乖離率の符号（移動平均の上・下）と、中心より上・下で分ける。上半分・下半分の外側（±1〜2σ）も見る
- 対象・買い方・差・合格は research_volbal.py と同じ（2001–15年で |t|≥3、2016–26年で |t|≥3、向きが全部同じ）。日本株と米国株
出力：research/dev_state_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volbal as R  # noqa: E402

_feats = R.feats


def feats(d, is_jp):
    f = _feats(d, is_jp)
    if f is None:
        return None
    f = f[[k for k in f.columns if k in ("el", "p20", "p60") or k.startswith("s_") or k in [f"f{h}" for h in R.HZ]]].copy()
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    c = d["close"].astype(float)
    r = (c / c.rolling(21).mean() - 1) * 100
    mid, sd = r.rolling(42).mean(), r.rolling(42).std(ddof=0)
    z = ((r - mid) / sd.where(sd > 0)).fillna(0)
    up, dn = z > 2, z < -2
    f["＋2σ超え"], f["−2σ割れ"] = up, dn
    i = pd.Series(np.arange(len(d), dtype=float), index=d.index)
    for n, m in (("＋2σ超え", up), ("−2σ割れ", dn)):
        k = i - i.where(~m).ffill().fillna(-1)
        f[f"{n}：今日入った"], f[f"{n}：2日目"], f[f"{n}：3日目以降"] = m & (k == 1), m & (k == 2), m & (k >= 3)
        f[f"{n}：今日戻った"] = ~m & m.shift(1, fill_value=False)
    b = ~up & ~dn
    f["帯の中・移動平均より上"], f["帯の中・移動平均より下"] = b & (r > 0), b & (r <= 0)
    f["帯の中・中心より上"], f["帯の中・中心より下"] = b & (z > 0), b & (z <= 0)
    f["帯の中・移動平均より上で中心より上"], f["帯の中・移動平均より上で中心より下"] = b & (r > 0) & (z > 0), b & (r > 0) & (z <= 0)
    f["帯の中・移動平均より下で中心より上"], f["帯の中・移動平均より下で中心より下"] = b & (r <= 0) & (z > 0), b & (r <= 0) & (z <= 0)
    f["＋1〜2σ"], f["−1〜−2σ"] = b & (z >= 1), b & (z <= -1)
    return f


def main():
    import run as RUN
    R.feats, R.RANK = feats, {}
    L = ["# 乖離率の札の成績（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(R.ROOT, "data", f"universe_{m}.csv"), dtype=str)
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        px = RUN.download(tk, period="max")
        D = R.frame(px, m == "jp")
        px = None
        r, _ = R.report(D, "日本株" if m == "jp" else "米国株")
        L += r
        D = None
        open(os.path.join(R.ROOT, "research", "dev_state_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
