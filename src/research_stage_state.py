"""TradingView の Stage Analysis（B5）に付ける札の成績。札の決め方は計算の前に固定（B5 v6 と同じ式。Stage 1〜4 と「判定なし」で、漏れも重なりも無い）：

- 週足：10・30・40週線、傾きは4週。日足：50・150・200日線、傾きは20日。下の「中期線」は 30週線・150日線
- Stage 2：終値＞中期線・中期線の傾き＞＋0.5%・短期線＞中期線。Stage 4：終値＜中期線・傾き＜−0.5%
- 傾きが±0.5%以内の残り：中期線が前より下なら Stage 1、上なら Stage 3。そのほか：終値が中期線より上なら Stage 2、下で傾きが＋0.5%超なら判定なし、残りは Stage 4
- Minervini 合格：Stage 2・終値＞短期＞中期＞長期・長期線の傾き＞＋0.1%・1年の高値から25%以内
- 週足は、その週の最後の営業日の引けで決まったものを、次の週の最後の営業日の前日まで使う（途中の週は使わない）。Stage に入って4週（20日）以内と、それより後も見る
- 対象・買い方・差・合格は research_volbal.py と同じ（2001–15年で |t|≥3、2016–26年で |t|≥3、向きが全部同じ）。日本株と米国株
出力：research/stage_state_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volbal as R  # noqa: E402

_feats = R.feats


def stage(c, h, a, b, e, g, y):
    """→ (Stage 0〜4。決められない所は NaN、Minervini 合格 0/1、続いて何本目か)"""
    s, m, lo = (c.rolling(n).mean() for n in (a, b, e))
    k, kl = (m - m.shift(g)) / m * 100, (lo - lo.shift(g)) / lo * 100
    s2, s4, fl = (c > m) & (k > .5) & (s > m), (c < m) & (k < -.5), k.abs() <= .5
    r = ~s2 & ~s4
    s1, s3 = fl & (m < m.shift(g)) & r, fl & (m > m.shift(g)) & r
    o = r & ~s1 & ~s3
    st = pd.Series(np.select([s2 | (o & (c > m)), s1, s3, o & (k > .5)], [2, 1, 3, 0], 4), index=c.index, dtype=float).where(k.notna())
    mv = ((st == 2) & (c > s) & (s > m) & (m > lo) & (kl > .1) & (c > h.rolling(y).max() * .75)).astype(float)
    return st, mv, st.groupby((st != st.shift(1)).cumsum()).cumcount() + 1


def feats(d, is_jp):
    f = _feats(d, is_jp)
    if f is None:
        return None
    f = f[[k for k in f.columns if k in ("el", "p20", "p60") or k.startswith("s_") or k in [f"f{h}" for h in R.HZ]]].copy()
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    c = d["close"].astype(float)
    h = d["high"].astype(float)
    for nm, C, H, (a, b, e, g, y), lim in (("日足", c, h, (50, 150, 200, 20, 252), 20), ("週足", None, None, (10, 30, 40, 4, 52), 4)):
        if C is None:
            w = d.index.to_period("W-FRI")
            C, H = c.groupby(w).last(), h.groupby(w).max()
        st, mv, n = stage(C, H, a, b, e, g, y)
        if nm == "週足":
            last = pd.Series(d.index, index=w).groupby(level=0).last()
            st, mv, n = (pd.Series(x.to_numpy(), index=pd.DatetimeIndex(last.to_numpy())).reindex(d.index).ffill() for x in (st, mv, n))
        for s, t in ((1, "S1 底固め"), (2, "S2 上昇"), (3, "S3 天井"), (4, "S4 下落"), (0, "判定なし")):
            q = st == s
            f[f"{nm} {t}"] = q
            if s:
                f[f"{nm} {t}：入って{lim}{nm[0]}以内"], f[f"{nm} {t}：{lim + 1}{nm[0]}目以降"] = q & (n <= lim), q & (n > lim)
        f[f"{nm} Minervini合格"] = mv == 1
    return f


def main():
    import run as RUN
    R.feats, R.RANK = feats, {}
    L = ["# Stage の札の成績（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(R.ROOT, "data", f"universe_{m}.csv"), dtype=str)
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        px = RUN.download(tk, period="max")
        D = R.frame(px, m == "jp")
        px = None
        r, _ = R.report(D, "日本株" if m == "jp" else "米国株")
        L += r
        D = None
        open(os.path.join(R.ROOT, "research", "stage_state_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
