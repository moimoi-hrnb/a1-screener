"""TradingView の Turnover-Weighted MACD（B1）に付ける札の成績。札の決め方は計算の前に固定（MACD の式は B1 v6 の初期値と同じ。6つの状態で、漏れも重なりも無い）：

- MACD：売買代金で加重した EMA の差。投げ売り（RSI14＜30・出来高が20本平均の2倍超・20本の安値割れ）から10本以内は、出来高の加重へ3本の EMA で移る。期間は月足 6・13・5、週足 8・21・8、日足 12・26・9（日足だけ3本で平滑化）
- σ ＝ MACD ÷ MACD の100本の標準偏差。100本そろわないときは σ を使わない
- 過熱：+2σ以上。売られすぎ：−2σ以下。そのほかは、上昇優勢：シグナルより上で0より上。調整中：シグナル以下で0より上。反発中：シグナルより上で0以下。下降優勢：シグナル以下で0以下
- 週足・月足は、その週・月の最後の営業日の引けで決まったものを、次の週・月の最後の営業日の前日まで使う（途中の足は使わない）。その状態に入って3か月・4週・20日以内と、それより後、シグナルを上抜け・下抜けした足も見る
- 対象・買い方・差・合格は research_volbal.py と同じ（2001–15年で |t|≥3、2016–26年で |t|≥3、向きが全部同じ）。日本株と米国株
出力：research/macd_state_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volbal as R  # noqa: E402

_feats = R.feats
ST = ((1, "上昇優勢"), (2, "調整中"), (3, "反発中"), (4, "下降優勢"), (5, "過熱"), (6, "売られすぎ"))


def macd(c, lo, v, f, s, g, k):
    """→ (MACD, シグナル, σ)。B1 v6 の初期値（ハイブリッド加重）と同じ"""
    e = lambda x, n: x.ewm(span=n, adjust=False).mean()
    d = c.diff()
    up, dn = (x.ewm(alpha=1 / 14, adjust=False).mean() for x in (d.clip(lower=0), (-d).clip(lower=0)))
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    cl = (rsi < 30) & (v > v.rolling(20).mean() * 2) & (lo < lo.rolling(20).min().shift(1))
    b = e((cl.astype(float).rolling(11, min_periods=1).max() > 0).astype(float), 3)
    w = v * c
    x = [e(c * w, n) / e(w, n) * (1 - b) + e(c * v, n) / e(v, n) * b for n in (f, s)]
    m = e(x[0] - x[1], k)
    sg = e(m, g)
    m[: s - 1], sg[: s + g - 2] = np.nan, np.nan
    return m, sg, m / m.rolling(100).std(ddof=0)


def state(m, sg, z):
    st = pd.Series(np.select([z >= 2, z <= -2, (m > sg) & (m > 0), m > 0, m > sg], [5, 6, 1, 2, 3], 4), index=m.index, dtype=float).where(sg.notna())
    return st, st.groupby((st != st.shift(1)).cumsum()).cumcount() + 1


def feats(d, is_jp):
    f = _feats(d, is_jp)
    if f is None:
        return None
    f = f[[k for k in f.columns if k in ("el", "p20", "p60") or k.startswith("s_") or k in [f"f{h}" for h in R.HZ]]].copy()
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    c, lo, v = (d[k].astype(float) for k in ("close", "low", "volume"))
    for nm, fr, p, lim, u in (("月足", "M", (6, 13, 5, 1), 3, "か月"), ("週足", "W-FRI", (8, 21, 8, 1), 4, "週"), ("日足", None, (12, 26, 9, 3), 20, "日")):
        C, Lo, V = c, lo, v
        if fr:
            w = d.index.to_period(fr)
            C, Lo, V = c.groupby(w).last(), lo.groupby(w).min(), v.groupby(w).sum()
        if len(C) < p[1] + p[2]:
            st = pd.Series(np.nan, index=d.index)
            n, x = st, st
        else:
            m, sg, z = macd(C, Lo, V, *p)
            st, n = state(m, sg, z)
            a = (m > sg).astype(float).where(sg.notna())
            x = a.diff()
            if fr:
                last = pd.Series(d.index, index=w).groupby(level=0).last()
                st, n, x = (pd.Series(q.to_numpy(), index=pd.DatetimeIndex(last.to_numpy())).reindex(d.index).ffill() for q in (st, n, x))
        for s, t in ST:
            q = st == s
            f[f"{nm} {t}"] = q
            f[f"{nm} {t}：入って{lim}{u}以内"], f[f"{nm} {t}：{lim + 1}{u}目以降"] = q & (n <= lim), q & (n > lim)
        f[f"{nm} シグナルを上抜けた足"], f[f"{nm} シグナルを下抜けた足"] = x == 1, x == -1
    return f


def main():
    import run as RUN
    R.feats, R.RANK = feats, {}
    L = ["# MACD の札の成績（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(R.ROOT, "data", f"universe_{m}.csv"), dtype=str)
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        px = RUN.download(tk, period="max")
        D = R.frame(px, m == "jp")
        px = None
        r, _ = R.report(D, "日本株" if m == "jp" else "米国株")
        L += r
        D = None
        open(os.path.join(R.ROOT, "research", "macd_state_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
