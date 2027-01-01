"""TradingView の RSI ダイバージェンス（B21）に付ける札の成績。札の決め方は計算の前に固定：

- RSI は14日（Wilder）。買われすぎ70以上・売られすぎ30以下。B21 の初期値と同じ
- ダイバージェンスは B21 の core() と同じ（TradingView 内蔵と同じ見つけ方）：RSI の谷・山は左5本・右5本。1つ前の谷・山が6〜61本前。強気＝安値は切り下げ・RSI は切り上げ、弱気＝高値は切り上げ・RSI は切り下げ、隠れ強気＝安値は切り上げ・RSI は切り下げ、隠れ弱気＝高値は切り下げ・RSI は切り上げ
- 確定＝谷・山の5日後（右5本がそろった日）。その日から5日以内を「出ている」とする。仮＝右2本で見つけた日（点線が出た日）。圏内＝2つの谷のどちらかが30以下（山なら70以上）
- 今日圏に入った・今日圏から戻った、圏の中にいる（70〜80・80以上・20〜30・20未満）、その間の水準（30〜40・40〜50・50〜60・60〜70）
- 後から見ると必ず谷・山から始まるが、谷・山の日には買えないので、確定した日（仮は仮の線が出た日）の翌日の寄りで買う
- 対象・買い方・差・合格は research_volbal.py と同じ（2001–15年で |t|≥3、2016–26年で |t|≥3、向きが全部同じ）。日本株と米国株
出力：research/rsi_state_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volbal as R  # noqa: E402

_feats = R.feats
OB, OS, KEEP = 70, 30, 5


def rsi(c, n=14):
    """ta.rsi と同じ（最初の n 本は単純平均、そのあとは Wilder の平均）"""
    d = c.diff().to_numpy()
    out = np.full(len(d), np.nan)
    if len(d) <= n:
        return out
    u, w = np.where(d > 0, d, 0.0), np.where(d < 0, -d, 0.0)
    a, b = u[1:n + 1].mean(), w[1:n + 1].mean()
    for i in range(n, len(d)):
        if i > n:
            a, b = (a * (n - 1) + u[i]) / n, (b * (n - 1) + w[i]) / n
        out[i] = 100.0 if b == 0 else 0.0 if a == 0 else 100 - 100 / (1 + a / b)
    return out


def pivots(x, left, right, low):
    """谷（low）・山が確定した足の番号。谷・山そのものは right 本前"""
    s = pd.Series(x if low else -x)
    m = s.rolling(left + right + 1).min().to_numpy()
    k = np.flatnonzero(s.shift(right).to_numpy() == m)
    return k[k >= left + right]


def divs(r, lo, hi, left=5, right=5):
    """→ {名前: 確定した足の印}。r は RSI"""
    o = {k: np.zeros(len(r), bool) for k in ("bull", "hbull", "bear", "hbear", "bullz", "bearz")}
    for low, px in ((True, lo), (False, hi)):
        p = pivots(r, left, right, low)
        for a, b in zip(p[:-1], p[1:]):
            if not 5 <= b - a - 1 <= 60:
                continue
            r1, r2, p1, p2 = r[a - right], r[b - right], px[a - right], px[b - right]
            if low:
                if p2 < p1 and r2 > r1:
                    o["bull"][b], o["bullz"][b] = True, min(r1, r2) <= OS
                elif p2 > p1 and r2 < r1:
                    o["hbull"][b] = True
            elif p2 > p1 and r2 < r1:
                o["bear"][b], o["bearz"][b] = True, max(r1, r2) >= OB
            elif p2 < p1 and r2 > r1:
                o["hbear"][b] = True
    return o


def feats(d, is_jp):
    f = _feats(d, is_jp)
    if f is None:
        return None
    f = f[[k for k in f.columns if k in ("el", "p20", "p60") or k.startswith("s_") or k in [f"f{h}" for h in R.HZ]]].copy()
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    c, lo, hi = d["close"].astype(float), d["low"].astype(float).to_numpy(), d["high"].astype(float).to_numpy()
    x = rsi(c)
    r, p = pd.Series(x, index=d.index), pd.Series(x, index=d.index).shift(1)
    for n, a, b in (("20未満", -1, 20), ("20〜30", 20, 30), ("30〜40", 30, 40), ("40〜50", 40, 50), ("50〜60", 50, 60), ("60〜70", 60, 70), ("70〜80", 70, 80), ("80以上", 80, 101)):
        f[f"RSI {n}"] = (r >= a) & (r < b)
    f["買われすぎ（70以上）"], f["売られすぎ（30以下）"] = r >= OB, r <= OS
    f["今日、買われすぎに入った"], f["今日、買われすぎから戻った"] = (r > OB) & (p <= OB), (r < OB) & (p >= OB)
    f["今日、売られすぎに入った"], f["今日、売られすぎから戻った"] = (r < OS) & (p >= OS), (r > OS) & (p <= OS)
    v, e = divs(x, lo, hi), divs(x, lo, hi, 5, 2)
    w = lambda a, n=KEEP: pd.Series(a, index=d.index).rolling(n + 1, min_periods=1).max().eq(1)  # noqa: E731
    for k, n in (("bull", "強気ダイバージェンス"), ("bear", "弱気ダイバージェンス"), ("hbull", "隠れ強気"), ("hbear", "隠れ弱気")):
        f[f"{n}：確定した日"], f[f"{n}：確定から5日以内"] = v[k], w(v[k])
    f["強気（売られすぎ圏）：確定から5日以内"], f["弱気（買われすぎ圏）：確定から5日以内"] = w(v["bullz"]), w(v["bearz"])
    f["強気（圏の外）：確定から5日以内"], f["弱気（圏の外）：確定から5日以内"] = w(v["bull"] & ~v["bullz"]), w(v["bear"] & ~v["bearz"])
    f["仮の強気：線が出た日"], f["仮の弱気：線が出た日"] = e["bull"], e["bear"]
    f["仮の強気（売られすぎ圏）：線が出た日"], f["仮の弱気（買われすぎ圏）：線が出た日"] = e["bullz"], e["bearz"]
    return f


def main():
    import run as RUN
    R.feats, R.RANK = feats, {}
    L = ["# RSI ダイバージェンスの札の成績（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(R.ROOT, "data", f"universe_{m}.csv"), dtype=str)
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        px = RUN.download(tk, period="max")
        D = R.frame(px, m == "jp")
        px = None
        r, _ = R.report(D, "日本株" if m == "jp" else "米国株")
        L += r
        D = None
        open(os.path.join(R.ROOT, "research", "rsi_state_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
