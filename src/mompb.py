"""Momentum Pullback（強さが新高値なのに、株価は21日平均の近くにある銘柄）。oratnek さんの公開の条件（2026-12-15、x.com/oratnek_ill/status/2132713996713083385）を写したもの。
サイト（run.py）と検証（research_mpb.py）で同じ式を使う（ここ1か所だけ）。
- RS（1週・1か月・3か月・6か月）がすべて 97 以上。RS＝株価÷指数（米国 SPY・日本 TOPIX）の線が、その銘柄自身の過去 5・21・63・126 日の中で何番目か（100＝いちばん高い）
  （投稿の銘柄と突き合わせて決めた読み方。「全銘柄の中の順位」と読むと合わなかった。research/mpb_eval.md）
- ADR 4〜15%、52週高値から 25% 以内、21日の指数平均から 1 ADR 以内（下にいる銘柄も含む）
- 時価総額10億ドル以上・出来高の50日平均100万株以上・不動産を除く、は使う側で見る
"""
from __future__ import annotations

import pandas as pd

RS, ADR, HI, EMA = 97.0, (4.0, 15.0), .75, 1.0
SPAN = {"w1": 5, "m1": 21, "m3": 63, "m6": 126}


def feats(C, H, L, ix: pd.Series):
    """日×銘柄 の表（1銘柄の列でもよい）と指数の終値 → RS の4つの辞書、ADR、52週高値との比、21日の指数平均との離れ（ADR の何倍か）"""
    rl = C.div(ix, axis=0)
    rs = {k: rl.rolling(n).rank(pct=True) * 100 for k, n in SPAN.items()}
    adr = (H / L - 1).rolling(20, min_periods=15).mean() * 100
    hi = C / H.rolling(252, min_periods=126).max()
    ed = (C / C.ewm(span=21, adjust=False, min_periods=21).mean() - 1) * 100 / adr
    return rs, adr, hi, ed


def strong(rs):
    return (rs["w1"] >= RS) & (rs["m1"] >= RS) & (rs["m3"] >= RS) & (rs["m6"] >= RS)


def near(adr, hi, ed, lo: float = ADR[0]):
    return (adr >= lo) & (adr <= ADR[1]) & (hi >= HI) & (ed <= EMA)


def today(df: pd.DataFrame, ix: pd.Series, is_jp: bool) -> bool:
    """最後の足の日に条件に合うか（1銘柄）。出来高：米国は50日平均100万株以上、日本は売買代金の50日平均5億円以上"""
    d = df.iloc[-320:]
    if len(d) < 127 or ix is None:
        return False
    v = (d["close"] * d["volume"] if is_jp else d["volume"]).astype(float).iloc[-50:].mean()
    if not v >= (5e8 if is_jp else 1e6):
        return False
    rs, adr, hi, ed = feats(d["close"].astype(float), d["high"].astype(float), d["low"].astype(float), ix.reindex(d.index).ffill())
    return bool((strong(rs) & near(adr, hi, ed)).iloc[-1])
