"""Momentum Pullback（強く上げた銘柄の押し目）。oratnek さんの公開の条件（2026-12-15、x.com/oratnek_ill/status/2132713996713083385）を写したもの。
サイト（run.py）と検証（research_mpb.py）で同じ式を使う（ここ1か所だけ）。
- 騰落の順位（1週間・1か月・3か月・6か月。その日の全銘柄の中の百分位）が 97 以上
- ADR 4〜15%、52週高値から 25% 以内、21日の指数平均から 1 ADR 以内（下にいる銘柄も含む）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RS, ADR, HI, EMA = 97.0, (4.0, 15.0), .75, 1.0
SPAN = {"w1": 5, "m1": 21, "m3": 63, "m6": 126}


def feats(C: pd.DataFrame, H: pd.DataFrame, L: pd.DataFrame):
    """日×銘柄 の表 → 騰落（％の表の辞書）、ADR、52週高値との比、21日の指数平均との離れ（ADR の何倍か）"""
    ret = {k: C / C.shift(n) - 1 for k, n in SPAN.items()}
    adr = (H / L - 1).rolling(20, min_periods=15).mean() * 100
    hi = C / H.rolling(252, min_periods=126).max()
    ed = (C / C.ewm(span=21, adjust=False, min_periods=21).mean() - 1) * 100 / adr
    return ret, adr, hi, ed


def rank(x: pd.DataFrame, ok: pd.DataFrame) -> pd.DataFrame:
    """その日の対象銘柄の中での百分位（0〜100）"""
    return x.where(ok).rank(axis=1, pct=True) * 100


def base(adr, hi, ed):
    return (adr >= ADR[0]) & (adr <= ADR[1]) & (hi >= HI) & (ed <= EMA)
