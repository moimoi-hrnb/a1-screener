"""Momentum Pullback（src/mompb.py）"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import mompb as M  # noqa: E402

IX = pd.bdate_range("2025-01-01", periods=320)


def mk(c, v=2e6, w=.025):
    return pd.DataFrame({"open": c, "high": c * (1 + w), "low": c * (1 - w), "close": c, "volume": v}, index=IX)


FLAT = np.full(320, 100.0) + np.sin(np.arange(320)) * .3
DOWN = pd.Series(np.r_[np.full(290, 500.0), np.linspace(499, 420, 30)], index=IX)   # 指数だけ下げる
UPIX = pd.Series(np.linspace(300, 500, 320), index=IX)


def test_holds_up_while_index_falls():
    c = FLAT.copy(); c[-1] = 100.5
    assert M.today(mk(c), DOWN, False)
    assert not M.today(mk(c), UPIX, False)                       # 指数より弱い
    assert not M.today(mk(c, v=9e5), DOWN, False)                # 出来高が足りない
    assert not M.today(mk(c, v=2e6), DOWN, True)                 # 日本株は売買代金5億円以上（2億円しかない）
    assert M.today(mk(c, v=6e6), DOWN, True)
    assert not M.today(mk(c, w=.01), DOWN, False)                # ADR が小さい


def test_far_from_ema_or_high_is_out():
    c = FLAT.copy(); c[-1] = 110
    assert not M.today(mk(c), DOWN, False)                       # 21日平均から離れすぎ
    c = FLAT.copy(); c[100:110] = 160; c[-1] = 100.5
    assert not M.today(mk(c), DOWN, False)                       # 52週高値から25%より下
    assert not M.today(mk(FLAT).iloc[-100:], DOWN, False)        # 足が足りない
