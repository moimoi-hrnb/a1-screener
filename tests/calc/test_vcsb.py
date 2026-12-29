"""縮みのあとの上抜け（src/vcsb.py）"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import vcsb as V  # noqa: E402


def df(tail):
    c = np.r_[np.linspace(500, 1000, 300), np.full(12, 1000.0), tail]
    return pd.DataFrame({"open": c, "high": c + 2, "low": c - 2, "close": c, "volume": 1e6}, index=pd.bdate_range("2024-01-01", periods=len(c)))


hi = lambda d: np.full(len(d), 75.0)  # noqa: E731


def test_breakout_after_contraction():
    assert V.ago(df([1001]), hi, 1e8) is None                 # 高値（1002）をまだ超えていない
    assert V.ago(df([1010]), hi, 1e8) == (0, 75)
    assert V.ago(df([1010, 1015, 1012]), hi, 1e8) == (2, 75)  # 続けて上げた日は数えない（最初の日だけ）
    assert V.ago(df([1010] + [1005] * 6), hi, 1e8) is None    # 6本より前


def test_needs_contraction_trend_and_turnover():
    assert V.ago(df([1010]), lambda d: np.full(len(d), 69.0), 1e8) is None
    assert V.ago(df([1010]), hi, 1e10) is None
    d = df([1010])
    d[["open", "high", "low", "close"]] = d[["open", "high", "low", "close"]].to_numpy()[::-1]   # 下げの中
    assert V.ago(d, hi, 1e8) is None


def test_vcs_of_the_day_itself_is_not_used():
    d = df([1010])
    assert V.ago(d, lambda x: np.r_[np.zeros(len(x) - 1), 90.0], 1e8) is None
