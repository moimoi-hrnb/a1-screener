"""安値の切り上げ（src/hl.py）"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import hl as H  # noqa: E402


def path(*pts, step=8):
    """曲がり角の値段を順につなぐ（1区間8本）"""
    c = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        c += list(np.linspace(a, b, step + 1)[1:])
    c = np.array(c, float)
    return pd.DataFrame({"open": c, "high": c + .1, "low": c - .1, "close": c, "volume": 1e6}, index=pd.bdate_range("2024-01-01", periods=len(c)))


def now(d):
    return H.today(H.swing_points(d), d["low"].to_numpy(float))


def test_higher_and_lower_low():
    a = now(path(120, 100, 130, 110, 140))
    assert a[:3] == [1, 1, 8] and abs(a[3] - 109.9) < 1e-9 and a[4] == 0
    assert now(path(120, 100, 130, 90, 140))[:2] == [-1, 0]
    assert now(path(120, 100, 130)) is None            # 比べる谷がまだ無い


def test_streak_and_reset():
    assert now(path(120, 100, 130, 110, 140, 120, 150, 130, 160))[1] == 3
    assert now(path(120, 100, 130, 110, 140, 105, 150, 130, 160))[:2] == [1, 1]   # 切り下げをはさむと数え直し


def test_broken_low():
    d = path(120, 100, 130, 110, 140, 105)
    assert now(d)[0] == 1 and now(d)[4] == 1            # 新しい谷が決まる前に、前の谷を割った


def test_chart_position_of_a_new_listing():
    pts = [(3, -1, 9.0, 0, 0), (8, 1, 12.0, 0, 0)]
    assert H.tail(pts, 10, 250) == pts                    # 250本に満たなければ、そのまま
    assert H.tail(pts, 255, 250) == [(3, 1, 12.0, 0, 0)]  # 250本を超えた分だけ前へ


def test_known_only_after_five_bars():
    d = path(120, 100, 130, 110, 140)
    lo = d["low"].to_numpy(float)
    k, _, at, _ = H.series(H.swing_points(d), lo)
    i = int(np.argmin(np.where(np.arange(len(lo)) > 16, lo, 999)))
    assert k[i + 4] == 0 and k[i + 5] == 1 and at[i + 5] == i
    for t in range(20, len(d)):                          # 途中で切っても同じ（先を見ていない）
        q = now(d.iloc[:t + 1])
        assert (q[0] if q else 0) == k[t]
