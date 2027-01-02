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


# ── v196：波の番号（TradingView の Liquidity Pools のラベルと同じ） ──
def arr(d):
    return [d[k].to_numpy(float) for k in ("high", "low", "close")]


def wave(d):
    return H.waves(H.swing_points(d), *arr(d))


def test_wave_numbers():
    d = path(120, 100, 130, 115, 150, 135, 170, 150, 190, 140)
    got = [(z, round(v), w) for _, z, v, w in H.number(H.swing_points(d))]
    # (0) 100 → 130・115 は番号なし（高値を切り上げる前）→ (1) 150 → (2) 135 → (3) 170 → (4) 150 → (5) 190
    assert got == [(-1, 100, 0), (1, 130, None), (-1, 115, None), (1, 150, 1), (-1, 135, 2), (1, 170, 3), (-1, 150, 4), (1, 190, 5)]
    w = wave(d)["w"]
    # 谷・山から5本後に、次の波になる
    assert [int(w[i]) for i in (12, 13, 36, 37, 44, 45, 52, 53, 60, 61, 68, 69)] == [0, 1, 1, 2, 1, 3, 3, 4, 4, 5, 5, 6]
    assert w[-1] == 0                                     # 140 は (4) の谷 150 を割った


def test_wave_low_moves_down_while_pulling_back():
    # 135 が (2) に見えたあと、前の高値を超えずに 120 まで下げた。起点 100 は守っている → まだ第2波
    d = path(120, 100, 130, 115, 150, 135, 142, 125, 155)
    r = wave(d)
    assert int(r["w"][45]) == 3 and int(r["w"][54]) == 2
    assert not r["x"][45]


def test_wave_today_values():
    d = path(120, 100, 130, 115, 150, 135, 160)
    w, ago, low, top, over, dep, since = H.wave_today(H.swing_points(d), *arr(d))
    assert (w, ago, over, dep, since) == (3, 8, 1, 30, 3) and abs(low - 134.9) < 1e-9 and abs(top - 150.1) < 1e-9
    assert H.wave_today(H.swing_points(path(100, 130)), *arr(path(100, 130))) is None   # 谷がまだ無い


def test_wave_marks_are_tentative_until_next_higher_high():
    p = H.swing_points(path(120, 100, 130, 115, 150, 135, 145))
    assert H.marks(p) == [0, None, None, 1, -3]            # (2?) は仮
    p = H.swing_points(path(120, 100, 130, 115, 150, 135, 170, 160))
    assert H.marks(p) == [0, None, None, 1, 2, 3]


def test_wave_does_not_look_ahead():
    rng = np.random.default_rng(3)
    c = 100 * np.exp(np.cumsum(rng.normal(.0005, .02, 400)))
    d = pd.DataFrame({"open": c, "high": c * 1.006, "low": c * .994, "close": c, "volume": 1e6})
    f = wave(d)
    for t in range(60, 400, 7):
        g = wave(d.iloc[:t])
        assert g["w"][-1] == f["w"][t - 1] and g["x"][-1] == f["x"][t - 1] and g["b"][-1] == f["b"][t - 1]


def test_equal_prices_take_the_later_bar():
    """同じ高さが並んだら、いちばん後ろの足が山・谷（ta.pivothigh・pivotlow と同じ。2027-01-02 に TradingView の印と照らした）"""
    hi = [100, 101, 102, 103, 104, 110, 108, 110, 107, 106, 105, 104, 103, 102]
    d = pd.DataFrame({"high": [float(x) for x in hi], "low": [x - 5.0 for x in hi], "close": [float(x) for x in hi]})
    assert [(i, z) for i, z, *_ in H.swing_points(d)] == [(7, 1)]
    e = pd.DataFrame({"high": 305.0 - d["low"], "low": 300.0 - d["high"], "close": 300.0 - d["close"]})
    assert [(i, z) for i, z, *_ in H.swing_points(e)] == [(7, -1)]
