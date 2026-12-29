"""IPO base（src/ipo.py）。作り物の足で、買いポイント・上抜け・崩れ・後から変わらないことを確かめる"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import ipo as I  # noqa: E402

CUP = [44, 50, 60, 65] + list(np.linspace(60, 38, 10)) + list(np.linspace(40, 56, 8)) + [54, 53, 53, 53.5]


def bars(high):
    h = np.array(high, float)
    return h - 1, h, h - 2, h - 1, np.full(len(h), 1e6)


def test_handle_is_the_buy_point():
    s, e = I.base(*bars(CUP))
    assert e is None and s["s"] == "base" and s["k"] == "k" and s["pv"] == 56 and s["hi"] == 65
    s, e = I.base(*bars(CUP + [58]))
    assert e["t"] == len(CUP) and e["pv"] == 56 and e["k"] == "k"


def test_high_is_the_buy_point_without_handle():
    s, e = I.base(*bars([10, 12, 15] + [13] * 9))
    assert s["s"] == "base" and s["k"] == "h" and s["pv"] == 15 and s["len"] == 10
    assert I.base(*bars([10, 12, 15] + [13] * 3))[0]["s"] == "new"          # まだ7本たっていない
    assert I.base(*bars([10, 12, 15] + [13] * 9 + [15.5]))[1] is None        # 場中だけ超えて、終値は超えていない


def test_too_deep_is_broken():
    assert I.base(*bars([10, 20] + [15, 12, 9, 9, 9, 9, 9, 9, 9]))[0]["s"] == "broken"


def test_breakout_never_changes_later():
    rng = np.random.default_rng(5)
    for _ in range(60):
        h = 100 * np.exp(np.cumsum(rng.normal(0, .04, 120)))
        a = bars(h)
        e = I.base(*a)[1]
        if e:
            t = e["t"]
            assert I.base(*(x[:t + 1] for x in a))[1]["t"] == t and I.base(*(x[:t] for x in a))[1] is None


def test_state_needs_bars_from_listing_day():
    o, h, lo, c, v = bars(CUP)
    d = pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": v}, index=pd.bdate_range("2026-10-01", periods=len(h)))
    assert I.state(d, "2026-10-01")["s"] == "base" and I.state(d, "2026-08-01")["s"] == "na"
