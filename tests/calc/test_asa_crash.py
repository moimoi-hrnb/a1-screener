"""朝の型（src/asa.py）と相場全体の急落（src/crash.py）"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import asa as Y  # noqa: E402
import crash as K  # noqa: E402


def row(**k):
    return {**dict(up=0.0, d25=0.0, tv=50.0, mcap=500.0, lo63=1.2, sector="他"), **k}


def kinds(rows, ix=0.0):
    Y.tag(rows, ix)
    return [r.get("asa", "") for r in rows]


def test_a_is_the_laggard_of_a_strong_sector():
    hot = [row(sector="鉄鋼", up=u) for u in (6.0, 3.0, 3.0, 1.0, -0.5)]     # 業種の中央値 +3%
    assert kinds([dict(x) for x in hot] + [row() for _ in range(3)]) == ["", "", "", "A", "", "", "", ""]
    r = [dict(x) for x in hot]
    r[3]["d25"] = 12.0                                                        # もう上がっている
    assert "A" not in kinds(r + [row()])[3]
    weak = [row(sector="鉄鋼", up=u) for u in (1.4, 1.4, 0.5)]                # 業種が +1.5% に届かない
    assert not any("A" in k for k in kinds(weak))


def test_b_c_d_boundaries():
    assert kinds([row(tv=100, up=3.0), row(tv=100, up=-3.0), row(tv=99.9, up=9), row(tv=100, up=2.9, sector="別")]) == ["B", "B", "", ""]
    assert kinds([row(d25=-25.0), row(d25=-35.0), row(d25=-24.9), row(d25=-35.1), row(d25=-30, tv=.9)]) == ["C", "C", "", "", ""]
    assert kinds([row(up=-10.0, lo63=1.0), row(up=-10.0, lo63=1.04), row(up=-9.9, lo63=1.0)]) == ["D", "", ""]


def test_e_needs_index_fall_and_large_cap():
    r = lambda: [row(mcap=10000, up=-2.0), row(mcap=9999, up=-2.0), row(mcap=20000, up=-1.0)]  # noqa: E731
    assert kinds(r(), -1.6) == ["E", "", ""] and kinds(r(), -1.4) == ["", "", ""] and kinds(r(), None) == ["", "", ""]


def test_missing_values_and_old_tag():
    r = row(up=None, d25=None, mcap=None, lo63=None, sector="")
    r["asa"] = "C"
    assert kinds([r, row()]) == ["", ""] and "asa" not in r


def nk(c):
    c = np.asarray(c, float)
    return pd.DataFrame({"open": c, "close": c}, index=pd.bdate_range("2026-01-05", periods=len(c)))


def test_crash_hit_and_need():
    d = K.today(nk([100.0] * 40))
    assert not d["hit"] and "last" not in d
    x = d["need"]                                  # 次の終値がちょうどこの値なら −10%
    assert K.today(nk([100.0] * 40 + [x - .02]))["hit"] and not K.today(nk([100.0] * 40 + [x + .02]))["hit"]
    d = K.today(nk([100.0] * 40 + [80.0]))
    assert d["hit"] and d["last"]["n"] == 0 and d["last"]["r"] is None


def test_crash_counts_a_run_once():
    c = [100.0] * 40 + [80.0, 80.0, 80.0] + [88.0] * 3
    d = K.today(nk(c))
    assert d["last"] == {"d": str(nk(c).index[40].date()), "n": 5, "r": 10.0}
    assert len(K.events(nk(c)["close"])) == 1 and K.today(nk([100.0] * 20)) is None
