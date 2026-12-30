"""米国株の時間外の値段（src/live_ext.py）"""
import datetime as dt
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import live_ext as X  # noqa: E402

D = dt.date(2026, 12, 29)
M5 = pd.Series([101.0, 103.0, 110.0, 120.0, 126.0], index=pd.DatetimeIndex(["2026-12-28 19:55", "2026-12-29 08:00", "2026-12-29 09:30", "2026-12-29 15:55", "2026-12-29 17:00"], tz=X.NY))
DD = pd.Series([100.0, 120.0], index=pd.to_datetime(["2026-12-28", "2026-12-29"]))


def test_quote_uses_the_right_base():
    assert X.quote(M5, DD, "pre", D)[:2] == (103.0, 3.0)      # 前の日の終値 100 から
    assert X.quote(M5, DD, "post", D)[:2] == (126.0, 5.0)     # その日の終値 120 から
    assert X.quote(M5.iloc[2:4], DD, "pre", D) is None         # 時間外の売買が無い（通常取引の値段を使わない）
    assert X.quote(M5, DD.iloc[:1], "post", D) is None         # その日の終値がまだ無い


def test_session():
    at = lambda h, m, d=29: dt.datetime(2026, 12, d, h, m, tzinfo=X.NY)  # noqa: E731
    assert [X.session(at(*t)) for t in ((3, 59), (4, 0), (9, 29), (9, 30), (15, 59), (16, 0), (20, 39), (20, 40))] == [None, "pre", "pre", None, None, "post", "post", None]
    assert X.session(at(8, 0, 26)) is None


def test_expire():
    f = lambda s, d: dt.datetime.fromtimestamp(X.expire(s, d), X.NY).strftime("%m-%d %H:%M")  # noqa: E731
    assert f("pre", D) == "12-29 09:30"
    assert f("post", D) == "12-30 09:30"
    assert f("post", dt.date(2027, 1, 8)) == "01-11 09:30"   # 金曜 → 月曜
