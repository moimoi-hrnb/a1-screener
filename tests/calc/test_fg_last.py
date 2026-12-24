"""恐怖指数の「最後の値と日付」（src/fg.py の last_value）のテスト。サイトの注意表示が、この日付で古い値を見分ける。"""
import market  # noqa: F401  （src を読み込めるようにする）
import numpy as np
import pandas as pd

from fg import last_value

D = pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23"])


def test_last_value_and_its_date():
    s = pd.Series([50.04, 45.06, 30.0], D)
    assert last_value(s, D[2]) == (30.0, "2026-12-23")
    assert last_value(s, D[1]) == (45.1, "2026-12-22")                       # 先の日の値は使わない
    assert last_value(s.iloc[:2], D[2]) == (45.1, "2026-12-22")              # 当日の行が無い
    assert last_value(s.where(s != 30.0, np.nan), D[2]) == (45.1, "2026-12-22")  # 当日の値が空
    assert last_value(s, pd.Timestamp("2026-12-01")) == (None, None)
    assert last_value(None, D[2]) == (None, None)
