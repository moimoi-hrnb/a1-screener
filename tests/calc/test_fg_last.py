"""恐怖指数の日付（src/fg.py の last_value・late_inputs）のテスト。サイトの注意表示が、古い値・未着の材料を見分けるのに使う。"""
import market  # noqa: F401  （src を読み込めるようにする）
import numpy as np
import pandas as pd
import pytest

import fg
from fg import last_value, late_inputs

D = pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23"])


def test_last_value_and_its_date():
    s = pd.Series([50.04, 45.06, 30.0], D)
    assert last_value(s, D[2]) == (30.0, "2026-12-23")
    assert last_value(s, D[1]) == (45.1, "2026-12-22")                       # 先の日の値は使わない
    assert last_value(s.iloc[:2], D[2]) == (45.1, "2026-12-22")              # 当日の行が無い
    assert last_value(s.where(s != 30.0, np.nan), D[2]) == (45.1, "2026-12-22")  # 当日の値が空
    assert last_value(s, pd.Timestamp("2026-12-01")) == (None, None)
    assert last_value(None, D[2]) == (None, None)


ON_TIME = {**dict.fromkeys(("spx", "hi", "lo", "uv", "dv", "pc", "agg"), D[2]), "vx": D[1], "hy": D[1]}


def _late(day=D[2], **last):
    s = pd.Series([50.0, 45.0, 46.0], D)
    s.attrs["last"] = {**ON_TIME, **last}
    return late_inputs(s, day)


def test_inputs_on_time_are_not_late():
    assert _late() == []                         # VIX とハイイールド債は、前の取引日まであれば足りる
    assert _late(vx=pd.Timestamp("2026-12-24")) == []   # 翌日の足が先にできていてもよい
    assert _late(day=D[1]) == []                 # 前の日を計算するときに、当日分を求めない


@pytest.mark.parametrize("last,want", [
    (dict(uv=D[1]), ["上げ・下げの出来高", "2026-12-22", 1]),               # 組の片方だけでも
    (dict(uv=D[1], dv=D[0]), ["上げ・下げの出来高", "2026-12-21", 2]),      # 組では古いほう
    (dict(hi=D[1], lo=D[1]), ["新高値・新安値の数", "2026-12-22", 1]),
    (dict(pc=D[1]), ["プット・コール比率", "2026-12-22", 1]),
    (dict(agg=D[0]), ["債券ETF（AGG）", "2026-12-21", 2]),
    (dict(vx=D[0]), ["VIX", "2026-12-21", 2]),
    (dict(hy=D[0]), ["ハイイールド債の金利差", "2026-12-21", 2]),
    (dict(uv=pd.NaT), ["上げ・下げの出来高", None, 3]),                     # 値が1つも無い
    (dict(uv=pd.NaT, dv=D[1]), ["上げ・下げの出来高", None, 3]),
])
def test_late_input_is_named(last, want):
    assert _late(**last) == [want]


def test_late_inputs_without_dates():
    assert late_inputs(None, D[2]) == []
    assert late_inputs(pd.Series([50.0, 45.0, 46.0], D), D[2]) == []


def test_load_records_last_dates(monkeypatch):
    """取り込みで、値の入った最後の日が材料ごとに残る（空の行は数えない）"""
    import sys
    import types
    days = pd.bdate_range("2025-01-01", periods=300)

    def history(sym, n):
        s = pd.DataFrame({"close": np.linspace(1, 2, 300)}, days)
        if sym == fg.SYMS["pc"]:
            s.iloc[-1] = np.nan
        return s.iloc[:-1] if sym == fg.SYMS["uv"] else s
    monkeypatch.setitem(sys.modules, "tvhist", types.SimpleNamespace(history=history))
    got = late_inputs(fg.load(), days[-1])
    assert [(x[0], x[2]) for x in got] == [("上げ・下げの出来高", 1), ("プット・コール比率", 1)]
