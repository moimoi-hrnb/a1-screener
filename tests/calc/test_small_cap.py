"""小型・★なしの見送り（src/signals.py の shares_jp・small_flags・signal_days・small_days）のテスト。作り物の相場だけを使う。"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
import signals as R  # noqa: E402


@pytest.mark.parametrize("shares, mcap, want", [
    (100, 90 * 10, 100),        # 一覧の時価総額が前日のまま → 株数を使う
    (100, 1000 * 10, 1000),     # 分割で株数が合わない → 時価総額から逆算
    (None, 500, 50),
    ("nan", "500", 50),         # 前回の一覧（CSV）を読んだときは文字
    (100, None, 100),
    (None, None, None),
])
def test_shares(shares, mcap, want):
    assert R.shares_jp({"shares": shares, "mcap": mcap}, 10.0) == want


def bars(close):
    ix = pd.bdate_range("2024-01-01", periods=len(close))
    c = np.asarray(close, float)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0}, index=ix)


def test_star_months_are_not_skipped():
    # 1年下げてから1年上げる。月足パラボリックが上向きに変わって1〜3か月目（確定した月足）だけ、小型でも見送らない
    df = bars(np.r_[np.linspace(200, 100, 260), np.linspace(101, 220, 260)])
    f = R.small_flags(df, 1e6, None)
    ok = df.index[~f]
    assert 55 <= len(ok) <= 70                     # 約3か月
    assert (np.diff(np.where(~f)[0]) == 1).all()   # ひと続き
    assert ok[0] == df.index[df.index.to_period("M") == ok[0].to_period("M")][-1]   # 月の最後の取引日に確定してから
    assert not R.small_flags(df, 1e10, None).any()  # 大きい会社は見送らない
    assert R.small_flags(df, None, None) is None


def test_days_are_split_into_two_kinds():
    df = bars(np.full(40, 100.0))
    res = pd.DataFrame({"judge": 0}, index=df.index)
    res.iloc[[5, 6, 20, 21, 22]] = 4
    small = np.zeros(40, bool)
    small[:10] = small[20] = True
    f = lambda i: int(df.index[i].strftime("%y%m%d"))  # noqa: E731
    assert R.signal_days(res) == [f(5), f(20)]
    assert R.signal_days(res, small=small) == [f(21)]   # 1000億円を超えた日が、最初の合図になる（Decision Panel と同じ）
    assert R.small_days(res, small) == [f(5), f(20)]
