"""出来高の段（src/b24.py）のテスト。TradingView の Pine「B24」と同じ決め方になっているかを、作り物の足で確かめる。"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
import b24  # noqa: E402

N = 400


def frame(seed=1):
    """ふだんの値動きと出来高（上げ下げは小さい）。最後の足だけを変えて使う"""
    rs = np.random.RandomState(seed)
    c = 1000 + np.cumsum(rs.normal(0, 3, N))
    return pd.DataFrame({"open": c, "high": c + 5, "low": c - 5, "close": c, "volume": rs.uniform(90, 110, N) * 1000},
                        index=pd.bdate_range("2024-01-01", periods=N))


def last(chg, mult, close_at="high", rng=.04, **kw):
    d = frame()
    p = d["close"].iloc[-2]
    c = p * (1 + chg)
    h, lo = (c, c * (1 - rng)) if close_at == "high" else (c * (1 + rng), c)
    d.iloc[-1] = [c, h, lo, c, d["volume"].iloc[-60:-1].mean() * mult]
    return b24.vol_plus(d, **{"jp_stock": True, **kw})


def test_last_bar_state():
    assert last(.12, 4)["s"] == 4                       # 3倍以上・+10%以上・高値引け
    assert last(.12, 4, "low")["s"] == 3                # 上げたのに高値で引けない
    assert last(-.05, 4)["s"] == 3                      # 3倍以上で下げた
    assert last(.05, 4)["s"] == 0 and last(.05, 4)["w"][-1] == [249, 1]   # +10%未満の高値引けは目印だけ
    assert last(.01, .1)["s"] == 2 and last(.01, .1)["v"]["k"][-1] == "y"
    assert last(.16, .1)["s"] == 7 and last(-.16, .1, "low")["s"] == 6    # 張り付きは「極端に少ない」にしない
    assert last(.16, .1)["v"]["k"][-1] != "y"


def test_cautions_only_for_japanese_stocks_daily():
    for kw in ({"jp_stock": False}, {"tf": "w"}, {"tf": "m"}):
        r = last(.12, 4, **kw)
        assert "s" not in r and "x" not in r and all(k != 3 for q in "vt" for *_, k in r[q].get("h", [])) and r["w"][-1][1] == 1       # 注意は出さず、●の目印だけ
    assert "t" not in last(.12, 4, money=False)


def test_unfinished_bar_is_not_called_dry():
    assert last(.01, .1, closed=False)["s"] != 2


def _trend(ups, mult, n=400):
    """最後の20日だけ、ups 日を大きい上げ（mult 倍）、残りを小さい下げにする。売買代金も出来高と同じ向きに動く"""
    d = frame()
    c = d["close"].to_numpy().copy()
    v = d["volume"].to_numpy().copy()
    base = v[-80:-20].mean()
    for j in range(20):
        i = n - 20 + j
        big = j < ups
        c[i] = c[i - 1] * (1.01 if big else .998)
        v[i] = base * (mult if big else .8)
    return d.assign(open=c, high=c * 1.002, low=c * .998, close=c, volume=v)


def test_background_buy_side_sell_side_and_overbought():
    """背景（TradingView の B24 v32）：差5日以上で買い優勢・売り優勢、売買代金の偏りが30以上の日本株は買われすぎ、15以上なら緑にしない"""
    buy = b24.vol_plus(_trend(6, 1.7), jp_stock=True)
    for q in "vt":
        assert buy[q]["h"][-1][1:] == [249, 1] and buy[q]["n"] == [6, 0], buy[q]["n"]
    assert buy["s"] == 0 and buy["x"][0] < 15
    sell = _trend(6, 1.7)
    sell[["open", "high", "low", "close"]] = 1e6 / sell[["open", "low", "high", "close"]].to_numpy()   # 値動きをひっくり返す
    assert b24.vol_plus(sell, jp_stock=True)["v"]["h"][-1][1:] == [249, 2]
    hot = _trend(18, 5)
    r = b24.vol_plus(hot, jp_stock=True)
    assert r["x"][0] >= 30 and r["t"]["h"][-1][1:] == [249, 3] == r["v"]["h"][-1][1:] and r["s"] == 8
    us = b24.vol_plus(hot, jp_stock=False)
    assert us["t"]["h"][-1][2] == 1 and "x" not in us                      # 買われすぎは日本株だけ。米国株は買い優勢
    mid = b24.vol_plus(_trend(15, 2.6), jp_stock=True)
    assert 15 <= mid["x"][0] < 30 and mid["t"]["n"][0] - mid["t"]["n"][1] >= 5 and all(e < 249 for _, e, _ in mid["t"]["h"])


def test_background_waits_for_the_close_and_days_only():
    d = _trend(5, 1.7)
    d.iloc[-1] = [d["close"].iloc[-2] * 1.01] * 4 + [d["volume"].iloc[-80:-20].mean() * 1.7]
    assert b24.vol_plus(d, jp_stock=True)["v"]["n"] == [6, 0] and b24.vol_plus(d, jp_stock=True, closed=False)["v"]["n"] == [5, 0]
    for tf in "wm":
        assert "h" not in b24.vol_plus(d, tf, jp_stock=True)["v"]
    assert b24.vol_plus(d, money=False)["v"]["h"]                          # 指数は出来高だけで数える


def test_after_a_surge():
    d = frame()
    for ago, s in ((3, 5), (5, 5), (6, 0)):
        x = d.copy()
        i = N - 1 - ago
        x.iloc[i, 3] = x["close"].iloc[i - 1] * 1.01
        x.iloc[i, 4] *= 5
        x.iloc[i, 1] = x.iloc[i, 3]
        assert b24.vol_plus(x, jp_stock=True)["s"] == s, ago


def test_colors_average_and_biggest_marks():
    d = frame()
    r = last(.03, 2)
    assert r["v"]["k"][-1] == "p" and r["v"]["m"][-1] == [249, "E"]
    assert last(-.03, 2, "low")["v"]["k"][-1] == "s"
    assert len(r["v"]["k"]) == len(r["v"]["a"]) == 250
    top = last(.03, 2)["v"]["r"]
    lv = (ord(r["v"]["a"][-1]) - 35) / 80
    assert abs(1 / lv - top) < .06                       # いちばん高い棒＝最後の足。平均の線の高さと倍率が合う
    young = b24.vol_plus(d.iloc[:8], jp_stock=True)
    assert young["v"]["a"].strip() == "" and young["v"]["r"] is None and "s" not in young


def test_text_is_safe_for_json():
    for sd in range(5):
        for q in ("v", "t"):
            assert not set(b24.vol_plus(frame(sd))[q]["a"]) & set('"\\')


def test_vol20_is_the_plain_average_of_volume():
    """信用残が何日分かの分母。売買代金÷終値ではなく、出来高そのものの20日平均"""
    df = pd.DataFrame({"close": np.linspace(100, 200, 40), "volume": np.r_[np.full(20, 9e9), np.arange(1, 21) * 1000.0]})
    assert b24.vol20(df) == 10500
    assert b24.vol20(df.iloc[-10:]) is None and b24.vol20(df.assign(volume=0.0)) is None
