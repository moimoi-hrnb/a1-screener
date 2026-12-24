"""判定の式（src/a1calc.py）のテスト。ネットにはつながない・サイトのデータは使わない。

1. ルールの試験：条件を1つずつ外し、判定がどう変わるべきかを、式とは別に書いた答えで確かめる
2. 未来を見ていないかの試験：途中の日までで計算しても、全部の日で計算しても、その日の答えが同じ
3. 固定の答え：作り物の相場（12銘柄と、地合い用18相場、月足用18銘柄）の結果が、expected.json と同じ

1・2 が失敗したら式の間違いを疑う。3 だけが失敗したら「判定が変わった」という意味。Pine も同じ変更をしたか確かめ、
意図した変更のときだけ `python tests/calc/make_expected.py` で答えを作り直す（差分をレビューで見せる）。
"""
import json
import math
import pathlib

import market as m
import numpy as np
import pandas as pd
import pytest

A = m.A
N = 420
EXPECTED = pathlib.Path(__file__).with_name("expected.json")


# ───────── 1. ルール ─────────
def case(jp=True, last=1.04, ratio=2.0, price=1500.0, turnover=6.0e9, wide=.015, after=(), index="up", gv=1, fg=60.0,
         spy_last=None, trend=.002, final=None):
    """じわじわ上げてきた株が、最後の日に高値を抜ける場面。after を渡すと、そのあとの日の終値（合図の日＝1.0）を足す"""
    n = N - len(after)
    c = price * np.cumprod(np.r_[1.0, np.full(n - 2, 1 + trend), last])
    v = np.full(n, turnover / c[-2])
    v[-1] = ratio * 49 / (50 - ratio) * v[-2]  # 50日平均（当日を含む）に対して ちょうど ratio 倍になる出来高
    c = np.r_[c, c[-1] * np.asarray(after, float)]
    v = np.r_[v, np.full(len(after), v[0])]
    df = m.bars(c, v, 1 + wide, 1 - wide)
    d = df.index
    ix = 2000 * 1.0005 ** np.arange(N)
    if index == "down":
        ix = 2000 * .9995 ** np.arange(N)
    idx = m.bars(ix, 1e9, 1.002, .998)
    spy = pd.Series(np.full(N, 100.0), d)
    if spy_last:
        spy.iloc[-1] = spy_last
    r = A.compute(df, jp, idx, pd.Series(15.0, d), None if jp else spy, pd.Series(gv, d) if jp else None,
                  m.next_day(d[-1]), None if jp else pd.Series(fg, d))
    return r.iloc[-1]


@pytest.mark.parametrize("jp", [True, False], ids=["日本株", "米国株"])
def test_all_conditions_met_is_entry(jp):
    r = case(jp)
    assert (r["judge"], r["miss"]) == (4, 0)
    assert np.isnan(r["missCode"])


@pytest.mark.parametrize("jp", [True, False], ids=["日本株", "米国株"])
@pytest.mark.parametrize("kw,judge,miss", [
    (dict(ratio=1.51), 4, None), (dict(ratio=1.49), 1, 4),   # 出来高は50日平均の1.5倍から。足りなければスタンバイ
    (dict(last=1.0), 1, 34),                                 # 高値を抜けていない。高値まで3%以内ならスタンバイ
    (dict(last=.97, ratio=1.0, spy_last=90.0), 0, 34),       # 高値まで3%より遠い → 見送り
])
def test_volume_and_breakout(jp, kw, judge, miss):
    kw = dict(kw)
    if kw.get("last") == 1.0:
        kw["ratio"] = 1.0
    r = case(jp, **kw)
    assert r["judge"] == judge
    assert np.isnan(r["missCode"]) if miss is None else r["missCode"] == miss


def test_turnover_floor():
    """20日平均の売買代金：日本株10億円、米国株2,000万ドルから"""
    def tv(jp, x):  # 最後の日は出来高2倍ぶん膨らむので、結果の tv で境目を確かめる
        return case(jp, turnover=x)
    for jp, unit, floor in ((True, 1e8, 10.0), (False, 1e6, 20.0)):
        lo, hi = tv(jp, floor * unit * .85), tv(jp, floor * unit * 1.0)
        assert lo["tv"] < floor < hi["tv"]
        assert (lo["judge"], lo["missCode"]) == (0, 6)
        assert hi["judge"] == 4


def test_downtrend_stock_is_rejected():
    r = case(trend=-.002, last=1.10)
    assert r["stage"] == 4 and r["judge"] == 0 and "2" in str(int(r["missCode"]))


def test_monthly_cloud_red_is_rejected():
    """月足の雲が赤（終値が安値の6か月平均より下）なら、ほかがそろっていても見送り"""
    d = m.DAYS[:N]
    c = 1500 * np.cumprod(np.r_[1.0, np.full(N - 1, 1.002)])
    df = m.bars(c, 1e7)
    assert A.monthly_cloud(df, m.next_day(d[-1]))[-1] == 2
    c2 = c.copy()
    c2[-60:] = c[-61] * .5
    assert A.monthly_cloud(m.bars(c2, 1e7), m.next_day(d[-1]))[-1] == 0


def test_japan_ignores_rs_and_adr_but_us_requires_them():
    assert case(True, wide=.005)["judge"] == 4
    r = case(False, wide=.005)          # 1日の値幅（ADR）が2%未満
    assert (r["judge"], r["missCode"]) == (0, 8)
    r = case(False, spy_last=110.0)     # SPY のほうが大きく上げた日＝相対的な強さが落ちた
    assert r["rs"] < 80 and (r["judge"], r["missCode"]) == (0, 7)


def test_adr_floor_is_two_percent():
    assert case(False, wide=.0101)["judge"] == 4    # (1.0101/0.9899-1)=2.04%
    assert case(False, wide=.0098)["judge"] == 0    # 1.98%


def test_us_market_filter_is_index_above_200day():
    r = case(False, index="down")
    assert (r["judge"], r["missCode"]) == (0, 1)
    assert (r["fj"], r["fjR"]) == (4, 2)            # 参考：地合いが○なら4だった
    assert case(True, index="down")["judge"] == 4   # 日本株は200日線では止めない


def test_us_fear_index_below_40_stops_signal():
    assert case(False, fg=40.0)["judge"] == 4
    r = case(False, fg=39.9)
    assert (r["judge"], r["fgStop"], r["fj"], r["fjR"]) == (0, 1, 4, 1)


@pytest.mark.parametrize("gv,judge", [(1, 4), (2, 4), (3, 4), (4, 4), (5, 0), (6, 4)])
def test_japan_stops_only_when_growth_value_is_overheated(gv, judge):
    r = case(True, gv=gv)
    assert r["judge"] == judge
    if judge == 0:
        assert r["missCode"] == 1


@pytest.mark.parametrize("jp", [True, False], ids=["日本株", "米国株"])
def test_late_entry_window(jp):
    """合図の翌日から4営業日：終値が合図の日以下なら3（後乗り）、上なら2（押し目待ち）。5営業日目で終わり"""
    for k in range(1, 5):
        low, high = case(jp, after=[.999] * k), case(jp, after=[1.001] * k)
        same = case(jp, after=[1.0] * k)                                # 合図の日とちょうど同じ終値は「以下」に入る
        assert (low["judge"], low["left"]) == (3, 5 - k)
        assert (same["judge"], same["left"]) == (3, 5 - k)
        assert (high["judge"], high["left"]) == (2, 5 - k)
        assert high["target"] == pytest.approx(high["close"] / 1.001)   # 目安の値段＝合図の日の終値
    assert case(jp, after=[.999] * 5)["judge"] not in (2, 3)


def test_bottom_radar_stages():
    """指数が10%下げる→VIX30で恐怖→25まで落ち着く→50日線の上→安値割れで段階5。日本株は段階5で見送り"""
    ix = np.r_[np.full(260, 100.0), np.linspace(100, 80, 20), np.full(10, 80.5), np.linspace(81, 95, 40), np.linspace(94, 75, 20)]
    vx = np.r_[np.full(260, 15.0), np.full(20, 35.0), np.full(90 - 20, 20.0)]
    n = len(ix)
    d = m.DAYS[:n]
    stock = m.bars(1000 * 1.002 ** np.arange(n), 1e7)
    vix_us = pd.Series(vx, d)
    r = A.compute(stock, True, m.bars(ix, 1e9, 1.001, .999), vix_us, None, pd.Series(1, d), m.next_day(d[-1]))
    seen = [int(x) for x, p in zip(r["b16"], np.r_[-1, r["b16"].to_numpy()[:-1]]) if x != p]
    assert seen == [0, 1, 2, 3, 4, 5]
    assert (r["mkt"] == (r["b16"] != 5)).all()
    assert (r.loc[r["b16"] == 5, "judge"] == 0).all()


def test_japan_uses_previous_us_close():
    """日本の引けの時点では、同じ日付の米国の VIX・G/V はまだ出ていない → 前の日付を使う"""
    d = m.DAYS[:N]
    gv = pd.Series(1, d)
    gv.iloc[-2] = 5
    df = m.bars(1500 * 1.002 ** np.arange(N), 1e7)
    r = A.compute(df, True, m.bars(np.full(N, 2000.0), 1e9), pd.Series(15.0, d), None, gv, m.next_day(d[-1]))
    assert list(r["gv"].iloc[-3:]) == [1, 1, 5]


def test_parabolic_and_star_months():
    up = np.r_[np.linspace(100, 60, 14), np.linspace(63, 80, 3)]
    ps, bars_since = A.ps_state(up * 1.01, up * .99, up)
    assert ps[-1] == 1 and ps[10] == 0
    flip = len(up) - 1 - int(bars_since[-1])
    assert ps[flip] == 1 and ps[flip - 1] == 0
    st = A.star_states(up * 1.01, up * .99, up)
    assert st["An"] == bars_since[-1] + 1 and st["A"] == int(bars_since[-1] <= 2)


def test_follow_through_day():
    """指数が8%以上下げたあと、反発4〜12日目に1.25%以上＋出来高増で上げたら地合い回復（FTD）。VIX が30に届かない下げでは、
    FTD と VIX25以下がそろって初めて段階3になる"""
    def stages(jump, bigger_volume=True, wait=3, no_volume=False):
        ix = np.r_[np.full(260, 100.0), np.linspace(99, 88, 12), 88 * 1.002 ** np.arange(1, wait + 1)]
        ix = np.r_[ix, ix[-1] * jump, ix[-1] * jump * np.ones(3)]
        v = np.full(len(ix), 1e9)
        v[260 + 12 + wait] = 1.5e9 if bigger_volume else .8e9
        if no_volume:
            v[:] = 0.0
        d = m.DAYS[: len(ix)]
        r = A.compute(m.bars(1000 * 1.002 ** np.arange(len(ix)), 1e7), True, m.bars(ix, v, 1.0, 1.0), pd.Series(20.0, d),
                      None, pd.Series(1, d), m.next_day(d[-1]))
        return int(r["b16"].iloc[-1])
    assert stages(1.02) >= 3
    assert stages(1.0126) >= 3 and stages(1.0124) == 1      # 1.25%から
    assert stages(1.02, bigger_volume=False) == 1           # 出来高が前日より少ない
    assert stages(1.02, no_volume=True) >= 3                # 指数の出来高が取れない（0の）日は、出来高の条件を問わない
    assert stages(1.02, wait=2) == 1                        # 反発3日目では早すぎる
    assert stages(1.02, wait=11) >= 3 and stages(1.02, wait=12) == 1  # 12日目まで


# ───────── 2. 未来のデータを使っていないか ─────────
@pytest.mark.parametrize("jp", [True, False], ids=["日本株", "米国株"])
def test_no_lookahead(jp):
    rs, idx, vix, gvr, fg = m.world(21)
    df = m.stock(rs, 1.4, idx, 1500 if jp else 60, 2e6)
    gv = A.gv_states(gvr) if jp else None

    def calc(k):
        z = lambda s: None if s is None else s.iloc[:k]  # noqa: E731
        nxt = m.DAYS[k] if k < len(m.DAYS) else m.next_day(m.DAYS[-1])
        return A.compute(df.iloc[:k], jp, idx.iloc[:k], vix.iloc[:k], None if jp else idx["close"].iloc[:k] / 10,
                         A.gv_states(gvr.iloc[:k]) if jp else None, nxt, None if jp else z(fg))
    full = A.compute(df, jp, idx, vix, None if jp else idx["close"] / 10, gv, m.next_day(m.DAYS[-1]), None if jp else fg)
    for k in range(300, 760, 7):
        pd.testing.assert_series_equal(calc(k).iloc[-1], full.iloc[k - 1], check_names=False, rtol=1e-9)


# ───────── 3. 固定の答え ─────────
def test_matches_expected():
    import make_expected
    want = json.loads(EXPECTED.read_text(encoding="utf-8"))
    got = make_expected.everything()
    assert got.keys() == want.keys()
    for name in want:
        assert got[name].keys() == want[name].keys(), f"{name} の列が expected.json と違う"
        for col, w in want[name].items():
            g = got[name][col]
            if isinstance(w, str):
                bad = [i for i, (a, b) in enumerate(zip(g, w)) if a != b]
                assert g == w, f"{name} の {col} が {len(bad)} か所変わった（最初は {bad[0] + 1 if bad else '長さ'} 番目）"
            else:
                same = [a is b if None in (a, b) else math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(g, w)]
                assert len(g) == len(w) and all(same), f"{name} の {col} の値が変わった"
