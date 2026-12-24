"""判定の式（src/a1calc.py）のテストに使う、作り物の相場。ネットにはつながない・実在の株価は使わない。"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
import a1calc as A  # noqa: E402

DAYS = pd.bdate_range("2022-01-03", periods=760)


def bars(close, volume, hi=1.015, lo=0.985, dates=None):
    close = np.asarray(close, float)
    d = DAYS[: len(close)] if dates is None else dates
    return pd.DataFrame({"open": close, "high": close * hi, "low": close * lo, "close": close,
                         "volume": np.broadcast_to(np.asarray(volume, float), close.shape).copy()}, index=d)


def path(rs, segs, start=100.0, vol=0.008):
    """segs＝(日数, 1日あたりの傾き) を順につないだ値動き"""
    r = np.concatenate([rs.normal(mu, vol, n) for n, mu in segs])
    return start * np.exp(np.cumsum(r))


def world(seed):
    """上げ→急落→戻り→再下落→上げ、の相場。VIX は急落で跳ねる。"""
    rs = np.random.RandomState(seed)
    ixc = path(rs, [(300, .0008), (30, -.007), (90, .003), (60, -.002), (280, .0015)], 2000)
    idx = bars(ixc, rs.uniform(.8, 1.2, 760) * 1e9, 1.006, .994)
    dd = 1 - ixc / np.maximum.accumulate(ixc)
    vix = pd.Series(14 + dd * 190 + rs.normal(0, 1, 760), DAYS)
    gvr = pd.Series(path(rs, [(340, .0004), (60, -.003), (60, .004), (150, .0), (150, .0025)], 1.0, .006), DAYS)
    fg = pd.Series(np.clip(65 - dd * 350 + rs.normal(0, 6, 760), 0, 100), DAYS)
    return rs, idx, vix, gvr, fg


def stock(rs, beta, idx, price, vol):
    c = price * (idx["close"].to_numpy() / 2000) ** beta * np.exp(np.cumsum(rs.normal(.0004, .017, 760)))
    v = rs.lognormal(0, .35, 760) * vol
    v[rs.rand(760) < .10] *= 2.5
    rg = rs.uniform(.006, .028, (2, 760))
    df = bars(c, v)
    df["high"], df["low"] = c * (1 + rg[0]), c * (1 - rg[1])
    return df


def next_day(d):
    return d + pd.offsets.BDay(1)


def run_golden():
    """固定の答えと比べる銘柄（日本株6・米国株6）の計算結果"""
    out = {}
    for mkt, seeds, price, vol in (("jp", (3, 11), 1500, 2.0e6), ("us", (5, 8), 60, 1.2e6)):
        for sd in seeds:
            rs, idx, vix, gvr, fg = world(sd)
            for k, beta in enumerate((.8, 1.3, 1.9)):
                df = stock(rs, beta, idx, price, vol)
                jp = mkt == "jp"
                out[f"{mkt}{sd}-{k}"] = A.compute(df, jp, idx, vix, None if jp else idx["close"] / 10,
                                                  A.gv_states(gvr) if jp else None, next_day(DAYS[-1]), None if jp else fg)
    return out


def choppy(seed):
    """8〜15%の下げを何度もくり返す相場。VIX が30に届かない回もあり、FTD（反発の確認）の数え方がよく効く"""
    rs = np.random.RandomState(seed)
    segs = [(260, .0006)]
    while sum(n for n, _ in segs) < 760:
        segs += [(int(rs.randint(8, 25)), -float(rs.uniform(.004, .010))), (int(rs.randint(20, 70)), float(rs.uniform(.001, .006)))]
    ixc = path(rs, segs, 2000, .009)[:760]
    idx = bars(ixc, rs.uniform(.6, 1.4, 760) * 1e9, 1.004, .996)
    dd = 1 - ixc / pd.Series(ixc).rolling(252, min_periods=1).max().to_numpy()
    vix = pd.Series(15 + dd * float(rs.uniform(90, 200)) + rs.normal(0, 1.5, 760), DAYS)
    gvr = pd.Series(path(rs, [(300, .0003), (80, -.002), (80, .003), (300, .0008)], 1.0, .006), DAYS)
    return rs, idx, vix, gvr


def run_choppy():
    """地合いの段階を細かく固定する18相場。指数の出来高なし・VIX なしの日も混ぜる"""
    out = {}
    for sd in range(18):
        rs, idx, vix, gvr = choppy(100 + sd)
        if sd % 6 == 5:
            idx["volume"] = 0.0
        gv = A.gv_states(gvr.iloc[: 760 - sd * 9])
        df = stock(rs, 1.5, idx, 1500, 2e6)
        r = A.compute(df, True, idx, vix, None, gv, next_day(DAYS[-1]))
        out[f"choppy{sd}"] = (r, dict(A.gv_states.last))
    return out


def run_months():
    """月足パラボリック・雲の「何か月目か」。18銘柄 × 月の途中と月末を含む多くの日で切る"""
    out = {}
    for sd in range(18):
        rs, idx, *_ = choppy(100 + sd)
        df = stock(rs, 1.8, idx, 1500, 2e6)
        rows = []
        for k in [59, 60, 160, 175, *range(180, 760, 29)]:
            s = A.month_states(df.iloc[:k], DAYS[k])
            rows.append(None if s is None else [s[c] for c in ("A", "B", "C", "Ad", "Bd", "Cd", "CL")])
        m = df.groupby(df.index.to_period("M")).agg({"high": "max", "low": "min", "close": "last"})
        h, lo, c = (m[x].to_numpy(float) for x in ("high", "low", "close"))
        star = [[A.star_states(h[:k], lo[:k], c[:k])[x] for x in "ABC"] for k in range(8, len(h) + 1)]
        out[f"month{sd}"] = {"months": rows, "star": star, "sar": A.pine_sar(h, lo, c)}
    return out
