"""恐怖指数（CNN Fear & Greed の再現）。チャートの Decision Panel（B17）・B22 と同じ式。
S&P500 の日足の日付で、7項目の点数の平均（0〜100）を返す。米国株は 40 未満の日に出た買いの合図を見送る。"""
import math

import numpy as np
import pandas as pd

SYMS = {"spx": "SP:SPX", "hi": "INDEX:HIGN", "lo": "INDEX:LOWN", "uv": "USI:UVOL", "dv": "USI:DVOL",
        "pc": "USI:PCC", "vx": "TVC:VIX", "hy": "FRED:BAMLH0A0HYM2", "agg": "AMEX:AGG"}


def _cdf(z: np.ndarray) -> np.ndarray:
    a = np.abs(z)
    t = 1.0 / (1.0 + 0.2316419 * a)
    d = 0.3989423 * np.exp(-z * z / 2.0)
    p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))))
    return np.where(z > 0, 1.0 - p, p)


def _z(x: pd.Series, w: int, s: float) -> pd.Series:
    m = x.rolling(w, min_periods=w).mean()
    sd = x.rolling(w, min_periods=w).std(ddof=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = ((x - m) / sd * s).to_numpy(float)
        out = 100.0 * _cdf(z)
    out[np.isnan(z) | (sd.to_numpy(float) == 0)] = np.nan
    return pd.Series(out, index=x.index)


def _rank(x: pd.Series, w: int) -> pd.Series:
    v = x.to_numpy(float)
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        if math.isnan(v[i]):
            continue
        win = v[max(0, i - w + 1): i + 1]
        win = win[~np.isnan(win)]
        n = len(win)
        if n >= w * 0.9:
            lt = (win < v[i]).sum()
            eq = (win == v[i]).sum()
            out[i] = (lt + 0.5 * eq) / n * 100.0
    return pd.Series(out, index=x.index)


def _ema(x: pd.Series, n: int) -> pd.Series:
    # Pine の ta.ema（最初の値から始める）
    a = 2.0 / (n + 1)
    v = x.to_numpy(float)
    out = np.full(len(v), np.nan)
    prev = np.nan
    for i, xi in enumerate(v):
        if math.isnan(xi):
            out[i] = prev
            continue
        prev = xi if math.isnan(prev) else a * xi + (1 - a) * prev
        out[i] = prev
    return pd.Series(out, index=x.index)


def compute(data: dict[str, pd.DataFrame]) -> pd.Series:
    """data：SYMS のキーごとの日足（close）。S&P500 の日付で恐怖指数を返す。"""
    spx = data["spx"]["close"].sort_index()
    d = spx.index

    def al(k: str, prev: bool = False) -> pd.Series:
        # チャートの request.security（先読みなし）と同じ：S&P500 の引けの時点で引けている足の値。
        # VIX（16:15 に引ける）とハイイールド債の上乗せ金利（FRED、日付の終わりで区切る）は前の日の値になる
        s = data[k]["close"].sort_index()
        s = s[~s.index.duplicated(keep="last")]
        if prev:
            s = s.shift(1, freq="D")
        return s.reindex(s.index.union(d)).ffill().reindex(d)

    hi, lo, uv, dv, pc, agg = (al(k) for k in ("hi", "lo", "uv", "dv", "pc", "agg"))
    vx, hy = al("vx", True), al("hy", True)
    c = spx
    s_mom = _z(c / c.rolling(125, min_periods=125).mean() - 1, 504, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        hl = pd.Series(np.where(hi + lo > 0, (hi - lo) / (hi + lo) * 100.0, np.nan), index=d)
    s_str = _rank(hl.rolling(20, min_periods=20).mean(), 126)
    with np.errstate(invalid="ignore", divide="ignore"):
        ad = pd.Series(np.where(uv + dv > 0, (uv - dv) / (uv + dv) * 1000.0, 0.0), index=d)
    s_brd = _rank((_ema(ad, 19) - _ema(ad, 39)).cumsum(), 126)
    s_pc = _z(-pc.rolling(5, min_periods=5).mean(), 126, 0.5)
    vr = vx / vx.rolling(50, min_periods=50).mean()
    zv = _z(-vr, 504, 0.75)
    s_vol = pd.Series(np.where(vr.isna(), np.nan, np.where(vr <= 1, 50.0, np.minimum(50.0, zv.fillna(50.0)))), index=d)
    s_jnk = _z(-hy, 63, 0.5)
    s_saf = _rank((c / c.shift(20) - agg / agg.shift(20)) * 100.0, 126)
    fg = (s_mom + s_str + s_brd + s_pc + s_vol + s_jnk + s_saf) / 7.0
    return fg


def last_value(fgs: pd.Series | None, day) -> tuple[float | None, str | None]:
    """day までで最後に値がある日の（値, 日付）。サイトの表示用（日付が day より古ければ、その日の値は取れていない）。"""
    s = fgs[fgs.index <= day].dropna() if fgs is not None else []
    return (round(float(s.iloc[-1]), 1), str(s.index[-1].date())) if len(s) else (None, None)


def load() -> pd.Series:
    import tvhist
    data = {k: tvhist.history(s, 3000) for k, s in SYMS.items()}
    return compute(data)
