"""チャートの ▲（過去の合図の日）と、日本株の小型・★なしの見送り。TradingView の Decision Panel（v74）と同じ決め方。"""
from __future__ import annotations

import numpy as np
import pandas as pd

import a1calc as A

SMALL_CAP = 1e11   # 日本株：時価総額1000億円未満で★なしの合図は見送る（docs/index.html の CAPMIN・Decision Panel v74 と同じ）


def _pos(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) and v > 0 else None


def shares_jp(u, close: float) -> float | None:
    """日本株の発行済株式数。時価総額を「株数×その日の終値」で出すため（TradingView の Decision Panel と同じ）。
    一覧の時価総額は、取った時刻によって前日の終値のままのことがある（2026-12-25 の 4588：1,682億円、終値で計算すると 1,386億円）。
    一覧の時価総額と1.6倍以上違うとき（分割の反映がずれているなど）と、株数が無いときは、一覧の時価総額から逆算する。"""
    n, m = _pos(u.get("shares")), _pos(u.get("mcap"))
    if not close > 0:
        return None
    if n and (m is None or 1 / 1.6 < n * close / m < 1.6):
        return n
    return m / close if m else None


def small_flags(df: pd.DataFrame, shares: float | None, nxt) -> np.ndarray | None:
    """日ごとに「時価総額1000億円未満で★なし」か（Decision Panel の capBlk と同じ）。時価総額＝いまの株数×その日の終値。
    ★＝確定した月足で、月足パラボリックが上向きになって1〜3か月目。"""
    if shares is None or not len(df):
        return None
    per = df.index.to_period("M")
    m = df.groupby(per).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    ps, psb = A.ps_state(m["high"].to_numpy(float), m["low"].to_numpy(float), m["close"].to_numpy(float))
    star_m = (ps == 1) & (psb <= 2)
    k = m.index.get_indexer(per)
    done = np.asarray(A._period_last_flags(df.index, "M", nxt), bool)
    k = np.where(done, k, k - 1)
    star = np.where(k >= 0, star_m[np.maximum(k, 0)], False)
    return (df["close"].to_numpy(float) * shares < SMALL_CAP) & ~star


def small_days(res: pd.DataFrame, small: np.ndarray, years: int = 6) -> list:
    """小型・★なしで見送った合図の日（判定4になった最初の日）。サイトのチャートに灰色の ▲ で出す（Decision Panel の「小」と同じ日）。"""
    j = res["judge"].to_numpy()
    new = (j == 4) & (np.r_[0, j[:-1]] != 4) & small
    d = res.index[new]
    return [int(x.strftime("%y%m%d")) for x in d[d >= res.index[-1] - pd.Timedelta(days=365 * years)]]


def signal_days(res: pd.DataFrame, years: int = 6, small: np.ndarray | None = None) -> list:
    """過去の合図の日（判定4になった最初の日）。サイトのチャートに ▲ で出す。small＝小型の見送りの日（合図に数えない）。"""
    # v97b：TradingView の Decision Panel の既定（「条件がそろった日すべて（10営業日あける）」）と同じく、前の印から10営業日は出さない
    j = res["judge"].to_numpy()
    if small is not None:
        j = np.where(small, 0, j)
    new = np.where((j == 4) & (np.r_[0, j[:-1]] != 4))[0]
    keep, last = [], None
    for i in new:
        if last is None or i - last >= 10:
            keep.append(i)
            last = i
    d = res.index[keep]
    d = d[d >= res.index[-1] - pd.Timedelta(days=365 * years)]
    return [int(x.strftime("%y%m%d")) for x in d]
