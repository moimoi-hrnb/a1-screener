"""Bar-by-bar Python copy of the auto-anchor logic in AVWAP_STR_d_auto.pine.

It mirrors the Pine code statement for statement (weekly aggregation from chart
bars, 26-week MAB peak/trough detection, near-equal tolerance with pivot check,
early confirmation on +/-crashPct moves), so its output can be compared with
TradingView's output for the same symbol.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Params:
    mabLen: int = 26
    mabType: str = "SMA"
    turnPct: float = 1.0
    tolPct: float = 2.0
    swingLen: int = 2
    crashPct: float = 50.0


@dataclass
class Result:
    # per bar: anchor bar index known at that bar (or -1), and the reason
    hiBar: np.ndarray
    loBar: np.ndarray
    hiWhy: list
    loWhy: list
    # events: (confirm_bar, kind 'H'/'L', anchor_bar, rule 'MAB'/'CRASH')
    events: list = field(default_factory=list)
    weeks: pd.DataFrame | None = None


def week_key(ts: pd.Timestamp) -> tuple:
    iso = ts.isocalendar()
    return (iso[0], iso[1])


def run(df: pd.DataFrame, p: Params = Params()) -> Result:
    """df: daily bars with columns date, high, low (sorted ascending)."""
    n = len(df)
    dates = pd.to_datetime(df["date"]).tolist()
    H = df["high"].to_numpy(float)
    L = df["low"].to_numpy(float)

    WH: list[float] = []
    WL: list[float] = []
    WHI: list[int] = []
    WLI: list[int] = []
    WT: list[pd.Timestamp] = []
    UP: list[float] = []
    LO: list[float] = []
    sumWH = 0.0
    sumWL = 0.0
    emaH = math.nan
    emaL = math.nan
    mDir, mExt, mExtI = 0, math.nan, -1
    zDir, zI, zStart = 0, -1, 0
    aHw, aLw = -1, -1
    aHwhy, aLwhy = "", ""
    wH = math.nan
    wL = math.nan
    wHI = wLI = -1
    wT = None
    hiBar = np.full(n, -1)
    loBar = np.full(n, -1)
    hiWhy = [""] * n
    loWhy = [""] * n
    events = []

    def is_swing_high(k, w):
        hk = WH[k]
        for m in range(max(0, k - p.swingLen), min(w, k + p.swingLen) + 1):
            if m != k and WH[m] > hk:
                return False
        return True

    def is_swing_low(k, w):
        lk = WL[k]
        for m in range(max(0, k - p.swingLen), min(w, k + p.swingLen) + 1):
            if m != k and WL[m] < lk:
                return False
        return True

    def pick_high(a, b, c, w):
        mx = a
        for k in range(a, b + 1):
            if WH[k] > WH[mx]:
                mx = k
        pick = mx
        lim = WH[mx] * (1 - p.tolPct / 100)
        if mx < c:
            for k in range(mx + 1, c + 1):
                if WH[k] >= lim and is_swing_high(k, w):
                    pick = k
        return pick

    def pick_low(a, b, c, w):
        mn = a
        for k in range(a, b + 1):
            if WL[k] < WL[mn]:
                mn = k
        pick = mn
        lim = WL[mn] * (1 + p.tolPct / 100)
        if mn < c:
            for k in range(mn + 1, c + 1):
                if WL[k] <= lim and is_swing_low(k, w):
                    pick = k
        return pick

    def near_top(k):
        mx = max(WH[max(0, k - p.mabLen + 1): k + 1])
        return WH[k] >= mx * (1 - p.tolPct / 100)

    def near_bottom(k):
        mn = min(WL[max(0, k - p.mabLen + 1): k + 1])
        return WL[k] <= mn * (1 + p.tolPct / 100)

    prev_key = None
    for t in range(n):
        key = week_key(dates[t])
        newWeek = prev_key is not None and key != prev_key
        prev_key = key
        if newWeek and not math.isnan(wH):
            WH.append(wH); WL.append(wL); WHI.append(wHI); WLI.append(wLI); WT.append(wT)
            w = len(WH) - 1
            sumWH += wH
            sumWL += wL
            if w >= p.mabLen:
                sumWH -= WH[w - p.mabLen]
                sumWL -= WL[w - p.mabLen]
            up = math.nan
            lo = math.nan
            if w >= p.mabLen - 1:
                if p.mabType == "SMA":
                    up = sumWH / p.mabLen
                    lo = sumWL / p.mabLen
                else:
                    alpha = 2.0 / (p.mabLen + 1)
                    emaH = sumWH / p.mabLen if math.isnan(emaH) else alpha * wH + (1 - alpha) * emaH
                    emaL = sumWL / p.mabLen if math.isnan(emaL) else alpha * wL + (1 - alpha) * emaL
                    up, lo = emaH, emaL
            UP.append(up); LO.append(lo)

            if p.crashPct > 0:
                if zDir == 0:
                    zDir, zI = 1, w
                elif zDir == 1:
                    if wH > WH[zI]:
                        zI = w
                    elif wL <= WH[zI] * (1 - p.crashPct / 100):
                        k = pick_high(zStart, zI, w, w)
                        if near_top(k) and (aHw < 0 or k > aHw):
                            aHw = k
                            aHwhy = "CRASH"
                            events.append((t, "H", WHI[k], "CRASH"))
                        zDir = -1
                        m = zI
                        for j in range(zI, w + 1):
                            if WL[j] < WL[m]:
                                m = j
                        zStart, zI = zI, m
                else:
                    if wL < WL[zI]:
                        zI = w
                    elif wH >= WL[zI] * (1 + p.crashPct / 100):
                        k = pick_low(zStart, zI, w, w)
                        if near_bottom(k) and (aLw < 0 or k > aLw):
                            aLw = k
                            aLwhy = "CRASH"
                            events.append((t, "L", WLI[k], "CRASH"))
                        zDir = 1
                        m = zI
                        for j in range(zI, w + 1):
                            if WH[j] > WH[m]:
                                m = j
                        zStart, zI = zI, m

            if not math.isnan(up):
                if mDir == 0:
                    if w > 0 and not math.isnan(UP[w - 1]):
                        mDir = 1 if up >= UP[w - 1] else -1
                        mExt = up if mDir == 1 else lo
                        mExtI = w
                elif mDir == 1:
                    if up > mExt:
                        mExt, mExtI = up, w
                    elif up <= mExt * (1 - p.turnPct / 100):
                        k = pick_high(max(0, mExtI - p.mabLen + 1), mExtI, mExtI, w)
                        if aHw < 0 or k >= aHw:
                            if k != aHw:
                                events.append((t, "H", WHI[k], "MAB"))
                            aHw = k
                            aHwhy = "MAB"
                        mDir = -1
                        mi = mExtI
                        for j in range(mExtI, w + 1):
                            if LO[j] < LO[mi]:
                                mi = j
                        mExt, mExtI = LO[mi], mi
                else:
                    if lo < mExt:
                        mExt, mExtI = lo, w
                    elif lo >= mExt * (1 + p.turnPct / 100):
                        k = pick_low(max(0, mExtI - p.mabLen + 1), mExtI, mExtI, w)
                        if aLw < 0 or k >= aLw:
                            if k != aLw:
                                events.append((t, "L", WLI[k], "MAB"))
                            aLw = k
                            aLwhy = "MAB"
                        mDir = 1
                        mx = mExtI
                        for j in range(mExtI, w + 1):
                            if UP[j] > UP[mx]:
                                mx = j
                        mExt, mExtI = UP[mx], mx

            if aLw < 0 and aHw >= 0:
                mn = 0
                for j in range(0, aHw + 1):
                    if WL[j] < WL[mn]:
                        mn = j
                aLw = mn
                aLwhy = "FALLBACK"
                events.append((t, "L", WLI[mn], "FALLBACK"))
            if aHw < 0 and aLw >= 0:
                mx = 0
                for j in range(0, aLw + 1):
                    if WH[j] > WH[mx]:
                        mx = j
                aHw = mx
                aHwhy = "FALLBACK"
                events.append((t, "H", WHI[mx], "FALLBACK"))

        if newWeek or math.isnan(wH):
            wH, wL, wHI, wLI, wT = H[t], L[t], t, t, dates[t]
        else:
            if H[t] > wH:
                wH, wHI = H[t], t
            if L[t] < wL:
                wL, wLI = L[t], t

        hiBar[t] = WHI[aHw] if aHw >= 0 else -1
        loBar[t] = WLI[aLw] if aLw >= 0 else -1
        hiWhy[t] = aHwhy
        loWhy[t] = aLwhy

    weeks = pd.DataFrame({"week": WT, "high": WH, "low": WL, "up": UP, "lo": LO})
    return Result(hiBar, loBar, hiWhy, loWhy, events, weeks)


def avwap_from(df: pd.DataFrame, anchor: int, col: str) -> np.ndarray:
    """AVWAP of df[col] weighted by volume from bar `anchor` (inclusive)."""
    v = df["volume"].to_numpy(float)
    x = df[col].to_numpy(float)
    out = np.full(len(df), np.nan)
    if anchor < 0:
        return out
    pv = np.cumsum((x * v)[anchor:])
    vv = np.cumsum(v[anchor:])
    with np.errstate(invalid="ignore", divide="ignore"):
        out[anchor:] = pv / vv
    return out
