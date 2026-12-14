"""A1_Decision Panel [Screener] v18 の判定を Python で再現する。

TradingView の Pine（A1 v18）と同じ式・同じ順番で、日足の終値の時点（引け後）の値を出す。
場中の見込み（出来高の見積もり）は使わない（引け後だけ更新するため）。
入力はすべて pandas.DataFrame（index＝日付、列 open/high/low/close/volume）。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

VOL_MULT = 1.5
ADR_MIN = 2.0


# ───────────── 小さな部品（Pine の ta.* と同じ動き） ─────────────
def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def highest(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).max()


def stdev_pop(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).std(ddof=0)


def barssince(cond: np.ndarray) -> np.ndarray:
    out = np.full(len(cond), np.nan)
    last = -1
    for i, c in enumerate(cond):
        if c:
            last = i
        if last >= 0:
            out[i] = i - last
    return out


def valuewhen(cond: np.ndarray, src: np.ndarray) -> np.ndarray:
    out = np.full(len(cond), np.nan)
    v = np.nan
    for i, c in enumerate(cond):
        if c:
            v = src[i]
        out[i] = v
    return out


# ───────────── G/V地合い（IWF÷IWD、配当調整後）：米国の日付ごとの状態 0〜6 ─────────────
def gv_states(ratio: pd.Series) -> pd.Series:
    r = ratio.dropna()
    idx = r.index
    vals = r.to_numpy(float)
    n = len(vals)
    wk: list[float] = []
    m10 = np.full(n, np.nan)
    weeks = idx.to_period("W-FRI")
    for i in range(n):
        if i > 0 and weeks[i] != weeks[i - 1]:
            wk.append(vals[i - 1])
        if len(wk) >= 9:
            m10[i] = (sum(wk[-9:]) + vals[i]) / 10.0
    gp = pd.Series(np.log(vals / m10), index=idx)
    sg = stdev_pop(gp, 252) * math.sqrt(252 / 251.0)
    g1 = (gp / sg).where(sg > 0)
    mo = ((gp - gp.shift(10)) / sg).where(sg > 0)
    up = False
    ht = 0
    st = np.zeros(n, int)
    g1v, mov = g1.to_numpy(), mo.to_numpy()
    for i in range(n):
        a, b = g1v[i], mov[i]
        if not (np.isnan(a) or np.isnan(b)):
            if up:
                if a < -0.05:
                    up = False
            elif a >= 0.15:
                up = True
            if ht == 0:
                if a >= 1.3:
                    ht = 1 if b >= 1.0 else 2
            elif a < 1.2:
                ht = 0
            st[i] = 5 if ht == 1 else 6 if ht == 2 else (1 if b >= 0 else 2) if up else (3 if b >= 0 else 4)
        else:
            st[i] = 0
    out = pd.Series(st, index=idx)
    # v143：サイトの環境カード（B20 Growth Value Regime の「かんたん」の表と同じ：状態・続いた日数・日付・モメンタム）
    run_ = 0
    for i in range(n - 1, -1, -1):
        if st[i] != st[-1]:
            break
        run_ += 1
    gv_states.last = {"date": str(idx[-1].date()) if n else None, "run": int(run_),
                      "mom": (None if n == 0 or np.isnan(mov[-1]) else round(float(mov[-1]), 2))}
    return out


GV_NAME = {1: "リスクオン", 2: "強気・減速", 3: "回復の兆し", 4: "リスクオフ", 5: "強気・過熱", 6: "過熱・減速", 0: "計算中"}


# ───────────── 月足・週足の「その日の引けまでに確定した足」 ─────────────
def _period_last_flags(dates: pd.DatetimeIndex, freq: str, next_session: pd.Timestamp | None) -> np.ndarray:
    """各日が、その期間（月・週）の最後の取引日か。最後の日は、次の取引日（暦から求めたもの）で判定する。"""
    per = dates.to_period(freq)
    last = np.zeros(len(dates), bool)
    last[:-1] = per[1:] != per[:-1]
    if len(dates):
        if next_session is None:
            last[-1] = False
        else:
            last[-1] = pd.Timestamp(next_session).to_period(freq) != per[-1]
    return last


def monthly_cloud(df: pd.DataFrame, next_session) -> np.ndarray:
    """月足MAクラウド：2＝緑（終値が高値の6か月平均より上）、0＝赤（安値の6か月平均より下）、1＝灰。
    その日が月の最後の取引日ならその月の値、それ以外は前の月の値（Pine の lookahead＋time_close と同じ）。"""
    per = df.index.to_period("M")
    m = df.groupby(per).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    cH = m["high"].rolling(6, min_periods=6).mean()
    cL = m["low"].rolling(6, min_periods=6).mean()
    cs = pd.Series(np.where(m["close"] > cH, 2, np.where(m["close"] < cL, 0, 1)), index=m.index).astype(float)
    cs[cH.isna() | cL.isna()] = np.nan
    last = _period_last_flags(df.index, "M", next_session)
    cur = cs.reindex(per).to_numpy()
    prev = cs.shift(1).reindex(per).to_numpy()
    out = np.where(last, cur, prev)
    return np.where(np.isnan(out), 1, out)  # nz(…, 1)


def weekly_stage(df: pd.DataFrame, next_session) -> np.ndarray:
    per = df.index.to_period("W-FRI")
    w = df.groupby(per).agg(close=("close", "last"))
    c = w["close"]
    m30 = c.rolling(30, min_periods=30).mean()
    m10 = c.rolling(10, min_periods=10).mean()
    sl = (m30 / m30.shift(4) - 1) * 100
    a2 = (c > m30) & (sl > 0.5) & (m10 > m30)
    a4 = (c < m30) & (sl < -0.5)
    fl = sl.abs() <= 0.5
    a1 = fl & (m30 < m30.shift(4)) & ~a2 & ~a4
    a3 = fl & (m30 > m30.shift(4)) & ~a2 & ~a4
    st2 = a2 | (~a1 & ~a2 & ~a3 & ~a4 & (c > m30))
    stg = pd.Series(np.where(st2, 2, np.where(a4, 4, np.where(a1, 1, np.where(a3, 3, 0)))), index=w.index)
    stg[m30.isna()] = 0
    last = _period_last_flags(df.index, "W-FRI", next_session)
    cur = stg.reindex(per).to_numpy()
    prev = stg.shift(1).reindex(per).to_numpy()
    out = np.where(last, cur, prev)
    return np.nan_to_num(out, nan=0).astype(int)


# ───────────── 本体 ─────────────
def compute(df: pd.DataFrame, is_jp: bool, idx: pd.DataFrame, vix: pd.Series, spy: pd.Series | None,
            gv: pd.Series | None, next_session, fg: pd.Series | None = None) -> pd.DataFrame:
    """1銘柄の各日の判定を返す。
    idx：日本株は TOPIX、米国株は S&P500 の日足（close/low/volume）
    vix：VIX の終値（米国の日付）
    spy：SPY の終値（米国株だけ）
    gv ：G/V の状態（米国の日付。日本株だけ）
    fg ：恐怖指数（CNN Fear & Greed の再現。S&P500 の日付。米国株だけ。40 未満の日の合図は見送る）
    """
    df = df.sort_index()
    d = df.index
    c = df["close"]
    h = df["high"]
    lo = df["low"]
    v = df["volume"].astype(float)
    n = len(df)

    # 指数（自分の足で計算してから日付で合わせる。同じ日の値。なければその前の値）
    ix = idx.sort_index()
    ix_c = ix["close"]
    ix_feats = pd.DataFrame({
        "C": ix_c, "L": ix["low"], "V": ix["volume"] if "volume" in ix else np.nan,
        "M200": sma(ix_c, 200), "M50": sma(ix_c, 50), "HI": highest(ix_c, 252)})
    A = ix_feats.reindex(d, method="ffill")
    ixC, ixL, ixV = A["C"].to_numpy(), A["L"].to_numpy(), A["V"].to_numpy()
    ix200, ix50, ixHi = A["M200"].to_numpy(), A["M50"].to_numpy(), A["HI"].to_numpy()

    # VIX・G/V：日本株は「前日の米国の引け」（米国の日付が日本の日付より前のもの）、米国株は同じ日
    def us_align(s: pd.Series) -> np.ndarray:
        s = s.sort_index()
        if is_jp:
            pos = s.index.searchsorted(d, side="left") - 1
        else:
            pos = s.index.searchsorted(d, side="right") - 1
        arr = s.to_numpy(float)
        out = np.full(n, np.nan)
        ok = pos >= 0
        out[ok] = arr[pos[ok]]
        return out

    vixA = us_align(vix)
    gvSt = np.nan_to_num(us_align(gv), nan=0).astype(int) if (is_jp and gv is not None) else np.zeros(n, int)
    spyC = us_align(spy) if (not is_jp and spy is not None) else np.full(n, np.nan)
    fgA = us_align(fg) if (not is_jp and fg is not None) else np.full(n, np.nan)
    with np.errstate(invalid="ignore"):
        fgBlk = (not is_jp) & ~np.isnan(fgA) & (np.nan_to_num(fgA, nan=100.0) < 40)

    # ── 地合い：FTD（簡略版） ──
    with np.errstate(invalid="ignore", divide="ignore"):
        ixDD = np.where(ixHi > 0, (ixHi - ixC) / ixHi * 100.0, 0.0)
    ixDD = np.nan_to_num(ixDD, nan=0.0)
    corr = False
    lowRef = np.nan
    lowBar = None
    day1 = None
    attLow = np.nan
    ftdLow = np.nan
    ftdOK = np.zeros(n, bool)
    for i in range(n):
        C, L = ixC[i], ixL[i]
        Cp = ixC[i - 1] if i > 0 else np.nan
        ixUp = (not np.isnan(C)) and (not np.isnan(Cp)) and C > Cp
        ixGain = (C / Cp - 1) * 100.0 if (i > 0 and Cp > 0) else 0.0
        V, Vp = ixV[i], (ixV[i - 1] if i > 0 else np.nan)
        ixVolUp = np.isnan(V) or V <= 0 or np.isnan(Vp) or V > Vp
        hiNow = (not np.isnan(ixHi[i])) and C >= ixHi[i]
        if not corr:
            if (np.isnan(ftdLow) and ixDD[i] >= 8.0) or ((not np.isnan(ftdLow)) and C < ftdLow):
                corr = True
                lowRef = L
                lowBar = i
                day1 = None
            elif hiNow:
                ftdLow = np.nan
        else:
            if hiNow:
                corr = False
                ftdLow = np.nan
                day1 = None
            elif L < lowRef:
                lowRef = L
                lowBar = i
                day1 = None
            elif day1 is None:
                if ixUp and lowBar is not None and i - lowBar <= 3:
                    day1 = i
                    attLow = lowRef
            else:
                k = i - day1 + 1
                if 4 <= k <= 12 and ixGain >= 1.25 and ixVolUp:
                    corr = False
                    ftdLow = attLow
                    day1 = None
                elif k > 12:
                    day1 = None
        ftdOK[i] = not corr

    # ── 地合い：底打ちレーダーの段階（簡略版） ──
    b16 = 0
    panic = False
    cMin = np.nan
    s3Low = np.nan
    b16s = np.zeros(n, int)
    for i in range(n):
        C = ixC[i]
        vx = vixA[i]
        hiNow = (not np.isnan(ixHi[i])) and C >= ixHi[i]
        if b16 == 0:
            if ixDD[i] >= 10.0:
                b16 = 1
                panic = False
                cMin = C
        else:
            if hiNow:
                b16 = 0
            else:
                if b16 < 3:
                    cMin = C if np.isnan(cMin) else min(cMin, C)
                if b16 == 1 and (not np.isnan(vx)) and vx >= 30:
                    b16 = 2
                    panic = True
                if b16 in (1, 2):
                    if (panic and (not np.isnan(vx)) and vx <= 25) or ((not panic) and ftdOK[i] and (not np.isnan(vx)) and vx <= 25):
                        b16 = 3
                        s3Low = cMin
                if b16 == 3 and (not np.isnan(ix50[i])) and C > ix50[i]:
                    b16 = 4
                if b16 in (3, 4) and C < s3Low:
                    b16 = 5
        b16s[i] = b16
    with np.errstate(invalid="ignore"):
        mIdx200 = ixC > ix200

    # ── 銘柄：Stage 2 ──
    sma50 = sma(c, 50)
    sma150 = sma(c, 150)
    ch150 = sma150 - sma150.shift(20)
    sl150 = ch150 / sma150 * 100.0
    s2a = (c > sma150) & (sl150 > 0.5) & (sma50 > sma150)
    s4a = (c < sma150) & (sl150 < -0.5)
    flatS = sl150.abs() <= 0.5
    s1 = flatS & (sma150 < sma150.shift(20)) & ~s2a & ~s4a
    s3 = flatS & (sma150 > sma150.shift(20)) & ~s2a & ~s4a
    noneS = ~s1 & ~s2a & ~s3 & ~s4a
    stage2 = s2a | (noneS & (c > sma150))
    stNum = np.where(stage2, 2, np.where(s4a, 4, np.where(s1, 1, np.where(s3, 3, 0))))

    clM = monthly_cloud(df, next_session)
    redM = clM == 0
    wStg = weekly_stage(df, next_session)

    # ── RS（SPY比、直近26本の中の順位）。v20：日本株も TOPIX 比で出す（参考の表示。日本株の判定には使わない） ──
    rsSpy = np.full(n, np.nan)
    rsB = ixC if is_jp else spyC
    if True:
        buf: list[float] = []
        cv = c.to_numpy(float)
        for i in range(n):
            b = rsB[i]
            if (not np.isnan(b)) and b > 0 and not np.isnan(cv[i]):
                rs = cv[i] / b
                buf.append(rs)
                if len(buf) > 26:
                    buf.pop(0)
                if len(buf) >= 26:
                    srt = sorted(buf)
                    rk = len(srt) - 1
                    for j, x in enumerate(srt):
                        if rs <= x:
                            rk = j
                            break
                    rsSpy[i] = rk / 25.0 * 100.0
    rsOK = ~np.isnan(rsSpy) & (np.nan_to_num(rsSpy) >= 80)

    # ── きっかけ・出来高・ADR・売買代金 ──
    hh20p = highest(h, 20).shift(1)
    brk = (c > hh20p).to_numpy()
    vol50 = sma(v, 50)
    vRatio = (v / vol50).where(vol50 > 0)
    volx = (vRatio >= VOL_MULT).fillna(False).to_numpy()
    adrP = 100.0 * (sma(h / lo, 20).shift(1) - 1)
    adrOK = (adrP >= ADR_MIN).fillna(False).to_numpy()
    # v19：ATR 倍（TradingView の B3 ATR Display と同じ：(終値÷50日平均−1)÷(ATR14÷終値)。ATR はワイルダー平均）
    _pc = c.shift(1)
    _tr = pd.concat([h - lo, (h - _pc).abs(), (lo - _pc).abs()], axis=1).max(axis=1)
    _atr = _tr.ewm(alpha=1 / 14, adjust=False).mean()
    atrx = (c / sma(c, 50) - 1) / (_atr / c)
    gvHot = is_jp & (gvSt == 5)
    mktOK = (b16s != 5) & ~gvHot if is_jp else np.nan_to_num(mIdx200, nan=0).astype(bool)
    st2 = stage2.fillna(False).to_numpy()
    b16p = np.r_[0, b16s[:-1]]
    brSig = is_jp & (b16s != b16p) & (b16s >= 2) & (b16s <= 4) & ~gvHot & (gvSt == 4)
    if not is_jp:
        brSig = np.zeros(n, bool)
    cldOK = ~redM
    buyOK = mktOK & st2 & brk & volx
    goStd = buyOK & (is_jp | rsOK) & (is_jp | adrOK)
    goOK0 = (goStd | brSig) & cldOK
    s3a, s4n = s3.fillna(False).to_numpy(), s4a.fillna(False).to_numpy()
    stgOut = s3a | s4n
    stgOutP = np.r_[False, stgOut[:-1]]
    stgNew = stgOut & ~stgOutP
    tv20 = sma(v * c, 20)
    liqOK = (tv20 >= (1.0e9 if is_jp else 2.0e7)).fillna(False).to_numpy()
    volP = volx
    thr = highest(h, 20).to_numpy()
    cv = c.to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        gapPct = np.where(thr > 0, (thr / cv - 1) * 100.0, np.nan)

    def _judge(blk, mk=None):
        # blk の日は新しい合図を出さない（米国株の恐怖指数）。blk がすべて False なら恐怖指数なしの判定
        # v130：mk を渡すと地合い①をその値で判定（すべて True ＝「地合いが○なら」の参考の判定）
        if mk is None:
            mk = mktOK
            g0 = goOK0
        else:
            g0 = ((mk & st2 & brk & volx & (is_jp | rsOK) & (is_jp | adrOK)) | brSig) & cldOK
        goOK = g0 & liqOK & ~blk
        othOK = ~blk & mk & st2 & cldOK & liqOK & (is_jp | rsOK) & (is_jp | adrOK)
        goP = (othOK & brk & volP) | (brSig & cldOK & liqOK)
        nearOK = othOK & ~goP & (np.nan_to_num(gapPct, nan=1e9) <= 3.0)
        goOKp = np.r_[False, goOK[:-1]]
        goNew = goOK & ~goOKp
        since = np.nan_to_num(barssince(goNew), nan=999)
        sigC = valuewhen(goNew, cv)
        lateIn = ~goP & (since >= 1) & (since <= 4) & mk & st2 & cldOK
        lateOK = lateIn & (cv <= np.nan_to_num(sigC, nan=-1))
        lateWt = lateIn & (cv > np.nan_to_num(sigC, nan=np.inf))
        j = np.where(goP, 4, np.where(lateOK, 3, np.where(lateWt, 2, np.where(nearOK, 1, 0))))
        return j, since, sigC, othOK, goP

    fgStop = fgBlk & goOK0 & liqOK
    judge, since, sigC, othOK, goP = _judge(fgBlk)
    judge = np.where(fgStop, 0, judge)  # 米国株：恐怖指数が40未満の日の合図は見送り（チャートと同じ）
    # v18：恐怖指数がなければ出ていた判定（参考。米国株で恐怖指数が40未満の日だけ）
    # v130：地合い①が×の日も、地合いが○なら出ていた判定を参考に出す（恐怖指数と同じく点線の枠）。fjR：1 恐怖指数、2 地合い①、3 両方
    fgB = fgBlk if not is_jp else np.zeros(n, bool)
    if fgB.any() or (~mktOK).any():
        jN, sinceN, sigCN, _, _ = _judge(np.zeros(n, bool), mk=np.ones(n, bool))
        hF = fgB & (judge == 0)
        hM = ~mktOK & (judge == 0)
        held = (hF | hM) & (jN >= 1)
        fj = np.where(held, jN, np.nan)
        fjT = np.where(held & (jN == 2), sigCN, np.where(held & (jN == 1), thr, np.nan))
        fjL = np.where(held & ((jN == 2) | (jN == 3)), 5 - sinceN, np.nan)
        fjR = np.where(held, np.where(hM, np.where(hF, 3, 2), 1), np.nan)
    else:
        fj = fjT = fjL = fjR = np.full(n, np.nan)
    caut = (judge >= 1) & (wStg != 2) & ~(brSig & ~(othOK & brk & volP))
    okRS = is_jp | rsOK
    okADR = is_jp | adrOK
    flags = [mktOK, st2, brk, volP, cldOK, liqOK, okRS, okADR]
    miss = sum((~f).astype(int) for f in flags)
    cd = np.zeros(n, int)
    for k, f in enumerate(flags, start=1):
        cd = np.where(f, cd, cd * 10 + k)
    with np.errstate(invalid="ignore", divide="ignore"):
        upPct = (cv / np.r_[np.nan, cv[:-1]] - 1) * 100.0
    sellUS = np.where(stgOut, np.where(stgNew, 2, 1), 0) if not is_jp else np.full(n, np.nan)

    out = pd.DataFrame({
        "judge": judge,
        "target": np.where(judge == 2, sigC, np.where(judge == 1, thr, np.nan)),
        "left": np.where((judge == 2) | (judge == 3), 5 - since, np.nan),  # 3・2 の期限まであと何日（v19 から 3 も）
        "up": upPct,
        "caution": caut.astype(int),
        "missCode": np.where(miss >= 1, cd, np.nan),  # そろっていない条件を全部（v17 から 4つ以上も）
        "vol": vRatio.to_numpy(),
        "sellUS": sellUS,
        "since": np.where(since > 250, np.nan, since),
        "gap": gapPct,
        "miss": miss,
        "stage": stNum,
        "wStage": wStg,
        "mCloud": clM,
        "rs": rsSpy,
        "adr": adrP.to_numpy(),
        "atrx": atrx.to_numpy(),
        "tv": (tv20 / (1.0e8 if is_jp else 1.0e6)).to_numpy(),
        "bottom": (brSig & goP).astype(int),
        "gv": gvSt,
        "mkt": mktOK.astype(int),
        "b16": b16s,
        "close": cv,
        "fg": fgA,
        "fgStop": fgStop.astype(int),
        "fj": fj,
        "fjT": fjT,
        "fjL": fjL,
        "fjR": fjR,
    }, index=d)
    return out


# ───────────── 月足パラボリック（★：日本株の優先）─────────────
# TradingView の ta.sar と同じ計算（Pine のリファレンスの pine_sar を写したもの）
def pine_sar(h, l, c, start=0.02, inc=0.02, mx=0.2):
    n = len(c); out = np.full(n, np.nan)
    result = np.nan; maxMin = np.nan; acc = np.nan; isBelow = False
    for i in range(n):
        first = False
        if i == 0:
            continue
        if i == 1:
            if c[1] > c[0]:
                isBelow = True; maxMin = h[1]; result = l[0]
            else:
                isBelow = False; maxMin = l[1]; result = h[0]
            first = True; acc = start
        result = result + acc * (maxMin - result)
        if isBelow:
            if result > l[i]:
                first = True; isBelow = False; result = max(h[i], maxMin); maxMin = l[i]; acc = start
        else:
            if result < h[i]:
                first = True; isBelow = True; result = min(l[i], maxMin); maxMin = h[i]; acc = start
        if not first:
            if isBelow:
                if h[i] > maxMin:
                    maxMin = h[i]; acc = min(acc + inc, mx)
            else:
                if l[i] < maxMin:
                    maxMin = l[i]; acc = min(acc + inc, mx)
        if isBelow:
            result = min(result, l[i-1])
            if i > 1: result = min(result, l[i-2])
        else:
            result = max(result, h[i-1])
            if i > 1: result = max(result, h[i-2])
        out[i] = result
    return out

def ps_state(h, l, c):
    """ps (close>sar) と psB（上向きに変わってからの本数、なければ99）"""
    s = pine_sar(h, l, c)
    ps = np.where(np.isnan(s), 0, (c > s).astype(int))
    psB = np.full(len(c), 99)
    last = None
    for i in range(len(c)):
        if i > 0 and ps[i] == 1 and ps[i-1] == 0:
            last = i
        psB[i] = 99 if last is None else i - last
    return ps, psB


def new_state(so) -> np.ndarray:
    """so（1＝状態が立っている）が 0→1 に変わってからの本数（変わった本を0）。なければ99。Pine の ta.barssince と同じ。"""
    so = np.asarray(so, int)
    out = np.full(len(so), 99)
    last = None
    for i in range(len(so)):
        if i > 0 and so[i] == 1 and so[i - 1] == 0:
            last = i
        out[i] = 99 if last is None else i - last
    return out


def star_states(h, l, c) -> dict:
    """★（優先）の数える期間を3通りで。A：月足パラボリックが上向き／B：月足MAクラウドの中心が上向き／
    C：月足MAクラウドの下限が下げ止まり。最後の月足で「始まってから3か月以内」なら1。"""
    h, l, c = (np.asarray(x, float) for x in (h, l, c))
    ps, psB = ps_state(h, l, c)
    cH = pd.Series(h).rolling(6, min_periods=6).mean().to_numpy()
    cL = pd.Series(l).rolling(6, min_periods=6).mean().to_numpy()
    cM = (cH + cL) / 2
    with np.errstate(invalid="ignore"):
        bo = np.r_[0, (cM[1:] > cM[:-1]).astype(int)]
        co = np.r_[0, (cL[1:] >= cL[:-1]).astype(int)]
    out = {}
    for k, so, sb in (("A", ps, psB), ("B", bo, new_state(bo)), ("C", co, new_state(co))):
        out[k] = int(so[-1] == 1 and sb[-1] <= 2)
        out[k + "n"] = int(sb[-1] + 1) if so[-1] == 1 and sb[-1] < 99 else 0  # 何か月目（0＝立っていない）
        d = 0  # 下向き（立っていない）になって何か月目か（0＝上向き）
        if so[-1] == 0:
            for v in so[::-1]:
                if v != 0:
                    break
                d += 1
        out[k + "d"] = d
    return out


def month_states(daily: pd.DataFrame, next_session) -> dict | None:
    """サイトの「月足パラ」の列：日足から月足を作り、A・B・C それぞれ何か月目か（0＝下・立っていない）。
    確定した月足で見る（月の最後の取引日はその月、それ以外は前の月まで）。★と同じ数え方。"""
    if daily is None or len(daily) < 60:
        return None
    per = daily.index.to_period("M")
    m = daily.groupby(per).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    last_done = _period_last_flags(daily.index, "M", next_session)[-1]
    if not last_done:
        m = m.iloc[:-1]
    if len(m) < 8:
        return None
    st = star_states(m["high"].to_numpy(float), m["low"].to_numpy(float), m["close"].to_numpy(float))
    out = {k: st[k + "n"] for k in ("A", "B", "C")}
    out.update({k + "d": st[k + "d"] for k in ("A", "B", "C")})  # 下向きになって何か月目か
    # 月足雲（上・中・下）が今の状態になって何か月目か（monthly_cloud と同じ区分。確定した月足）
    cH = m["high"].rolling(6, min_periods=6).mean()
    cL = m["low"].rolling(6, min_periods=6).mean()
    cs = np.where(cH.isna() | cL.isna(), -1, np.where(m["close"] > cH, 2, np.where(m["close"] < cL, 0, 1)))
    n = 0
    if cs[-1] >= 0:
        for v in cs[::-1]:
            if v != cs[-1]:
                break
            n += 1
    out["CL"] = n or None
    return out
