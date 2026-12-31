"""安値の切り上げ。Liquidity Pools（TradingView の自作インジケータ）と、サイトのチャートの HL・LL と同じ山谷で見る。サイト（run.py）と検証（research_hl.py）で同じ式を使う。

- 谷：左右5本より安い足（swing_points）。右の5本が出そろって決まるので、分かるのは谷の5本後
- 切り上げ（HL）：いちばん新しい谷が、その前の区間の安値より高い。切り下げ（LL）：低い
- 割った：その谷のあとに、谷の安値より下をつけた
- 続けて：切り上げが、山をはさんで何回続いたか
検証は research/hl_eval.md。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

R = 5   # 谷が決まるまでの右の本数


def swing_points(df: pd.DataFrame, L: int = 5) -> list:
    """v129：Liquidity Pools（Liquidity_Pools_Light.pine）の山谷と同じ決め方。
    山＝左右 L 本に高い高値がない足（左は同じ高さも不可＝同じなら左が山、右は同じ高さまで可。ta.pivothigh と同じ）。谷も同じ。
    同じ向きの山が続く区間はひとつのスイングとして、比較の基準（前の区間の極値）を区間の外に固定する。
    v130：上位の格（左右 L2=10 本でも山・谷になっているもの。Pine の「上位の格」と同じ。●を透明度75で敷く）を 1 で返す。
    返り値：[(足の番号, 1=山/-1=谷, 価格, 印 0=なし 1=HH 2=LH 3=HL 4=LL, 上位の格 0/1)]"""
    L2 = 10
    h = df["high"].to_numpy(float)
    lo = df["low"].to_numpy(float)
    n = len(h)
    out = []
    zz, lastH, prevH, lastL, prevL = 0, np.nan, np.nan, np.nan, np.nan
    for i in range(L, n - L):
        if np.isnan(h[i]) or np.isnan(lo[i]):
            continue
        isH = h[i] > np.nanmax(h[i - L:i]) and h[i] >= np.nanmax(h[i + 1:i + L + 1])
        isL = lo[i] < np.nanmin(lo[i - L:i]) and lo[i] <= np.nanmin(lo[i + 1:i + L + 1])
        if isH:   # Pine と同じく、同じ足なら山を先に処理する
            new = zz != 1
            if new:
                prevH = lastH
            m = 0 if np.isnan(prevH) else (1 if h[i] > prevH else 2)
            dg = int(i >= L2 and i + L2 < n and h[i] > np.nanmax(h[i - L2:i]) and h[i] >= np.nanmax(h[i + 1:i + L2 + 1]))
            out.append((i, 1, float(h[i]), m, dg))
            if new or h[i] > lastH:
                lastH = h[i]
            zz = 1
        if isL:
            new = zz != -1
            if new:
                prevL = lastL
            m = 0 if np.isnan(prevL) else (3 if lo[i] > prevL else 4)
            dg = int(i >= L2 and i + L2 < n and lo[i] < np.nanmin(lo[i - L2:i]) and lo[i] <= np.nanmin(lo[i + 1:i + L2 + 1]))
            out.append((i, -1, float(lo[i]), m, dg))
            if new or lo[i] < lastL:
                lastL = lo[i]
            zz = -1
    return out


def tail(pts: list, total: int, n: int) -> list:
    """直近 n 本のチャートに入る山谷だけを、チャートの中の番号に直す（v195：上場から n 本に満たない銘柄で、印が右へずれていた）"""
    b = max(0, total - n)
    return [(i - b, *x) for i, *x in pts if i >= b]


def series(pts: list, low: np.ndarray):
    """足ごとの (向き 1=HL/-1=LL/0=まだ無い, 続いた回数, 谷の足の番号, 割ったか)。その足までに分かっていたことだけを使う"""
    n = len(low)
    k, cnt, at, br = np.zeros(n, int), np.zeros(n, int), np.full(n, -1), np.zeros(n, bool)
    ev, run, base, leg = {}, 0, 0, False
    for i, z, v, m, _ in pts:   # pts は古い順
        if z == 1:
            leg = False
            continue
        if not leg:              # 山をはさんだ新しい谷
            base, leg = run, True
        run = base + 1 if m == 3 else 0
        if i + R < n:
            ev[i + R] = (1 if m == 3 else -1 if m == 4 else 0, run, i, v)
    cur = None
    broke = False
    for t in range(n):
        if t in ev:
            cur = ev[t]
            broke = False   # 右の5本は谷より安くないので、決まった時点では割っていない
        if cur is None:
            continue
        if low[t] < cur[3]:
            broke = True
        k[t], cnt[t], at[t], br[t] = cur[0], cur[1], cur[2], broke
    return k, cnt, at, br


def today(pts: list, low: np.ndarray):
    """今の状態 → [向き（1／-1）, 続いた回数, 谷から何日目か, 谷の安値, 割ったか 0/1]。谷がまだ無ければ None"""
    k, cnt, at, br = series(pts, low)
    if not len(k) or k[-1] == 0:
        return None
    return [int(k[-1]), int(cnt[-1]), int(len(k) - 1 - at[-1]), float(low[at[-1]]), int(br[-1])]
