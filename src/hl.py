"""安値の切り上げ。Liquidity Pools（TradingView の自作インジケータ）と、サイトのチャートの HL・LL と同じ山谷で見る。サイト（run.py）と検証（research_hl.py）で同じ式を使う。

- 谷：左右5本より安い足（swing_points）。右の5本が出そろって決まるので、分かるのは谷の5本後
- 切り上げ（HL）：いちばん新しい谷が、その前の区間の安値より高い。切り下げ（LL）：低い
- 割った：その谷のあとに、谷の安値より下をつけた
- 続けて：切り上げが、山をはさんで何回続いたか
- 波（v196）：Liquidity Pools の価格ラベルの番号と同じ数え方。切り下げた安値＝起点 (0)、高値を切り上げるたびに (1)(3)(5)…、そのあいだの切り上げた谷が (2)(4)(6)…。
  谷 (2) が決まってから、その谷を割らずに上がっている間が「第3波」。高値 (3) が決まり、それを超えないうちは「第4波（押し）」
検証は research/hl_eval.md（切り上げ）・research/wave_eval.md（波）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

R = 5   # 谷が決まるまでの右の本数


def swing_points(df: pd.DataFrame, L: int = 5, late: bool = False) -> list:
    """v129：Liquidity Pools（Liquidity_Pools_Light.pine）の山谷と同じ決め方。
    山＝左右 L 本に高い高値がない足（左は同じ高さも不可＝同じなら左が山、右は同じ高さまで可。ta.pivothigh と同じ）。谷も同じ。
    同じ向きの山が続く区間はひとつのスイングとして、比較の基準（前の区間の極値）を区間の外に固定する。
    v130：上位の格（左右 L2=10 本でも山・谷になっているもの。Pine の「上位の格」と同じ。●を透明度75で敷く）を 1 で返す。
    late=True：同じ高さが並んだとき、後ろの足を山・谷とする。2027-01-02 に TradingView の B11 の印と照らしたら、ta.pivothigh・pivotlow はこちらだった（初期値は今までのまま。サイトは後で直す）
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
        if late:
            isH = h[i] >= np.nanmax(h[i - L:i]) and h[i] > np.nanmax(h[i + 1:i + L + 1])
            isL = lo[i] <= np.nanmin(lo[i - L:i]) and lo[i] < np.nanmin(lo[i + 1:i + L + 1])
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


def number(pts: list) -> list:
    """山谷に波の番号を付ける（Liquidity Pools の waveH・newWv と同じ）→ [(足の番号, 1=山/-1=谷, 価格, 番号 か None)]。
    None＝番号なし（切り下げた高値、押し目の底でない谷、高値を切り上げる前の小さな谷など）"""
    leg, last, num, lo, org = 0, 0, False, np.nan, np.nan
    out = []
    for i, z, v, m, _ in pts:
        w = None
        if z == 1:
            if last != 1:
                num = False
            if m == 1 and not num:      # この山の続きで初めて、前の山を超えた
                leg += 1
                num = True
                w = leg * 2 - 1
            last = 1
        else:
            ext = last != -1 or v < lo   # 押し目の底か（同じ谷の続きの中で、いちばん安いか）
            prev = leg
            if m == 4:
                leg = 0
            if m != 3 and ext and (prev >= 1 or org != org or v < org):
                org = v
                w = 0
            elif m == 3 and ext and leg >= 1:
                w = leg * 2
            if ext:
                lo = v
            last = -1
        out.append((i, z, v, w))
    return out


def waves(pts: list, high: np.ndarray, low: np.ndarray, close: np.ndarray):
    """足ごとの波。その足までに分かっていたことだけを使う（山谷は右の5本が出そろってから）
    → dict(w いま第何波か（0＝数えられない）, b 起点の谷の足の番号, v その谷の安値, top 前の高値（第1波では無し）, x 前の高値を終値で超えたか, xi 初めて超えた足の番号（同じ起点の中で。まだなら -1）, r 押しの深さ（前の上げの何割を戻したか。奇数の波だけ）)
    奇数＝上げの波（谷が決まってから）、偶数＝押しの波（高値が決まってから）。起点の谷を割ったら 0"""
    n = len(low)
    W, B, X, XI = np.zeros(n, int), np.full(n, -1), np.zeros(n, bool), np.full(n, -1)
    first: dict = {}
    V, T, D = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    ev: dict = {}
    for i, z, v, w in number(pts):
        if i + R < n:
            ev.setdefault(i + R, []).append((i, z, v, w))
    nan = float("nan")
    w, x, pk = 0, False, False       # いまの波、前の高値を超えたか、起点の谷のあとに山が決まったか
    cb, base = -1, nan               # 起点の谷
    pb, pv = -1, nan                 # その前の番号つきの谷
    top = dep = nan                  # いちばん新しい番号つきの高値、押しの深さ
    for t in range(n):
        for i, z, v, q in ev.get(t, []):
            if z == 1:
                pk = True
                if w and (q is not None or (w % 2 and top == top and v > top)):   # 高値を切り上げた（同じ波の中で、さらに上の山も）→ 押しへ
                    top = v
                    w, x = (q if q is not None else w) + 1, False
            elif q is not None:      # 番号つきの谷 → 上げの波へ
                if q == 0:
                    pb, pv, top, dep = -1, nan, nan, nan
                else:
                    if w % 2 == 0 and w:      # 押しから来た。いままでの起点が、ひとつ前の谷になる
                        pb, pv = cb, base
                    dep = (top - v) / (top - pv) if top > pv else nan
                w, x, pk, cb, base = q + 1, False, False, i, v
        if w and low[t] < base:
            if w % 2 and w > 1 and not pk and not x and low[t] >= pv:   # 上げに転じたと見た谷を割った。ひとつ前の谷は守っている → まだ押しの途中
                w, cb, base = w - 1, pb, pv
            else:
                w, x = 0, False      # 起点の谷を割った。次の番号つきの谷が決まるまで数えない
        elif w and w % 2 == 0 and high[t] > top:   # 押しと見たあと、谷を作らずに高値を更新した → 前の波の続き
            w, x = w - 1, True
        if w % 2 and top == top and close[t] > top:
            x = True
        W[t], X[t] = w, x
        if w:
            B[t], V[t], T[t] = cb, base, top
            D[t] = dep if w % 2 else nan
            if x:
                XI[t] = first.setdefault(cb, t)
    return {"w": W, "b": B, "v": V, "top": T, "x": X, "xi": XI, "r": D}


def wave_today(pts: list, high: np.ndarray, low: np.ndarray, close: np.ndarray):
    """今の波 → [第何波か（0＝数えられない）, 起点の谷から何日目か, 谷の安値, 前の高値（第1波は None）, 前の高値を終値で超えたか 0/1, 押しの深さ（%）か None, 初めて超えてから何日目か（0＝今日）か None]"""
    if not len(low) or not any(p[1] == -1 for p in pts):
        return None
    W = waves(pts, high, low, close)
    w = int(W["w"][-1])
    if not w:
        return [0, None, None, None, 0, None, None]
    t, r = float(W["top"][-1]), float(W["r"][-1])
    return [w, int(len(low) - 1 - W["b"][-1]), float(W["v"][-1]), t if t == t else None, int(W["x"][-1]), round(r * 100) if r == r else None, int(len(low) - 1 - W["xi"][-1]) if W["x"][-1] else None]


def marks(pts: list) -> list:
    """チャートの山谷に書く波の番号（Liquidity Pools のラベルと同じ見え方）。pts と同じ並びで、番号 か None。
    押しの谷の番号は、もっと下の谷ができたら新しい方へ移る。高値を切り上げるまでは仮なので、マイナス1してから符号を反転して返す（(2?)→-3、(0?)→-1）"""
    out, tent = [], None
    for _, z, _, w in number(pts):
        if z == 1:
            if w is not None and tent is not None:
                out[tent] = -out[tent] - 1      # 高値を切り上げた → 直前の谷の番号が決まる
                tent = None
            out.append(w)
        elif w is None:
            out.append(None)
        else:
            if tent is not None:
                out[tent] = None
            tent = len(out)
            out.append(-w - 1)
    return out
