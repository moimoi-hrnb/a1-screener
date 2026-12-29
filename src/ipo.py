"""上場後はじめてのベース（IPO base）を見つける。サイト（run.py）と検証（research_ipo.py）で同じ式を使う。

考え方は O'Neil の IPO base：上場直後の上げのあと、利確で下げて落ち着く「最初のもみ合い」。oratnek さんの note（2025-05-10、CRWV の例）では、
カップのあとの取っ手（handle）の高値＝直近の高値を買いポイントにしている。その日までの足だけで決める（後から変わらない）。

- 左の高値 H：上場来の高値。次の高値更新まで LMIN 本以上たつと、そこからがベース
- 深さ：(H − ベースの安値) ÷ H。DMAX を超えたら「崩れ」（そのベースは終わり。後の値動きは見ない）
- 買いポイント：取っ手があればその高値、なければ H
    取っ手＝ベースの安値のあとの戻り高値で、①ベースの上半分にある ②つけてから3本以上たつ ③そのあとの下げもベースの上半分で止まっている
- 上抜け：終値が買いポイントを超えた最初の日
- 上場から AGE 本（約1年）を過ぎたら見ない
"""
from __future__ import annotations

import numpy as np

LMIN, DMAX, AGE, HMIN = 7, 0.50, 250, 3


def base(o, h, lo, c, v, lmin=LMIN, dmax=DMAX, age=AGE, handle=True):
    """足の配列（上場日から）→ (今の状態の辞書, 上抜けの辞書 or None)。上抜けたら、その日で終わり"""
    n = min(len(c), age)
    if n < 2:
        return {"s": "new", "n": len(c)}, None
    p, H = 0, h[0]
    st = {"s": "new", "n": len(c)}
    for t in range(1, n):
        L = t - p
        if L >= lmin:
            seg = lo[p + 1:t]                       # 前の日までのベース
            q = p + 1 + int(np.argmin(seg))
            low = lo[q]
            dep = 1 - low / H
            pv, kind = H, "h"
            mid = low + (H - low) / 2
            if handle and t - 1 > q:
                u = q + 1 + int(np.argmax(h[q + 1:t]))
                if h[u] < H and h[u] >= mid and t - u >= HMIN and lo[u:t].min() >= mid:
                    pv, kind = h[u], "k"
            if dep > dmax:
                return {"s": "broken", "n": len(c), "d": dep, "p": p, "hi": H}, None
            if c[t] > pv:
                va = np.mean(v[max(0, t - 20):t]) if t else 0
                return {"s": "out"}, {"t": t, "pv": pv, "k": kind, "len": L, "d": dep, "hi": H, "low": low, "p": p, "vr": v[t] / va if va > 0 else np.nan}
            if h[t] > H:                            # 場中だけ高値を超えて押し戻された：左の高値だけ引き上げる（ベースは続く）
                H = h[t]
            st = None
        elif h[t] > H:
            p, H = t, h[t]
    t = n                                            # 次の日にどうなれば上抜けか（今日までの足で決める）
    if len(c) >= age:
        return {"s": "old", "n": len(c)}, None
    L = t - p
    if L < lmin:
        return {"s": "new", "n": len(c), "hi": H, "len": L}, None
    q = p + 1 + int(np.argmin(lo[p + 1:t]))
    low, pv, kind = lo[q], H, "h"
    mid = low + (H - low) / 2
    if handle and t - 1 > q:
        u = q + 1 + int(np.argmax(h[q + 1:t]))
        if h[u] < H and h[u] >= mid and t - u >= HMIN and lo[u:t].min() >= mid:
            pv, kind = h[u], "k"
    if 1 - low / H > dmax:
        return {"s": "broken", "n": len(c), "d": 1 - low / H, "p": p, "hi": H}, None
    return {"s": "base", "n": len(c), "pv": pv, "k": kind, "len": L, "d": 1 - low / H, "hi": H, "low": low, "p": p, "gap": pv / c[t - 1] - 1}, None
