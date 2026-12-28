"""信用の平均建値の推定（JPX が銘柄別の金額を公表する 2026-09-25 申込分より前の期間のため）。

銘柄別の「金額」は、JPX・J-Quants・有料の公式データのどれにも 2026-09-25 より前は無い（research/margin/cost_probe.md）。残高（株数）は一般・制度の別で10年分ある。
建玉を「いつ・いくらで建てたか」の層に分けて追う：
・各層は、出来高が多いほど・建てて間もないほど早く抜ける。含み益か含み損かでも抜ける速さが変わる（w）。制度信用は6か月で必ず抜ける
・残高に足りない分が、その間の出来高加重の値段（×(1+b)）で新しく建つ
決め方（k・g・tau・w・b）は、一般・制度 × 売り・買いの4つ別々に、2026年9〜10月の実際の金額に合わせ、11〜12月で確かめる（research_cost3.py）
"""
from __future__ import annotations

import numpy as np

A = 110   # 層の数（それより古い層は1つにまとめる）


def step_days(dates):
    d = np.diff(np.array([x.value for x in dates]) / 864e11, prepend=np.nan)
    d[0] = 7
    return d


def cohort(B, vol, p, dates, k, g, tau, w, b, std=False):
    """B：残高（日×銘柄、今の株数）、vol：前の申込日からの出来高、p：その間の出来高加重の値段。返り値：平均建値"""
    B = np.nan_to_num(np.asarray(B, "float32"))
    p = np.asarray(p, "float32")
    dt = step_days(dates)
    T, J = B.shape
    q, c, age = np.zeros((A, J), "float32"), np.zeros((A, J), "float32"), np.zeros(A, "float32")
    out = np.full((T, J), np.nan, "float32")
    q[0], c[0] = B[0], np.nan_to_num(p[0])
    prev = B[0]
    with np.errstate(all="ignore"):
        for t in range(1, T):
            days = dt[t] * 5 / 7
            turn = np.where(prev > 0, vol[t] / days * 5 / np.maximum(prev, 1), 0).astype("float32")   # 1週あたりの出来高÷残高
            h = k * np.minimum(turn, 1e5) ** g * days / 5
            pt = np.where(np.isfinite(p[t]) & (p[t] > 0), p[t], 0).astype("float32")
            f = (1 / (1 + age / tau))[:, None] * h
            if w:
                f = f * np.exp(w * np.clip(np.where(c > 0, pt / np.maximum(c, 1e-6) - 1, 0), -.4, .4))
            q *= np.exp(-f)
            age += dt[t]
            if std:
                q[age > 184] = 0
            r = q.sum(0)
            q *= np.where(r > B[t], B[t] / np.maximum(r, 1e-6), 1)
            new = np.maximum(B[t] - np.minimum(r, B[t]), 0)
            o = q[-2] + q[-1]   # 一番古い2つをまとめる
            c[-1] = np.where(o > 0, (q[-2] * c[-2] + q[-1] * c[-1]) / np.maximum(o, 1e-6), 0)
            q[-1] = o
            age[-1] = age[-2]
            q[1:-1], c[1:-1], age[1:-1] = q[:-2].copy(), c[:-2].copy(), age[:-2].copy()
            q[0], c[0], age[0] = new, pt * (1 + b), dt[t] / 2
            out[t] = np.where(B[t] > 0, (q * c).sum(0) / np.maximum(q.sum(0), 1e-6), np.nan)
            prev = B[t]
    out[out <= 0] = np.nan
    return out
