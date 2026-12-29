"""縮み（VCS）のあとの上抜け。サイト（run.py）と検証（research_vcs.py）で同じ式を使う。

- 縮み：前の日までの10日間の VCS の最大が MX（70）以上
- 上抜け：終値が、前の日までの10日間の高値を超えた最初の日
- 上昇トレンド：200日線の上、200日線が20日前より上、1年の高値から15%以内
検証（research/vcs_eval.md）：日本株だけ、縮みのない上抜けより良かった。米国株は差が無い。VCS が下がっただけ（抜けていない）では良くならない。
"""
from __future__ import annotations

import pandas as pd

MX = 70


def parts(d: pd.DataFrame):
    """→ (上抜け, 上昇トレンド, 売買代金の20日平均)。d は出来高のある日だけ"""
    h, c, v = (d[k].astype(float) for k in ("high", "close", "volume"))
    H = h.shift(1).rolling(10).max()
    m200 = c.rolling(200).mean()
    return (c > H) & ~(c.shift(1) > H.shift(1)), (c > m200) & (m200 > m200.shift(20)) & (c >= h.rolling(250).max() * .85), (c * v).rolling(20).mean()


def ago(df: pd.DataFrame, vcs, tvmin: float, days: int = 6):
    """直近の「縮みのあとの上抜け」は何日前か（0＝最後の足）と、その前の VCS の最大。days 本より前なら None"""
    d = df[df["volume"] > 0]
    if len(d) < 271:
        return None
    vc = pd.Series(vcs(d), index=d.index)
    bo, up, tv = parts(d)
    mx = vc.shift(1).rolling(10).max()
    e = (bo & up & (mx >= MX) & (tv >= tvmin)).iloc[-days:].to_numpy()
    if not e.any():
        return None
    k = max(i for i, x in enumerate(e) if x)
    return len(e) - 1 - k, round(float(mx.iloc[len(d) - len(e) + k]))
