"""相場全体の急落：日経平均の終値が25日線から −10% 以下（research/crash_eval.md）。
条件を満たした翌朝に日経平均連動の ETF を買い、60営業日を目安に持つ。20営業日以内に続いたものは1回と数える。
サイト（run.py）と検証（research_asa.py）で同じ式を使う（ここ1か所だけ）
"""
from __future__ import annotations

import pandas as pd

TH, HOLD, GAP = -10.0, 60, 20


def dev(c: pd.Series) -> pd.Series:
    return (c / c.rolling(25).mean() - 1) * 100


def events(c: pd.Series) -> list:
    """条件を満たした日の番号（前の「1回」の最初の日から20営業日以内は数えない）"""
    o = []
    for i in (dev(c) <= TH).to_numpy().nonzero()[0]:
        if not o or i - o[-1] > GAP:
            o.append(int(i))
    return o


def today(d: pd.DataFrame) -> dict | None:
    """サイトのカード用。d25 今の離れ、hit 今日条件を満たしたか、last 前の回（満たした日・翌朝の寄り付きから今まで%・何営業日目か）"""
    d = d[d["close"].notna()]
    if len(d) < 30:
        return None
    c = d["close"].astype(float)
    v = float(dev(c).iloc[-1])
    m = float(c.iloc[-24:].sum())
    # 明日の終値がいくら以下なら条件を満たすか：x <= .9*(m+x)/25
    k = 1 + TH / 100
    out = {"date": str(d.index[-1].date()), "close": round(float(c.iloc[-1]), 2), "d25": round(v, 2), "hit": bool(v <= TH), "need": round(k * m / (25 - k), 2)}
    e = events(c)
    if e:
        i = e[-1]
        n = len(c) - 1 - i
        out["last"] = {"d": str(d.index[i].date()), "n": n, "r": round((float(c.iloc[-1]) / float(d["open"].iloc[i + 1]) - 1) * 100, 1) if n else None}
    return out
