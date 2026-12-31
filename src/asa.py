"""朝の型：朝の売買でよく使われる5つの考え方を、引けの後の数字だけで選ぶ形に直したもの。
本来は当日の朝の気配と材料を見て選ぶので、ここで選べるのは「翌朝に見る候補」まで。サイト（run.py）と検証（research_asa.py）で同じ式を使う（ここ1か所だけ）。
数字は成績を見る前に決めた（切りのよい値）。
- A 連想：業種（33分類）の今日の上げ（中央値）が全業種の上位3つで +1.5% 以上。その銘柄は上げているが業種より小さく、25日線から +12% 未満。売買代金10億円以上
- B 方向待ち：売買代金100億円以上で、今日の値動きが ±3% 以上
- C 節目：25日線から −25%〜−35%。売買代金1億円以上
- D 投げ：今日 −10% 以下で、終値が3か月（63日）の最安値から3%以内。売買代金1億円以上
- E 連れ安：TOPIX が −1.5% 以下の日に、時価総額1兆円以上で、指数と同じかそれより下げた銘柄
売買代金はその日の値。表（日×銘柄）でも、1日分（銘柄の列）でも同じ式で動く
"""
from __future__ import annotations

KEYS = "ABCDE"


def types(up, d25, tv, mcap, lo63, sec, rank, ix) -> dict:
    """up 前日比%、d25 25日線からの離れ%、tv 売買代金（億円）、mcap 時価総額（億円）、lo63 終値÷63日の最安の終値、
    sec 業種の前日比の中央値%、rank 業種の順位（1＝いちばん上）、ix 指数の前日比%（up と同じ形） → 型ごとの True/False"""
    return {
        "A": (rank <= 3) & (sec >= 1.5) & (up > 0) & (up < sec) & (d25 < 12) & (tv >= 10),
        "B": (tv >= 100) & ((up >= 3) | (up <= -3)),
        "C": (d25 <= -25) & (d25 >= -35) & (tv >= 1),
        "D": (up <= -10) & (lo63 <= 1.03) & (tv >= 1),
        "E": (ix <= -1.5) & (mcap >= 10000) & (up <= ix),
    }


def tag(rows: list, ix: float | None) -> int:
    """サイトの行（up・d25・tv・mcap・lo63・sector）に、合った型を asa（例 "AB"）で付ける。業種の中央値と順位は渡した行から作る"""
    import pandas as pd
    d = pd.DataFrame({k: [r.get(k) for r in rows] for k in ("up", "d25", "tv", "mcap", "lo63")}).astype("float64")
    s = pd.Series([r.get("sector") or None for r in rows], index=d.index)
    g = d["up"].groupby(s).median()
    t = types(d["up"], d["d25"], d["tv"], d["mcap"], d["lo63"], s.map(g).astype("float64"), s.map(g.rank(ascending=False, method="min")).astype("float64"),
              float("nan") if ix is None else float(ix))
    n = 0
    for i, r in enumerate(rows):
        r.pop("asa", None)
        k = "".join(c for c in KEYS if bool(t[c].iloc[i]))
        if k:
            r["asa"] = k
            n += 1
    return n
