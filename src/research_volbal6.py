"""「買われすぎ」（紫）の区切りは、銘柄の大きさで変えるべきか（日本株）。

いまの条件（売買代金で数えた50日の偏りが30以上、20日平均3億円以上）は、大型株ではほとんど付かない。大型株ほど売買代金が急に膨らみにくいため。
計算の前に固定：
- 大きさ：売買代金の20日平均が 3〜10億・10〜50億・50〜200億・200億円以上
- 区切り：大きさごとに 6・8・10・12・15・20・25・30 以上と、帯（8〜12・12〜15・15〜20・20〜30）
- 付く割合をそろえた区切り：3〜10億円の30以上と同じ割合になる値を、大きさごとに 2001–15年だけで決める（成績では選ばない）。その値での成績
- 採用のしかた：大きさごとに、区切り以上の全部と、区切りのすぐ上の帯の両方が弱い、いちばんゆるい値。
  「弱い」＝60営業日後のそろえた差が、2001–15年・2016–26年とも t≤−2、2016–20年・2021–26年ともマイナス。無ければ、その大きさでは30のまま
- 対象・買い方・差・期間は research_volbal.py と同じ
出力：research/volbal6_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volbal as R  # noqa: E402
import research_volbal5 as F  # noqa: E402

_feats = F._feats
SZ = (("3〜10億円", 3, 10), ("10〜50億円", 10, 50), ("50〜200億円", 50, 200), ("200億円以上", 200, 1e9))
TS = (6, 8, 10, 12, 15, 20, 25, 30)
BD = ((6, 8), (8, 10), (10, 12), (12, 15), (15, 20), (20, 25), (25, 30))


def feats(d, is_jp):
    f = _feats(d, is_jp)
    if f is None:
        return None
    f = f[[k for k in f.columns if k in ("el", "p20", "p60") or k.startswith("s_") or k in [f"f{h}" for h in R.HZ]]].copy()
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    f["e"], _, f["tv"] = F.turn(d)
    f["el"] &= f["tv"] >= 3
    return f


def main():
    import run as RUN
    R.feats, R.RANK = feats, {}
    uni = pd.read_csv(os.path.join(R.ROOT, "data", "universe_jp.csv"), dtype=str)
    D = R.frame(RUN.download([f"{c}.T" for c in uni["code"]], period="max"), True)
    L = ["# 買われすぎの区切りと銘柄の大きさ（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    e, tv, old = D.pop("e"), D.pop("tv"), D["y"] <= 2015
    s0 = (tv >= 3) & (tv < 10)
    p = (e[s0 & old] >= 30).mean()
    L += ["| 大きさ | 銘柄日 | 30以上の割合 | 割合をそろえた区切り（2001–15年） | その区切りの割合（2016–26年） |", "|---|---|---|---|---|"]
    for n, a, b in SZ:
        s = (tv >= a) & (tv < b)
        t = float(np.nanquantile(e[s & old], 1 - p))
        D[f"{n} そろえた区切り"] = s & (e >= t)
        L.append(f"| {n} | {int(s.sum()):,} | {(e[s] >= 30).mean() * 100:.2f}% | {t:.1f} | {(e[s & ~old] >= t).mean() * 100:.2f}% |")
        for k in TS:
            D[f"{n} {k}以上"] = s & (e >= k)
        for lo, hi in BD:
            D[f"{n} 帯{lo}〜{hi}"] = s & (e >= lo) & (e < hi)
    L.append("")
    r, _ = R.report(D, "日本株（売買代金3億円以上）")
    open(os.path.join(R.ROOT, "research", "volbal6_eval.md"), "w", encoding="utf-8").write("\n".join(L + r) + "\n")
    print("\n".join(L + r))


if __name__ == "__main__":
    main()
