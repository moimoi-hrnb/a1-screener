"""B24 の背景は、出来高と売買代金のどちらで数えるべきか。売買代金の大きさで条件を変えるべきか（日本株）。

計算の前に固定：
- 売買代金＝(高値+安値+終値)÷3×出来高（B24 と同じ）。青・紫、1.5倍以上の日、50日の偏りを、出来高の代わりに売買代金で数える
- 紫：出来高は30以上。売買代金は「30以上」と、「2001–15年で当てはまる割合が出来高の30以上と同じになる値」の2つ（成績では選ばない）
- 緑・赤：差5日以上・−5日以下（どちらの数え方でも、紫のときは付けない）
- 食い違うとき：出来高だけ紫・売買代金だけ紫・両方紫
- 銘柄の大きさ：売買代金の20日平均が 1〜3億・3〜10億・10〜50億・50億円以上
- 両方とも紫のときの差は同じ銘柄・同じ日なので、食い違う日の成績で優劣を決める
- 対象・買い方・差・期間・合格は research_volbal.py と同じ
出力：research/volbal4_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volbal as R  # noqa: E402
import research_volbal2 as Q  # noqa: E402

_feats = R.feats


def feats(d, is_jp):
    f = _feats(d, is_jp)
    if f is None:
        return None
    f = f[[k for k in f.columns if k in ("el", "p20", "p60") or k.startswith("s_") or k in [f"f{h}" for h in R.HZ]]].copy()
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    h, lo, c, v = (d[k].astype(float) for k in ("high", "low", "close", "volume"))
    f["nv"], f["ev"], _, _ = Q.parts(c, v)
    f["nt"], f["et"], _, _ = Q.parts(c, (h + lo + c) / 3 * v)
    f["tv"] = (c * v).rolling(20).mean() / 1e8
    return f


def flags(D):
    old = D["y"] <= 2015
    p = (D.loc[old, "ev"] >= 30).mean()
    T = float(np.nanquantile(D.loc[old, "et"], 1 - p))
    V, M30, M = D["ev"] >= 30, D["et"] >= 30, D["et"] >= T
    D["紫：出来高 30以上"], D["紫：売買代金 30以上"], D["紫：売買代金（割合をそろえた）"] = V, M30, M
    D["紫：両方"], D["紫：出来高だけ"], D["紫：売買代金だけ"] = V & M, V & ~M, M & ~V
    D["紫：どちらか"] = V | M
    for a, b in ((1, 3), (3, 10), (10, 50), (50, 1e9)):
        s = (D["tv"] >= a) & (D["tv"] < b)
        nm = f"{a}〜{b}億円" if b < 1e9 else "50億円以上"
        D[f"{nm}（くらべ：全部の日）"] = s
        D[f"紫：出来高・{nm}"], D[f"紫：売買代金・{nm}"] = V & s, M & s
        D[f"緑：出来高・{nm}"], D[f"緑：売買代金・{nm}"] = (D["nv"] >= 5) & (D["ev"] < 15) & s, (D["nt"] >= 5) & (D["et"] < T / 2) & s
        D[f"赤：出来高・{nm}"], D[f"赤：売買代金・{nm}"] = (D["nv"] <= -5) & ~V & s, (D["nt"] <= -5) & ~M & s
    D["緑：出来高"], D["緑：売買代金"] = (D["nv"] >= 5) & (D["ev"] < 15), (D["nt"] >= 5) & (D["et"] < T / 2)
    D["赤：出来高"], D["赤：売買代金"] = (D["nv"] <= -5) & ~V, (D["nt"] <= -5) & ~M
    return T, p


def main():
    import run as RUN
    R.feats, R.RANK = feats, {}
    uni = pd.read_csv(os.path.join(R.ROOT, "data", "universe_jp.csv"), dtype=str)
    D = R.frame(RUN.download([f"{c}.T" for c in uni["code"]], period="max"), True)
    T, p = flags(D)
    V, M = D["紫：出来高 30以上"], D["紫：売買代金（割合をそろえた）"]
    L = ["# 出来高と売買代金、どちらで数えるか（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), "", f"割合をそろえた売買代金の区切り：{T:.1f}（2001–15年の割合 {p * 100:.2f}%）。紫の重なり：出来高が紫の日の {(V & M).sum() / V.sum() * 100:.0f}% は売買代金でも紫、売買代金が紫の日の {(V & M).sum() / M.sum() * 100:.0f}% は出来高でも紫。買い−売りの差（20日）が同じ日 {(D['nv'] == D['nt']).mean() * 100:.0f}%", ""]
    D = D.drop(columns=["nv", "nt", "ev", "et"])
    r, _ = R.report(D, "日本株")
    open(os.path.join(R.ROOT, "research", "volbal4_eval.md"), "w", encoding="utf-8").write("\n".join(L + r) + "\n")
    print("\n".join(L + r))


if __name__ == "__main__":
    main()
