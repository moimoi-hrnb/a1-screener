"""B24 の背景の最終版の確認（日本株）。入れる条件そのものの成績と、A1 の合図の日に重なったとき。

volbal4 で、紫は売買代金で数えるほうが良く、売買代金の20日平均が3億円以上の銘柄で効くと分かった。計算の前に固定：
- 紫＝売買代金で数えた50日の偏りが T 以上、かつ売買代金の20日平均が3億円以上
- T は30を基本にする。30〜35の帯が 2016年から弱くない（60営業日後のそろえた差が t＞−2）なら35にする
- 緑＝買いの日−売りの日が5日以上、赤＝−5日以下。画面の棒（出来高か売買代金）で数える。売買代金の偏りが15以上なら緑にしない。紫が先
- A1 の合図：research/rank_trades.json（2008年〜、翌朝の寄りで買い、A1 の手順で決済、費用込み）。見送るべき＝全期間・前半・後半とも t≤−2、3期間ともマイナス
出力：research/volbal5_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_hot_a1 as H  # noqa: E402
import research_volbal as R  # noqa: E402
import research_volbal2 as Q  # noqa: E402

_feats = R.feats


def turn(d):
    """→ (売買代金の偏り50日, 買い−売り20日（売買代金）, 売買代金の20日平均・億円)"""
    h, lo, c, v = (d[k].astype(float) for k in ("high", "low", "close", "volume"))
    n, ex, _, _ = Q.parts(c, (h + lo + c) / 3 * v)
    return ex, n, (c * v).rolling(20).mean() / 1e8


def feats(d, is_jp):
    f = _feats(d, is_jp)
    if f is None:
        return None
    f = f[[k for k in f.columns if k in ("el", "p20", "p60") or k.startswith("s_") or k in [f"f{h}" for h in R.HZ]]].copy()
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    e, nt, tv = turn(d)
    nv = Q.parts(d["close"].astype(float), d["volume"].astype(float))[0]
    big = tv >= 3
    for t in (20, 25, 30, 35, 40):
        f[f"紫 {t}以上・3億円以上"] = big & (e >= t)
    f["帯 15〜20・3億円以上"], f["帯 20〜25・3億円以上"] = big & (e >= 15) & (e < 20), big & (e >= 20) & (e < 25)
    f["帯 25〜30・3億円以上"], f["帯 30〜35・3億円以上"] = big & (e >= 25) & (e < 30), big & (e >= 30) & (e < 35)
    f["紫 30以上・10億円以上"] = (tv >= 10) & (e >= 30)
    P = f["紫 30以上・3億円以上"]
    for n, x in (("出来高", nv), ("売買代金", nt)):
        f[f"緑（棒＝{n}）"], f[f"赤（棒＝{n}）"] = (x >= 5) & (e < 15), (x <= -5) & ~P
    return f


def main():
    import run as RUN
    R.feats, R.RANK = feats, {}
    uni = pd.read_csv(os.path.join(R.ROOT, "data", "universe_jp.csv"), dtype=str)
    sg = pd.DataFrame(json.load(open(os.path.join(R.ROOT, "research", "rank_trades.json"), encoding="utf-8"))["jp"])
    sg = sg[sg["date"] >= "2008-01-01"].drop_duplicates(["tic", "date"])
    base = [f"{c}.T" for c in uni["code"]]
    px = RUN.download(sorted(set(base) | set(sg["tic"])), period="max")
    D = R.frame({t: px[t] for t in base if t in px}, True)
    k, P = "x60", D["紫 30以上・3億円以上"]
    L = ["# B24 の背景の最終版の確認（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), "", "年ごと（紫、60営業日後、全体との差）：" + "、".join(f"{y} {g[k].mean():+.1f}（{len(g):,}日）" for y, g in D[P & D[k].notna()].groupby("y")), ""]
    r, _ = R.report(D, "日本株")
    L += r
    out = []
    for t, s in sg.groupby("tic"):
        d = px.get(t)
        if d is None:
            continue
        d = d[d["volume"] > 0]
        d = d[~d.index.duplicated()]
        if len(d) < 120:
            continue
        e, n, tv = turn(d)
        c = d["close"].astype(float)
        f = pd.DataFrame({"net": n, "ex": e.where(tv >= 3, 0).where(e.notna()) / 2, "d25": c / c.rolling(25).mean() - 1, "r60": c / c.shift(60) - 1})   # report の区切り15＝30÷2
        f["ex1"] = f["ex"].shift(1)
        f.index = d.index.strftime("%Y-%m-%d")
        out.append(s.join(f, on="date"))
    L += ["", "# A1 の合図の日に紫が重なったとき（下の表の「区切り 10・20・30」は、この版では 20・40・60 の意味）", ""] + H.report(pd.concat(out, ignore_index=True))
    open(os.path.join(R.ROOT, "research", "volbal5_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
