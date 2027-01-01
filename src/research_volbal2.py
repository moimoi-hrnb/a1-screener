"""B24 の背景（買い優勢・売り優勢・買いの過熱）の条件を決める検証。

research_volbal.py の続き。そこで合格したのは「大きい出来高が買いに偏りすぎた銘柄（その日の上位10%）は弱い」だけ。
チャートでは全銘柄の順位が使えないので、1銘柄だけで決まる条件に直しても同じかを確かめる。計算の前に固定：
- 買いの日＝青（買いのポケットピボット）か、50日平均の1.5倍以上で上げた日。売りの日＝紫か、1.5倍以上で下げた日
- 偏り＝直近20日の（買いの日−売りの日）。+3・+4・+5 以上を買い優勢、−3・−4・−5 以下を売り優勢の候補とする
- 過熱＝直近50日の、平均を超えた分の出来高（平均の何倍か）を、上げた日は足し、下げた日は引いた合計が T 以上（T＝10・15・20・30）
- T は 2001〜15年で当てはまる割合がいちばん10%に近いものを使う（成績では選ばない）
- 対象・買い方・差・合格の決め方は research_volbal.py と同じ
出力：research/volbal2_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volbal as R  # noqa: E402

KS, TS = (3, 4, 5), (10, 15, 20, 30)
_feats = R.feats


def parts(c, v):
    """→ (偏り20日, 超過出来高50日, 買いの日, 売りの日)。B24 と同じ式"""
    a = v.rolling(50).mean()
    pp, sp, up, dn = R.pocket(c, v)
    b, s = pp | (up & (v / a >= 1.5)), sp | (dn & (v / a >= 1.5))
    ex = ((v - a).clip(lower=0) * (up.astype(int) - dn.astype(int)) / a).rolling(50).sum()
    return (b.astype(int) - s.astype(int)).rolling(20).sum(), ex, b, s


def feats(d, is_jp):
    f = _feats(d, is_jp)
    if f is None:
        return None
    f = f[[k for k in f.columns if k in ("el", "p20", "p60") or k.startswith("s_") or k in [f"f{h}" for h in R.HZ]]].copy()
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    n, ex, _, _ = parts(d["close"].astype(float), d["volume"].astype(float))
    for k in KS:
        f[f"買い優勢 +{k}以上"], f[f"売り優勢 −{k}以下"] = n >= k, n <= -k
    for t in TS:
        f[f"過熱 T{t}"] = ex >= t
        for k in KS:
            f[f"買い優勢 +{k}以上（過熱 T{t} を除く）"] = (n >= k) & (ex < t)
    return f


def main():
    import run as RUN
    R.feats, R.RANK = feats, {}
    L = ["# B24 の背景の条件（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(R.ROOT, "data", f"universe_{m}.csv"), dtype=str)
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        px = RUN.download(tk, period="max")
        D = R.frame(px, m == "jp")
        px = None
        name = "日本株" if m == "jp" else "米国株"
        old = D["y"] <= 2015
        L += [f"## {name}・過熱の T ごとの割合", "", "| T | 2001–15 | 2016–26 | 2023–26 |", "|---|---|---|---|"]
        L += [f"| {t} | {D.loc[old, f'過熱 T{t}'].mean() * 100:.1f}% | {D.loc[~old, f'過熱 T{t}'].mean() * 100:.1f}% | {D.loc[D['y'] >= 2023, f'過熱 T{t}'].mean() * 100:.1f}% |" for t in TS] + [""]
        r, _ = R.report(D, name)
        L += r
        D = None
        open(os.path.join(R.ROOT, "research", "volbal2_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
