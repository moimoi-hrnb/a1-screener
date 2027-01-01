"""TradingView の Decision Header（B27）に付けるトレンドの札の成績。札の決め方は計算の前に固定（日足。5つで漏れも重なりも無い）：

- 上昇トレンド：終値が200日線の上・200日線が20日前より上・1年（250日）の高値から15%以内（src/vcsb.py・TradingView の VCS と RSI の札と同じ）
- 調整中：200日線の上・200日線が上向きだが、1年の高値から15%を超えて下げている
- 200日線割れ：200日線は上向きのまま、終値が200日線の下
- 戻り：200日線は下向き（横ばいを含む）のまま、終値が200日線の上
- 下降トレンド：終値が200日線の下・200日線が下向き（横ばいを含む）
- それぞれ、今日入った日と、続いて20日以内・21日目以降も見る。上場から250日未満は除く
- 対象・買い方・差・合格は research_volbal.py と同じ（2001–15年で |t|≥3、2016–26年で |t|≥3、向きが全部同じ）。日本株と米国株
出力：research/trend_state_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volbal as R  # noqa: E402

_feats = R.feats


def feats(d, is_jp):
    f = _feats(d, is_jp)
    if f is None:
        return None
    f = f[[k for k in f.columns if k in ("el", "p20", "p60") or k.startswith("s_") or k in [f"f{h}" for h in R.HZ]]].copy()
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    c = d["close"].astype(float)
    h = d["high"].astype(float)
    m = c.rolling(200).mean()
    hi = h.rolling(250).max()
    ok = hi.notna()
    a, u = c > m, m > m.shift(20)
    near = c >= hi * .85
    i = pd.Series(np.arange(len(d), dtype=float), index=d.index)
    for n, q in (("上昇トレンド", a & u & near), ("調整中", a & u & ~near), ("200日線割れ", ~a & u), ("戻り", a & ~u), ("下降トレンド", ~a & ~u)):
        q = q & ok
        f[n] = q
        k = i - i.where(~q).ffill().fillna(-1)
        f[f"{n}：今日入った"], f[f"{n}：20日以内"], f[f"{n}：21日目以降"] = q & (k == 1), q & (k <= 20), q & (k > 20)
    return f


def main():
    import run as RUN
    R.feats, R.RANK = feats, {}
    L = ["# トレンドの札の成績（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(R.ROOT, "data", f"universe_{m}.csv"), dtype=str)
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        px = RUN.download(tk, period="max")
        D = R.frame(px, m == "jp")
        px = None
        r, _ = R.report(D, "日本株" if m == "jp" else "米国株")
        L += r
        D = None
        open(os.path.join(R.ROOT, "research", "trend_state_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
