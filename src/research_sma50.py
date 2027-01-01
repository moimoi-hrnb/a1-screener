"""TradingView の ATR Display（B3）の50日線を、上向き・下向きで塗り分けるときの決め方。決め方は計算の前に固定：

- 上向き＝50日線が N 営業日前より上、下向き＝下（同じなら前の色のまま）。N は 1・3・5・10・20
- 選び方：①成績（上向き − 下向き）が N で大きく違わなければ、②色がすぐ戻る回数（5営業日以内に逆の色へ戻る割合）が1割以下になる、いちばん小さい N（＝いちばん早く変わる）を使う
- 対象・買い方・差・合格は research_volbal.py と同じ（2001–15年で |t|≥3、2016–26年で |t|≥3、向きが全部同じ）。日本株と米国株
出力：research/sma50_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volbal as R  # noqa: E402

_feats = R.feats
NS, RUNS = (1, 3, 5, 10, 20), {}


def feats(d, is_jp):
    f = _feats(d, is_jp)
    if f is None:
        return None
    f = f[[k for k in f.columns if k in ("el", "p20", "p60") or k.startswith("s_") or k in [f"f{h}" for h in R.HZ]]].copy()
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    c = d["close"].astype(float)
    m = c.rolling(50).mean()
    for n in NS:
        q = np.sign(m - m.shift(n)).replace(0, np.nan).ffill()
        f[f"{n}日前より上向き"], f[f"{n}日前より下向き"] = q > 0, q < 0
        v = q.dropna().to_numpy()
        e = np.flatnonzero(np.diff(v)) + 1
        r = np.diff(e)
        a = RUNS.setdefault(n, [0, 0, 0, 0])
        a[0] += len(v); a[1] += len(e); a[2] += len(r); a[3] += int((r <= 5).sum())  # noqa: E702
    return f


def main():
    import run as RUN
    R.feats, R.RANK = feats, {}
    L = ["# 50日線の向きの決め方（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(R.ROOT, "data", f"universe_{m}.csv"), dtype=str)
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        RUNS.clear()
        px = RUN.download(tk, period="max")
        D = R.frame(px, m == "jp")
        px = None
        r, _ = R.report(D, "日本株" if m == "jp" else "米国株")
        L += r
        L += ["", "### 色の変わり方", "", "| 比べる日 | 1年（250日）に色が変わる回数 | 5営業日以内に逆の色へ戻る割合 |", "|---|---|---|"]
        L += [f"| {n}日前 | {a[1] / a[0] * 250:.1f} | {a[3] / max(a[2], 1) * 100:.0f}% |" for n, a in RUNS.items()] + [""]
        D = None
        open(os.path.join(R.ROOT, "research", "sma50_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
