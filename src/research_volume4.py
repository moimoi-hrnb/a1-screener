"""出来高の合図の検証・その4：その3で残った3つの形を、さらに分けた確かめ。比べ方と基準は、その3（src/research_volume3.py）と同じ。

  高値で引けなかった急増から、値幅が0の日（ストップ高などの張り付き。高値＝安値）を分ける
  下げの急増を、安値近くで引けた日とそうでない日に分ける
  極端に少ない日を、直前50日に3倍以上の急増があったものと、無かったものに分ける
  ▼ ＝TradingView「B24_Simple Volume Plus」の▼の定義（張り付きを除いた「高値で引けなかった急増」か「下げの急増」）
出力：research/volume4_summary.md
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volume3 as R3  # noqa: E402
from research_margin4 import dl_all  # noqa: E402


def sigs(C, O, H, L, V):
    r = V / V.rolling(50, min_periods=30).mean()
    P = C.shift(1)
    up, dn, sg = C > P, C < P, r >= 3
    rg = H > L
    cr = (C - L) / (H - L).where(rg)
    was = sg.astype("int8").shift(1, fill_value=0).rolling(50, min_periods=1).sum() >= 1
    dry = r <= 0.2
    a = up & sg & rg & (cr < 0.65)
    S = {"上げの急増・高値で引けず（張り付きを除く）": a, "└ 値幅の下半分で引けた": up & sg & rg & (cr < 0.5), "└ 下半分ではない（50〜65%）": up & sg & rg & (cr >= 0.5) & (cr < 0.65),
         "上げの急増・張り付き（高値＝安値）": up & sg & ~rg, "上げの急増・高値引け（張り付きも入れる）": up & sg & ~a,
         "下げの急増": dn & sg, "└ 安値近くで引けた（下35%）": dn & sg & rg & (cr <= 0.35), "└ それ以外": dn & sg & ~(rg & (cr <= 0.35)),
         "▼（B24 の定義）": a | (dn & sg),
         "極端に少ない": dry, "└ 直前50日に急増あり": dry & was, "└ 直前50日に急増なし": dry & ~was}
    t = (C > C.rolling(50, min_periods=40).mean()) & (C > C.rolling(200, min_periods=150).mean())
    return S, t


def main():
    R3.sigs = sigs
    Lm = ["# 出来高の合図の検証・その4（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    uni = pd.read_csv(os.path.join(R3.ROOT, "data", "universe_jp.csv"), dtype=str)
    Lm += R3.run(dl_all(sorted({f"{c}.T" for c in uni["code"]})), 1e8, "日本株")
    us = pd.read_csv(os.path.join(R3.ROOT, "data", "universe_us.csv"), dtype=str)
    Lm += R3.run(dl_all(sorted({c.replace(".", "-") for c in us["code"].dropna()})), 5e6, "米国株")
    open(os.path.join(R3.OUT, "volume4_summary.md"), "w", encoding="utf-8").write("\n".join(Lm) + "\n")
    print("\n".join(Lm))


if __name__ == "__main__":
    main()
