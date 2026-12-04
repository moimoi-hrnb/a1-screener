"""TradingView から日足の履歴が取れるか試す（TOPIX・恐怖指数の材料）。"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import tvhist  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "research", "probe_topix.txt")
lines = []
for s in ["TSE:TOPIX", "TVC:VIX", "SP:SPX", "INDEX:HIGN", "INDEX:LOWN", "USI:UVOL", "USI:DVOL", "USI:PCC",
          "FRED:BAMLH0A0HYM2", "AMEX:AGG"]:
    try:
        df = tvhist.history(s, 2500)
        lines.append(f"OK {s} n={len(df)} {df.index[0].date()}..{df.index[-1].date()} last={df.iloc[-1].to_dict()}")
    except Exception as e:  # noqa: BLE001
        lines.append(f"NG {s} {e!r}"[:300])
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
