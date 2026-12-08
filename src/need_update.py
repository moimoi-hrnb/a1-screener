"""定期実行で「更新が必要な市場」だけを出す（v86）。

GitHub の定期実行は数時間遅れたり、飛ばされたりすることがある（2026-12 の記録：16:45 の日本株が翌朝 6:01 に、
7:30 の米国株は実行されず）。そこで定期実行を1日に何回か置き、毎回「引けた最後の取引日」と
サイトのデータの日付を比べて、新しい取引日がある市場だけを計算する。すでに最新なら何もしない。
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import DOCS, last_session  # noqa: E402


def need(mkt: str) -> bool:
    try:
        with open(os.path.join(DOCS, f"{mkt}.json"), encoding="utf-8") as f:
            have = json.load(f).get("date") or ""
    except Exception:
        return True
    return str(last_session(mkt).date()) > have


if __name__ == "__main__":
    print(" ".join(m for m in ("jp", "us") if need(m)))
