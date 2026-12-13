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
import pandas as pd  # noqa: E402
from run import DOCS, calendar, last_session  # noqa: E402

# v127：「確定前に作ったデータ」を作り直すための段階（引けからの分）。2026-12 の計測（research/ready）より：
#   日本株：引け+20分ですべて確定（4日とも）→ 段階は1つ
#   米国株：価格は引け+20分、TradingView の出来高は引け+約2時間で確定、Yahoo の出来高の遅れも引け+7時間で解消
# 今の段階がデータを作ったときの段階より進んでいれば、もう一度計算する（夏時間でも引けからの時間で見る）。
STAGES = {"jp": [20], "us": [20, 120, 420]}


def stage(mkt: str, day: pd.Timestamp, t: pd.Timestamp) -> int:
    sch = calendar(mkt).schedule(start_date=day.date(), end_date=day.date())
    if not len(sch):
        return len(STAGES[mkt])
    close = sch["market_close"].iloc[0]
    return sum(1 for m in STAGES[mkt] if t >= close + pd.Timedelta(minutes=m))


def need(mkt: str) -> bool:
    try:
        with open(os.path.join(DOCS, f"{mkt}.json"), encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return True
    have = d.get("date") or ""
    last = last_session(mkt)
    if str(last.date()) > have:
        return True
    if str(last.date()) < have or not d.get("built"):
        return False
    now = pd.Timestamp.now(tz="UTC")
    return stage(mkt, last, now) > stage(mkt, last, pd.Timestamp(d["built"]))


if __name__ == "__main__":
    print(" ".join(m for m in ("jp", "us") if need(m)))
