"""サイトの「月足パラ」の列（6年分の日足から作った月足）が、上場来の月足（★と同じ）とどれくらい一致するか。"""
import json
import os
import random
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import a1calc as A  # noqa: E402
import run as R  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "research", "verify_mp.txt")


def main() -> None:
    random.seed(0)
    lines = []
    for mkt, n in (("jp", 300), ("us", 150)):
        rows = json.load(open(os.path.join(ROOT, "docs", "data", f"{mkt}.json"), encoding="utf-8"))["rows"]
        codes = random.sample([r["code"] for r in rows], min(n, len(rows)))
        tk = [R.yahoo_ticker(mkt, c) for c in codes]
        daily = R.download(tk)
        mons = R.download(tk, period="max", interval="1mo")
        last_day = max(d.index[-1] for d in daily.values())
        _, nxt = R.finished_and_next(mkt, last_day)
        stat = {k: [0, 0, 0] for k in "ABC"}  # 一致（状態と月数）・状態だけ一致・比べた数
        bad = []
        for t in tk:
            d, m = daily.get(t), mons.get(t)
            if d is None or m is None or d.index[-1] != last_day:
                continue
            short = A.month_states(d, nxt)
            full = R.star_flag(d, m, last_day, nxt)
            if not short or not full:
                continue
            for k in "ABC":
                a, b = short[k], full[k + "n"]
                stat[k][2] += 1
                stat[k][0] += int(a == b or (a > 3 and b > 3))  # 4か月目以降は「上」でひとまとめに出す
                stat[k][1] += int((a > 0) == (b > 0))
                if k == "A" and (a > 0) != (b > 0) and len(bad) < 10:
                    bad.append((t, a, b, len(m)))
        for k, (ok, st, nn) in stat.items():
            lines.append(f"{mkt} {k}: 月数まで一致 {ok}/{nn} ({ok / max(nn, 1):.1%})  上・下が一致 {st}/{nn} ({st / max(nn, 1):.1%})")
        lines.append(f"{mkt} A の上・下が違う例: {bad}")
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
