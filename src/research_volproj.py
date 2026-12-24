"""場中の出来高から、引けの出来高を見込む方法の比べ方（TradingView「B24_Simple Volume Plus」の根拠）。

  比例   ＝今の出来高 ÷ 経過した時間の割合（昼休みも時間に数える。4本目「Smart Volume」の方法）
  比例休 ＝同じ。昼休みは時間に数えない
  過去20日＝今の出来高 ÷ その銘柄の過去20日の「この時刻までに出た割合」の中央値（B24 の方法）
30分足（Yahoo、直近60日）。売買代金の多い日本300銘柄・米国300銘柄。誤差＝|見込み ÷ 実際の1日の合計 − 1| の中央値
注意：Yahoo の30分足は寄り・引けの板寄せの分が入らないことがあり、1日の合計は30分足の合計で測っている。短い期間（約2か月）だけの確かめ
出力：research/volproj_summary.md
"""
import json
import os

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def top(m, n=300):
    r = json.load(open(os.path.join(ROOT, "docs", "data", f"{m}.json")))["rows"]
    r = sorted(r, key=lambda x: -(x.get("tv") or 0))[:n]
    return [f"{x['code']}.T" if m == "jp" else str(x["code"]).replace(".", "-") for x in r]


def test(m, tz, op, cl, lunch):
    tk, res = top(m), []
    for a in range(0, len(tk), 50):
        d = yf.download(tk[a:a + 50], period="60d", interval="30m", group_by="ticker", progress=False, threads=True, auto_adjust=False)
        for t in tk[a:a + 50]:
            if t not in d.columns.get_level_values(0):
                continue
            v = d[t]["Volume"].dropna()
            v.index = v.index.tz_convert(tz)
            g = pd.DataFrame({"d": v.index.date, "m": v.index.hour * 60 + v.index.minute, "v": v.to_numpy()})
            p = g.pivot_table(index="d", columns="m", values="v", aggfunc="sum").fillna(0)
            p = p[[c for c in p.columns if op <= c < cl]]
            p = p[(p > 0).sum(axis=1) >= 0.8 * p.shape[1]]
            if len(p) < 30:
                continue
            cum, tot = p.cumsum(axis=1), p.sum(axis=1)
            fr = cum.div(tot, axis=0)
            md = fr.rolling(20, min_periods=20).median().shift(1)
            for c in p.columns[:-1]:
                e = c + 30
                l1 = (e - op) / (cl - op)
                lx = max(0, min(e, lunch[1]) - lunch[0]) if lunch else 0
                l2 = (e - op - lx) / (cl - op - ((lunch[1] - lunch[0]) if lunch else 0))
                for day in p.index[20:]:
                    f = fr.at[day, c]
                    if f > 0 and md.at[day, c] > 0:
                        res.append((e, abs(f / l1 - 1), abs(f / l2 - 1), abs(f / md.at[day, c] - 1)))
    return pd.DataFrame(res, columns=["e", "比例", "比例休", "過去20日"])


L = ["# 引けの出来高の見込み方の比べ方（自動生成）", "", __doc__.split("出力：")[0].strip(), ""]
for nm, m, tz, op, cl, lu in (("日本株", "jp", "Asia/Tokyo", 540, 930, (690, 750)), ("米国株", "us", "America/New_York", 570, 960, None)):
    r = test(m, tz, op, cl, lu)
    L += [f"## {nm}（{len(r):,}件）", "", "| 時刻 | 比例 | 比例（昼休みを除く） | 過去20日の割合 |", "|---|---|---|---|"]
    for e, x in r.groupby("e"):
        L.append(f"| {e // 60}:{e % 60:02d} | " + " | ".join(f"±{x[c].median() * 100:.0f}%" for c in ("比例", "比例休", "過去20日")) + " |")
    L.append("| **全部** | " + " | ".join(f"±{r[c].median() * 100:.0f}%" for c in ("比例", "比例休", "過去20日")) + " |\n")
open(os.path.join(ROOT, "research", "volproj_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
