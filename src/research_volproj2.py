"""引けの出来高の見込み・その2：割合を30分足で持つ（足の途中は時間で按分）のと、5分足で持つのとの比べ方。5分ごとの時刻で誤差を測る。

Yahoo の5分足・直近60日、売買代金の多い日本300・米国300銘柄。過去20日の「この時刻までに出た割合」の中央値で割る。誤差＝|見込み÷実際−1| の中央値
あわせて、過去10日・20日・30日の平均のとり方も比べる。注意：Yahoo は板寄せの分が入らないことがあり、1日の合計は5分足の合計で測っている。約2か月だけの確かめ
出力：research/volproj2_summary.md
"""
import os

import numpy as np
import pandas as pd
import yfinance as yf

from research_volproj_top import top

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test(m, tz, op, cl):
    tk, res = top(m), []
    for a in range(0, len(tk), 50):
        d = yf.download(tk[a:a + 50], period="60d", interval="5m", group_by="ticker", progress=False, threads=True, auto_adjust=False)
        for t in tk[a:a + 50]:
            if t not in d.columns.get_level_values(0):
                continue
            v = d[t]["Volume"].dropna()
            v.index = v.index.tz_convert(tz)
            g = pd.DataFrame({"d": v.index.date, "m": v.index.hour * 60 + v.index.minute, "v": v.to_numpy()})
            p = g[(g.m >= op) & (g.m < cl)].pivot_table(index="d", columns="m", values="v", aggfunc="sum").fillna(0)
            p = p[(p > 0).sum(axis=1) >= 0.7 * p.shape[1]]
            if len(p) < 35:
                continue
            f5 = p.cumsum(axis=1).div(p.sum(axis=1), axis=0)
            ms = np.array(p.columns)
            h = (ms - op) // 30
            f30 = f5.copy()
            for b in np.unique(h):   # 30分足の途中は、時間で按分
                ix = np.nonzero(h == b)[0]
                lo = f5.iloc[:, ix[0] - 1] if ix[0] else pd.Series(0.0, index=f5.index)
                hi = f5.iloc[:, ix[-1]]
                for i in ix:
                    f30.iloc[:, i] = lo + (hi - lo) * ((ms[i] - op) % 30 + 5) / 30
            M = {"30分・20日": f30.rolling(20).median().shift(1), "5分・20日": f5.rolling(20).median().shift(1), "5分・10日": f5.rolling(10).median().shift(1), "5分・30日": f5.rolling(30).median().shift(1)}
            A = f5.iloc[30:, :-1]
            z = pd.DataFrame({k: (A / x.iloc[30:, :-1] - 1).abs().stack() for k, x in M.items()}).replace(np.inf, np.nan).dropna().reset_index()
            z.columns = ["d", "m"] + list(M)
            res.append(z.drop(columns="d"))
    return pd.concat(res)


L = ["# 引けの出来高の見込み・その2（自動生成）", "", __doc__.split("出力：")[0].strip(), ""]
for nm, m, tz, op, cl in (("日本株", "jp", "Asia/Tokyo", 540, 930), ("米国株", "us", "America/New_York", 570, 960)):
    r = test(m, tz, op, cl)
    ks = [c for c in r.columns if c != "m"]
    L += [f"## {nm}（{len(r):,}件）", "", "| 時刻 | " + " | ".join(ks) + " |", "|---|" + "---|" * len(ks)]
    pick = sorted(set(list(range(op, op + 60, 5)) + list(range(op + 60, cl, 30)) + list(range(cl - 30, cl, 5))))
    for t, x in r.groupby("m"):
        if t in pick:
            L.append(f"| {(t + 5) // 60}:{(t + 5) % 60:02d} | " + " | ".join(f"±{x[k].median() * 100:.1f}%" for k in ks) + " |")
    L.append("| **全部** | " + " | ".join(f"±{r[k].median() * 100:.1f}%" for k in ks) + " |\n")
open(os.path.join(ROOT, "research", "volproj2_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
