"""B24 の売買代金：1日の計算式の正確さと、場中の引けの見込みの正確さ。

Yahoo の5分足・直近60日。日本・米国とも、売買代金の多い300銘柄と、その次の層から300銘柄（日本は1〜30億円、米国は約1〜3億ドルを等間隔に）。
本当の値＝5分足ごとの (高値+安値+終値)÷3×出来高 の1日の合計。式の誤差＝|式÷本当−1|。出来高はどちらも5分足の合計を使う
見込み：過去20日の「この時刻までに出た割合」の中央値を使う（B24 と同じ）。過去20日の外れ幅が35%を超えるときは出さない
  出来高＝いまの出来高÷割合（いまの版）
  甲＝いまの売買代金÷出来高の割合　乙＝いまの売買代金＋(見込みの出来高−いまの出来高)×いまの株価　丙＝いまの売買代金÷売買代金の割合
注意：Yahoo の5分足は板寄せの分が入らないことがある。約2か月だけの確かめ
出力：research/tover2_summary.md
"""
import json
import os

import numpy as np
import pandas as pd
import yfinance as yf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def pick(m):
    r = [x for x in json.load(open(os.path.join(ROOT, "docs", "data", f"{m}.json")))["rows"] if x.get("tv")]
    r = sorted(r, key=lambda x: -x["tv"])
    lo, hi = (1, 30) if m == "jp" else (.05, .3)   # tv の単位：日本は億円、米国は十億ドル
    mid = [x for x in r[300:] if lo <= x["tv"] <= hi]
    mid = [mid[i] for i in np.unique(np.linspace(0, len(mid) - 1, min(300, len(mid))).astype(int))] if mid else []
    f = lambda x: f"{x['code']}.T" if m == "jp" else str(x["code"]).replace(".", "-")  # noqa: E731
    return {f(x): "多い" for x in r[:300]} | {f(x): "中くらい" for x in mid}


def one(x, tz, op, cl):
    x = x.dropna(subset=["Close"]).copy()
    x.index = x.index.tz_convert(tz)
    x["d"], x["m"] = x.index.date, x.index.hour * 60 + x.index.minute
    x = x[(x.m >= op) & (x.m < cl)]
    x["t"] = (x.High + x.Low + x.Close) / 3 * x.Volume
    pv = lambda c: x.pivot_table(index="d", columns="m", values=c, aggfunc="last")  # noqa: E731
    v, t, p = pv("Volume").fillna(0), pv("t").fillna(0), pv("Close").ffill(axis=1)
    g = (v > 0).sum(axis=1) >= .5 * v.shape[1]
    v, t, p = v[g], t[g], p[g]
    if len(v) < 35:
        return None, None
    D = x.groupby("d").agg(o=("Open", "first"), h=("High", "max"), l=("Low", "min"), c=("Close", "last")).loc[v.index]
    V, T = v.sum(axis=1), t.sum(axis=1)
    e = pd.DataFrame({"終値": D.c, "(高+安+終)÷3": (D.h + D.l + D.c) / 3, "(始+高+安+終)÷4": (D.o + D.h + D.l + D.c) / 4}).mul(V, axis=0).div(T, axis=0) - 1
    e["幅"] = (D.h / D.l - 1) * 100
    cv, ct = v.cumsum(axis=1), t.cumsum(axis=1)
    fv, ft = cv.div(V, axis=0), ct.div(T, axis=0)
    mv, mt = fv.rolling(20).median().shift(1), ft.rolling(20).median().shift(1)
    sd = fv.rolling(20).std().shift(1) / mv
    pvv = cv / mv
    R = {"出来高（いまの版）": pvv.div(V, axis=0), "甲": (ct / mv).div(T, axis=0), "乙": (ct + (pvv - cv) * p).div(T, axis=0), "丙": (ct / mt).div(T, axis=0)}
    ok = (sd <= .35) & (mv < .97) & (cv > 0)
    z = pd.DataFrame({k: (a - 1).where(ok).iloc[20:].stack() for k, a in R.items()}).dropna().reset_index(names=["d", "m"])
    return e, z


def main():
    L = ["# 売買代金の計算式と、引けの見込みの正確さ（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for nm, m, tz, op, cl in (("日本株", "jp", "Asia/Tokyo", 540, 930), ("米国株", "us", "America/New_York", 570, 960)):
        tk = pick(m)
        E, Z = [], []
        ks = list(tk)
        for a in range(0, len(ks), 40):
            d = yf.download(ks[a:a + 40], period="60d", interval="5m", group_by="ticker", progress=False, threads=True, auto_adjust=False)
            for t in ks[a:a + 40]:
                if t in d.columns.get_level_values(0):
                    e, z = one(d[t], tz, op, cl)
                    if e is not None:
                        E.append(e.assign(g=tk[t]))
                        Z.append(z.assign(g=tk[t]))
        E, Z = pd.concat(E), pd.concat(Z)
        L += [f"## {nm}：1日の式（のべ{len(E):,}日）", "", "| 層 | 式 | 誤差の中央値 | 95%の日がこの中 | 値幅10%以上の日の中央値 | 平均のずれ |", "|---|---|---|---|---|---|"]
        for g in ("多い", "中くらい"):
            q = E[E.g == g]
            for c in [c for c in E.columns if "終" in c]:
                b = q[c][q["幅"] >= 10].abs()
                L.append(f"| {g} | {c} | {q[c].abs().median() * 100:.2f}% | {q[c].abs().quantile(.95) * 100:.2f}% | {b.median() * 100:.2f}%（{len(b)}日） | {q[c].mean() * 100:+.2f}% |")
        kk = ["出来高（いまの版）", "甲", "乙", "丙"]
        L += ["", f"## {nm}：引けの見込み（{len(Z):,}件）", "", "| 層・時刻 | " + " | ".join(kk) + " |", "|---|" + "---|" * 4]
        for g in ("多い", "中くらい"):
            q = Z[Z.g == g]
            for t in [op + 25, op + 55, op + 115, op + 205, cl - 65, cl - 35]:
                w = q[q.m == t]
                if len(w) > 50:
                    L.append(f"| {g} {(t + 5) // 60}:{(t + 5) % 60:02d} | " + " | ".join(f"±{w[k].abs().median() * 100:.1f}%" for k in kk) + " |")
            L.append(f"| **{g} 全部** | " + " | ".join(f"±{q[k].abs().median() * 100:.1f}%（ずれ {q[k].median() * 100:+.1f}%）" for k in kk) + " |")
        L.append("")
    open(os.path.join(ROOT, "research", "tover2_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
