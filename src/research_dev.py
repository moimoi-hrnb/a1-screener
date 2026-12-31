"""移動平均線からの離れ（乖離率）の「行きすぎ」の決め方の比べ。形と区切りは計算の前に固定。

TradingView の公開コード2本（MA Deviation＝21日・42日の平均と2σ、Saikix の Kairi＝その銘柄の過去の離れの上位90%・98%）と、
固定の％（25日）、ATR の何倍（25日）を、同じ日・同じ銘柄で比べ、オリジナルのインジケータの印をどの基準にするか決める。

- 2σ：21日の乖離率が、その42日の平均±2σの外（日ごと）。2σ5日：直近5日のどこかで外（今のサイトの「乖離+2σ」と同じ）
- 過去の上位：25日の乖離率が、その前の日までの最大3000本のうち、同じ側（上か下）の90%・98%を超える（同じ側が50本以上、上場から250本以上）
- 全銘柄：売買代金の20日平均が日本1億円・米国1,000万ドル以上の日。翌日の寄りで買い、20・60営業日後の引けまで。差＝同じ日の対象銘柄の平均との差（％）。t は日ごとの合計で Newey–West。今も上場している銘柄だけ
- A1 の買う候補：research/ext_trades.json（判定4の最初の日。今の売り方の損益）。差＝同じ月の合図の平均との差。t は月ごとの合計から
- 使う決まり：全期間と 2020–26 が同じ向きで、どちらも |t|≥2 のものだけ、良い・悪いの色を付ける。どれも合格しなければ目安（色なし）
出力：research/dev_eval.md
"""
from __future__ import annotations

import json
import os
import sys
from bisect import bisect_left, insort
from collections import deque

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as RUN  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HZ = (20, 60)
PER = [("全期間", 2001, 2026), ("2001–14", 2001, 2014), ("2015–19", 2015, 2019), ("2020–26", 2020, 2026), ("2023–26", 2023, 2026)]
UP = [("2σ", "s"), ("2σ5日", "s5"), ("+10%以上", "f10"), ("+15%以上", "f15"), ("+20%以上", "f20p"), ("+50%以上", "f50p"), ("過去の上位90%", "p90"), ("過去の上位98%", "p98"), ("ATR3倍以上", "a3"), ("ATR5倍以上", "a5"),
      ("+15%以上 で 上位90%", "f15p"), ("+15%以上 で 上位90%未満", "f15n"), ("上位90% で +15%未満", "p90n"), ("上位90% で 2σ5日", "p90s"), ("2σ5日 で 上位90%未満", "s5n")]
DN = [("−2σ", "S"), ("−10%以下", "F10"), ("−15%以下", "F15"), ("−20%以下", "F20p"), ("下の90%", "P90"), ("下の98%", "P98"), ("ATR−3倍以下", "A3"), ("ATR−5倍以下", "A5"), ("下の98% から戻り始め（前日より上げ）", "P98b")]


def rank_side(d, maxn=3000):
    """その前の日までの同じ側の離れの中で、何割より遠いか（0〜1、上は＋・下は−）"""
    n = len(d)
    out = np.full(n, np.nan)
    U, D, q = [], [], deque()
    for t in range(n):
        x = d[t]
        if x != x:
            continue
        a = U if x > 0 else D
        if len(a) >= 50 and x:
            r = bisect_left(a, abs(x)) / len(a)
            out[t] = r if x > 0 else -r
        q.append(x)
        if x > 0:
            insort(U, x)
        elif x < 0:
            insort(D, -x)
        if len(q) > maxn:
            y = q.popleft()
            b = U if y > 0 else D
            if y:
                del b[bisect_left(b, abs(y))]
    return out


def flags(d):
    c, h, lo = (d[k].astype(float) for k in ("close", "high", "low"))
    f = pd.DataFrame(index=d.index)
    r21 = (c / c.rolling(21).mean() - 1) * 100
    m, s = r21.rolling(42).mean(), r21.rolling(42).std(ddof=0)
    ma = c.rolling(25).mean()
    r = (c / ma - 1) * 100
    pc = c.shift(1)
    atr = pd.concat([h - lo, (h - pc).abs(), (lo - pc).abs()], axis=1).max(axis=1).ewm(alpha=1 / 14, adjust=False).mean().shift(1)
    a = (c - ma) / atr
    k = pd.Series(rank_side(r.to_numpy()), index=d.index)
    f["s"] = r21 > m + 2 * s
    f["s5"] = f["s"].rolling(5, min_periods=1).max() > 0
    f["f10"], f["f15"], f["f20p"], f["f50p"] = r >= 10, r >= 15, r >= 20, r >= 50
    f["p90"], f["p98"] = k >= .9, k >= .98
    f["a3"], f["a5"] = a >= 3, a >= 5
    f["f15p"], f["f15n"], f["p90n"], f["p90s"], f["s5n"] = f["f15"] & f["p90"], f["f15"] & ~f["p90"], f["p90"] & ~f["f15"], f["p90"] & f["s5"], f["s5"] & ~f["p90"]
    f["S"] = r21 < m - 2 * s
    f["F10"], f["F15"], f["F20p"] = r <= -10, r <= -15, r <= -20
    f["P90"], f["P98"] = k <= -.9, k <= -.98
    f["A3"], f["A5"] = a <= -3, a <= -5
    f["P98b"] = (k.shift(1) <= -.98) & (c > pc)
    f["r"], f["k"] = r, k
    return f


def main():
    tr = json.load(open(os.path.join(ROOT, "research", "ext_trades.json")))
    keys = [k for _, k in UP + DN]
    L = ["# 乖離率の「行きすぎ」の決め方の比べ（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(ROOT, "data", f"universe_{m}.csv"), dtype=str)
        A = pd.DataFrame(tr[m])
        A["date"] = pd.to_datetime(A["date"])
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        tk = sorted(set(tk) | set(A["tic"]))
        px = RUN.download(tk, period="max")
        fr, ar = [], []
        ag = dict(tuple(A.groupby("tic")))
        for i, (t, d) in enumerate(px.items()):
            d = d[(d["volume"] > 0)]
            d = d[~d.index.duplicated()]
            if len(d) < 300:
                continue
            f = flags(d)
            if t in ag:
                x = ag[t].set_index("date")
                x = x.join(f[keys + ["r", "k"]].astype("float32"), how="inner", rsuffix="_")
                ar.append(x.reset_index())
            c, o = d["close"].astype(float), d["open"].astype(float)
            tv = (c * d["volume"]).rolling(20).mean()
            el = (tv >= (1e8 if m == "jp" else 1e7)) & (np.arange(len(d)) >= 250) & ((c / c.shift(1) - 1).abs() < .6) & (d.index >= "2001-01-01")
            e = o.shift(-1)
            for k in HZ:
                r = (c.shift(-k) / e - 1) * 100
                f[f"f{k}"] = r.where((r > -95) & (r < 400)).astype("float32")
            f = f[el.to_numpy()].drop(columns=["r", "k"])
            f["date"] = f.index
            fr.append(f.reset_index(drop=True))
        px = None
        D = pd.concat(fr, ignore_index=True)
        fr = None
        D["y"] = D["date"].dt.year.astype("int16")
        for k in HZ:
            a, b = np.nanpercentile(D[f"f{k}"], [.1, 99.9])
            D[f"f{k}"] = D[f"f{k}"].clip(a, b)
            D[f"x{k}"] = D[f"f{k}"] - D.groupby("date")[f"f{k}"].transform("mean")
        days = pd.DatetimeIndex(np.sort(D["date"].unique()))
        print(m, len(D), flush=True)

        def st(z, k):
            z = z[z[f"x{k}"].notna()]
            if len(z) < 100:
                return f"—（{len(z)}）"
            mu = z[f"x{k}"].mean()
            dd = days[(days >= z["date"].min()) & (days <= z["date"].max())]
            e = (z[f"x{k}"] - mu).groupby(z["date"]).sum().reindex(dd, fill_value=0).to_numpy(float)
            v = (e ** 2).sum() + 2 * sum((1 - j / (k + 1)) * (e[j:] * e[:-j]).sum() for j in range(1, k + 1))
            return f"{mu:+.2f}（t{mu / (max(v, 1e-9) ** .5 / len(z)):+.1f}・勝{(z[f'f{k}'] > 0).mean() * 100:.0f}%・{len(z):,}）"
        hd = ["", "| 組 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
        L += [f"## {'日本株' if m == 'jp' else '米国株'}（{len(D):,}銘柄日）", "", "全体の平均（％）：" + "、".join(f"{k}日 {D['f%d' % k].mean():+.2f}" for k in HZ), ""]
        for nm, S in (("上に離れた", UP), ("下に離れた", DN)):
            for k in HZ:
                L += [f"**全銘柄：{nm}：{k}営業日後**"] + hd
                for n, key in S:
                    z = D[D[key]]
                    L.append(f"| {n} | " + " | ".join(st(z[z["y"].between(a, b)], k) for _, a, b in PER) + " |")
                L.append("")
        T = pd.concat(ar, ignore_index=True)
        T["ret"] = T["ret"].astype(float) * 100   # 割合 → ％
        T["ym"] = T["date"].dt.to_period("M")
        T["y"] = T["date"].dt.year
        T["x"] = T["ret"] - T.groupby("ym")["ret"].transform("mean")
        print(m, "A1", len(T), "/", len(A), flush=True)

        def sa(z):
            if len(z) < 30:
                return f"—（{len(z)}）"
            mu = z["x"].mean()
            e = (z["x"] - mu).groupby(z["ym"]).sum()
            se = (e ** 2).sum() ** .5 / len(z)
            return f"{mu:+.2f}（t{mu / max(se, 1e-9):+.1f}・平均{z['ret'].mean():+.1f}・勝{(z['ret'] > 0).mean() * 100:.0f}%・{len(z):,}）"
        L += [f"**A1 の買う候補（{len(T):,}回）：合図の日の状態**"] + hd
        for n, key in [("すべて", None)] + UP + DN:
            z = T if key is None else T[T[key] > 0]
            L.append(f"| {n} | " + " | ".join(sa(z[z["y"].between(a, b)]) for _, a, b in PER) + " |")
        L.append("")
        open(os.path.join(ROOT, "research", "dev_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
