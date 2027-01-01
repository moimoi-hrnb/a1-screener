"""A1 の買いの合図の日に、出来高が「買われすぎ」（TradingView の B24 の紫）だったら、見送るべきか。

計算の前に固定：
- 合図と損益：research/rank_trades.json の日本株、2008年〜。翌朝の寄りで買い、A1 の売買手順で決済するまで（費用込み）。いまも上場している銘柄だけ
- 買われすぎ：research_volbal2.py の parts の2つめ（50日の超過出来高の差）が15以上。合図の日の引けまでで決める。区切りの15は全銘柄の検証で決めた値をそのまま使い、ここでは動かさない（10・20・30は参考）
- 値：同じ月の合図の平均との差（％、損益は −50〜+100% で頭打ち）。誤差は同じ月をひとかたまり
- サイトの候補＝時価総額1,000億円以上か★。本命＝★（判定5）、エントリー＝★でない（判定4）
- 見送るべき（合格）：全期間・前半（2008–16）・後半（2017–26）のどれも t≤−2 で、2008–14・2015–19・2020–26 のどれもマイナス
- 紫だけの効き目か：25日線からの離れ・直前60日の騰落・合図の日の出来高と上げ幅をそろえた回帰でも見る
出力：research/hot_a1_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volbal2 as Q  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PER = [("2008–26", 2008, 2026), ("前半 2008–16", 2008, 2016), ("後半 2017–26", 2017, 2026), ("2008–14", 2008, 2014), ("2015–19", 2015, 2019), ("2020–26", 2020, 2026), ("2023–26", 2023, 2026)]


def ols(X, y, g):
    """先頭の列の係数と、月ごとのかたまりの t（定数項を足す）"""
    X = np.column_stack([X, np.ones(len(y))]).astype(float)
    A = np.linalg.pinv(X.T @ X)
    b = A @ X.T @ y
    u = np.zeros((g.max() + 1, X.shape[1]))
    np.add.at(u, g, X * (y - X @ b)[:, None])
    V = A @ (u.T @ u) @ A
    return b[0], b[0] / max(V[0, 0], 1e-12) ** .5


def attach(sg, px):
    """合図の日までの数字を付ける"""
    out = []
    for t, s in sg.groupby("tic"):
        d = px.get(t)
        if d is None:
            continue
        d = d[d["volume"] > 0]
        d = d[~d.index.duplicated()]
        if len(d) < 120:
            continue
        c, v = d["close"].astype(float), d["volume"].astype(float)
        n, ex, _, _ = Q.parts(c, v)
        f = pd.DataFrame({"net": n, "ex": ex, "ex1": ex.shift(1), "d25": c / c.rolling(25).mean() - 1, "r60": c / c.shift(60) - 1, "px": c})
        f.index = d.index.strftime("%Y-%m-%d")
        out.append(s.join(f, on="date"))
    return pd.concat(out, ignore_index=True)


def report(d):
    d = d[d["ex"].notna() & d["r60"].notna() & d["d25"].notna()].reset_index(drop=True)
    d["yr"], d["r"], d["mon"] = d["date"].str[:4].astype(int), d["ret"] * 100, d["date"].str[:7]
    rw = d["r"].clip(-50, 100)
    star = d["star"].fillna(False).astype(bool)
    site = (d["mcap"] >= 1000) | star
    gm = pd.factorize(d["mon"])[0]
    w = d["r"].to_numpy()
    hot = (d["ex"] >= 15).to_numpy()
    yr = d["yr"].to_numpy()

    def part(g, m):
        """g の中で、m の合図とそれ以外の差"""
        k = g & m
        if k.sum() < 25 or (g & ~m).sum() < 25:
            return None, f"—（{int(k.sum())}回）"
        y = (rw[g] - rw[g].groupby(d["mon"][g]).transform("mean")).to_numpy()
        b, t = ols(m[g][:, None], y, gm[g])
        return (b, t), f"{b:+.1f}（t{t:+.1f}、{int(k.sum())}回）"

    desc = lambda m: f"{int(m.sum()):,}回・平均{w[m].mean():+.1f}%・真ん中{np.median(w[m]):+.1f}%・勝{(w[m] > 0).mean() * 100:.0f}%・−8%以下{(w[m] <= -8).mean() * 100:.0f}%" if m.sum() >= 20 else f"{int(m.sum())}回"  # noqa: E731
    sp = lambda a, b: (yr >= a) & (yr <= b)  # noqa: E731
    pick = ((d["mpA"].fillna(0) > 0) | (d["mpB"].fillna(0) > 0)) & (d["adr"] < 8) & ~(d["atrx"] >= 10) & (d["up"] < 10) & ~(d["vol"] >= 5)
    A = np.ones(len(d), bool)
    G = {"合図ぜんぶ": A, "サイトの候補": site.to_numpy(), "★本命": star.to_numpy(), "エントリー（★でない・1,000億円以上）": (site & ~star).to_numpy(), "おすすめの条件に合う候補（信用を除く）": (site & pick).to_numpy()}
    L = [f"合図 {len(d):,}回（{d['date'].min()}〜{d['date'].max()}）、買われすぎ {hot.mean() * 100:.1f}%", "", "## ① 成績そのもの", "", "| 合図 | 紫か | 2008–26 | 2017–26 | 2023–26 |", "|---|---|---|---|---|"]
    for n, g in G.items():
        for h, m in (("紫", hot), ("紫でない", ~hot)):
            L.append(f"| {n} | {h} | " + " | ".join(desc(g & m & sp(a, b)) for a, b in ((2008, 2026), (2017, 2026), (2023, 2026))) + " |")
    hd = ["| 比べ | " + " | ".join(p[0] for p in PER) + " | 判定 |", "|---|" + "---|" * (len(PER) + 1)]

    def line(n, g, m):
        z = [part(g & sp(a, b), m) for _, a, b in PER]
        q = [x[0] for x in z]
        ok = all(q[:6]) and all(x[1] <= -2 for x in q[:3]) and all(x[0] < 0 for x in q[3:6])
        L.append(f"| {n} | " + " | ".join(x[1] for x in z) + f" | {'**見送るべき**' if ok else '合格せず'} |")
    L += ["", "## ② 差（紫 − 紫でない、同じ月の合図どうし、％）", ""] + hd
    for n, g in G.items():
        line(n, g, hot)
    L += ["", "## ③ 区切りを動かす・分ける（サイトの候補。参考）", ""] + hd
    S = G["サイトの候補"]
    for t in (10, 20, 30):
        line(f"区切り {t}", S, (d["ex"] >= t).to_numpy())
    line("前の日から紫だった", S, (d["ex1"] >= 15).to_numpy())
    line("合図の日に初めて紫になった", S, hot & ~(d["ex1"] >= 15).to_numpy())
    line("25日線から+15%未満の中で", S & (d["d25"] < .15).to_numpy(), hot)
    line("25日線から+15%以上の中で", S & (d["d25"] >= .15).to_numpy(), hot)
    line("（くらべ）25日線から+15%以上", S, (d["d25"] >= .15).to_numpy())
    line("（くらべ）合図の日の出来高が3倍以上", S, (d["vol"] >= 3).to_numpy())
    line("買い優勢（緑。紫を除く）", S & ~hot, (d["net"] >= 3).to_numpy())
    line("売り優勢（赤）", S & ~hot, (d["net"] <= -3).to_numpy())
    L += ["", "## ④ ほかの数字をそろえても残るか（回帰。紫の係数、％）", "", "| 合図 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
    C = np.column_stack([d["d25"].clip(-.2, .6), d["r60"].clip(-.5, 2), np.log(d["vol"].clip(.2, 20)), d["up"].clip(-5, 25), star])
    for n in ("合図ぜんぶ", "サイトの候補", "★本命"):
        z = []
        for _, a, b in PER:
            g = G[n] & sp(a, b)
            if (g & hot).sum() < 25:
                z.append("—")
                continue
            M = pd.DataFrame(np.column_stack([hot, C])[g])
            M = M.fillna(M.median())
            mo = d["mon"][g].reset_index(drop=True)
            y = rw[g].reset_index(drop=True)
            M, y = M - M.groupby(mo).transform("mean"), y - y.groupby(mo).transform("mean")
            k, t = ols(M.to_numpy(), y.to_numpy(), pd.factorize(mo)[0])
            z.append(f"{k:+.1f}（t{t:+.1f}）")
        L.append(f"| {n} | " + " | ".join(z) + " |")
    L += ["", "## ⑤ 紫を見送ったら、残りの平均はどう変わるか", "", "| 合図 | 全部買う | 紫を見送る | 全部買う（2023–26） | 紫を見送る（2023–26） |", "|---|---|---|---|---|"]
    for n, g in G.items():
        L.append(f"| {n} | " + " | ".join(desc(g & m & sp(a, 2026)) for a in (2008, 2023) for m in (A, ~hot)) + " |")
    L += ["", "年ごと（サイトの候補、紫 − 紫でない）：" + "、".join(f"{y} {w[S & hot & (yr == y)].mean() - w[S & ~hot & (yr == y)].mean():+.1f}（{int((S & hot & (yr == y)).sum())}回）" for y in range(2008, 2027) if (S & hot & (yr == y)).sum() >= 5)]
    return L


def main():
    import run as RUN
    sg = pd.DataFrame(json.load(open(os.path.join(ROOT, "research", "rank_trades.json"), encoding="utf-8"))["jp"])
    sg = sg[sg["date"] >= "2008-01-01"].drop_duplicates(["tic", "date"])
    px = RUN.download(sorted(sg["tic"].unique()), period="max")
    d = attach(sg, px)
    L = ["# A1 の合図の日に「買われすぎ」なら見送るべきか（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    L += [f"表の合図 {len(sg):,}回のうち、数字を付けられたもの {d['ex'].notna().sum():,}回", ""] + report(d)
    open(os.path.join(ROOT, "research", "hot_a1_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
