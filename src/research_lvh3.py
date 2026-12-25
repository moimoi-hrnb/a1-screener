"""アクティビストの新規・買い増し（直近60営業日）の「ふだんの買いで良い」が、見かけでないかの検証（research_lvh2 の続き）。

残すための基準（この検証の前に決めた。60営業日後の差で見る）：
  1 銘柄ごとと月ごとの両方のかたまりで測った誤差でも 2.5倍以上
  2 提出者をどれか1つ除いても（件数の多い15者）2.5倍以上
  3 同じ業種（33業種）の中で比べても 2.5倍以上
  4 報告の日付はそのままで、付ける銘柄をでたらめに入れ替えた300回と比べて、上から1%以内
  5 直近（2025–26）だけでも 20日後・60日後の差がどちらもプラスで、どちらかは誤差の2倍以上
差＝同じ月に、直前60日の騰落・ふだんの値動き・売買代金の区分が同じ、印の無い銘柄との差（翌日の寄りで買う）
出力：research/lvh3_eval.md
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_lvh2 as R  # noqa: E402

RV, ROOT, OUT = R.RV, R.ROOT, R.OUT


def events(idx, cols):
    ci = {c: i for i, c in enumerate(cols)}
    D = [v for v in json.load(open(os.path.join(ROOT, "data", "lvh_jp.json"), encoding="utf-8"))["docs"].values() if v.get("t") == "350" and "r" in v]
    E = []
    for v in D:
        j, p = ci.get(f"{v['c']}.T"), idx.searchsorted(pd.Timestamp(v["d"]))
        if j is not None and p < len(idx) and float(v["r"] or 0) > float(v.get("p") or 0) and R.activist(v):
            E.append((p, j, v["f"]))
    return E


def mask(E, shape, k=60):
    m = np.zeros(shape, bool)
    for p, j, *_ in E:
        m[p:p + k, j] = True
    return m


class Panel:
    def __init__(s, C, O, V, sec):
        tv = (C * V).rolling(20, min_periods=14).mean()
        sd = (C / C.shift(1) - 1).rolling(60, min_periods=40).std()
        r60 = C / C.shift(60) - 1
        yr = C.index.year.to_numpy()
        s.ok = np.array((tv >= 1e8) & sd.notna() & r60.notna() & V.notna() & (yr >= 2022)[:, None])
        q = lambda x, n: np.minimum((x.where(s.ok).rank(axis=1, pct=True) * n).fillna(0).to_numpy(), n - .001).astype("int64")[s.ok]  # noqa: E731
        mon = (yr - 2022) * 12 + C.index.month.to_numpy() - 1
        s.di, s.ji = np.nonzero(s.ok)
        s.mm, s.yy = mon[s.di], yr[s.di]
        s.cell = {"似た銘柄": ((s.mm * 5 + q(r60, 5)) * 3 + q(sd, 3)) * 3 + q(tv, 3), "細かく（各5区分）": ((s.mm * 5 + q(r60, 5)) * 5 + q(sd, 5)) * 5 + q(tv, 5),
                  "同じ業種": (s.mm * 40 + sec[s.ji]) * 3 + q(r60, 3)}
        ent = O.shift(-1).where(lambda x: x > 0)
        s.y = {}
        for h in (20, 60):
            f = ((C.shift(-h) / ent - 1).clip(-.9, 3) * 100).to_numpy("float64")[s.ok]
            v = np.isfinite(f)
            dm = np.bincount(s.di[v], weights=f[v], minlength=len(C)) / np.maximum(np.bincount(s.di[v], minlength=len(C)), 1)
            s.y[h] = (np.where(v, f - dm[s.di], 0), v)

    def diff(s, M, h=60, cell="似た銘柄"):
        y, v = s.y[h]
        c = s.cell[cell]
        m = M[s.ok] & v
        o = v & ~m
        n = int(c.max()) + 1
        N, S = np.bincount(c[o], minlength=n), np.bincount(c[o], weights=y[o], minlength=n)
        g = m & (N[c] >= 5)
        return y[g] - (S / np.maximum(N, 1))[c[g]], s.mm[g], s.ji[g], s.yy[g]


def two(d, mm, j):
    """月（前後3か月の重なりも）と銘柄の両方のかたまりの誤差：月＋銘柄−（月×銘柄）"""
    m, se, n = RV.stat(d, mm)
    e = d - d.mean()
    a = (np.bincount(j, weights=e) ** 2).sum() / n ** 2
    b = (np.bincount(mm * 10000 + j, weights=e) ** 2).sum() / n ** 2
    return m, np.sqrt(max(se ** 2 + a - b, se ** 2, a)), n


def main():
    from research_margin4 import dl_all
    u = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str).dropna(subset=["code"]).drop_duplicates("code")
    C, O, _, _, V = RV.frames(dl_all([f"{c}.T" for c in u["code"]]))
    k = C.index >= "2020-06-01"
    C, O, V = C[k].astype("float64"), O[k].astype("float64"), V[k].astype("float64")
    col = next(c for c in ("sector", "sector33", "industry", "業種") if c in u.columns)
    sm = dict(zip(u["code"] + ".T", pd.factorize(u[col].fillna("-"))[0]))
    run(C, O, V, np.array([sm.get(t, 0) for t in C.columns]))


def run(C, O, V, sec, B=300, save=True):
    P = Panel(C, O, V, sec)
    E = events(C.index, list(C.columns))
    A = mask(E, C.shape)
    f = lambda t: f"{t[0]:+.2f}±{t[1]:.2f}（{t[0] / t[1]:+.1f}倍）"  # noqa: E731
    L = ["# アクティビストの買い増しの検証・その2（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), "",
         f"報告 {len(E):,}件、銘柄 {len({e[1] for e in E})}、提出者 {len({e[2] for e in E})}", ""]
    ok = {}
    L += ["## 1・3・5 誤差の測り方と比べる相手（%、カッコは差÷誤差）", "", "| 比べる相手 | 日数 | 全期間 | 2022 | 2023–24 | 2025–26 | 2025 | 2026 |", "|---|---|---|---|---|---|---|---|"]
    for cell in P.cell:
        for h in (20, 60):
            d, mm, j, yy = P.diff(A, h, cell)
            t = [two(d[g], mm[g], j[g]) if (g := (yy >= a) & (yy < z)).sum() >= 100 else None for a, z in ((2022, 2027), (2022, 2023), (2023, 2025), (2025, 2027), (2025, 2026), (2026, 2027))]
            ok[cell, h] = t
            L.append(f"| {cell} | {h} | " + " | ".join(f(x) if x else "—" for x in t) + " |")
    top = Counter(e[2] for e in E).most_common(15)
    L += ["", "## 2 提出者を1つずつ除く（60日後）", "", "| 除いた提出者 | 件数 | 差 |", "|---|---|---|"]
    lo = []
    for name, n in top:
        d, mm, j, _ = P.diff(mask([e for e in E if e[2] != name], C.shape))
        t = two(d, mm, j)
        lo.append(t[0] / t[1])
        L.append(f"| {name[:30]} | {n} | {f(t)} |")
    d, _, j, _ = P.diff(A)
    by = pd.Series(d).groupby(j).agg(["mean", "size"])
    top5 = by["mean"].mul(by["size"]).nlargest(5).index
    g = ~np.isin(j, top5)
    L += ["", f"銘柄ごとの平均：{len(by)}銘柄、プラスは {(by['mean'] > 0).mean() * 100:.0f}%、中央値 {by['mean'].median():+.2f}%。いちばん効いた5銘柄を除くと平均 {d[g].mean():+.2f}%（全部で {d.mean():+.2f}%）", ""]
    # でたらめ：銘柄の時系列をまるごと、同じくらいの売買代金の銘柄と入れ替える
    size = np.nan_to_num((C * V).iloc[-750:].median().to_numpy())
    live = np.nonzero(P.ok.sum(axis=0) >= 120)[0]
    grp = {x: int(i * 10 // len(live)) for i, x in enumerate(live[np.argsort(size[live])])}
    pool = {q: np.array([x for x in live if grp[x] == q]) for q in range(10)}
    rng = np.random.default_rng(7)
    used = sorted({e[1] for e in E if e[1] in grp})
    null = []
    for _ in range(B):
        mp = {}
        for q in range(10):
            a = [x for x in used if grp[x] == q]
            mp.update(zip(a, rng.choice(pool[q], len(a), replace=False)))
        null.append(P.diff(mask([(p, mp[x]) for p, x, _ in E if x in mp], C.shape))[0].mean())
    null = np.array(null)
    real = P.diff(mask([e for e in E if e[1] in grp], C.shape))[0].mean()
    pv = (1 + (null >= real).sum()) / (B + 1)
    L += ["## 4 銘柄をでたらめに入れ替える（売買代金が同じくらいの銘柄どうし）", "", f"本物 {real:+.2f}%、でたらめ {B}回の平均 {null.mean():+.2f}%・ばらつき {null.std():.2f}%・上位1% {np.quantile(null, .99):+.2f}%。本物以上は {(null >= real).sum()}回（{pv * 100:.1f}%）", ""]
    r = lambda t: t[0] / t[1]  # noqa: E731
    x20, x60 = ok["似た銘柄", 20][3], ok["似た銘柄", 60][3]
    J = [("1 両方のかたまり", r(ok["似た銘柄", 60][0]) >= 2.5), ("2 提出者を除く", min(lo) >= 2.5), ("3 同じ業種", r(ok["同じ業種", 60][0]) >= 2.5),
         ("4 でたらめとの比較", pv <= .01), ("5 直近", min(x20[0], x60[0]) > 0 and max(r(x20), r(x60)) >= 2)]
    L += ["## 結果", ""] + [f"- {a}：{'通った' if b else '**通らない**'}" for a, b in J]
    if save:
        open(os.path.join(OUT, "lvh3_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
