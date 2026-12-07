"""検証2：「強いテーマ（3M上位40%）か★」は本物か、もっと良くできるか（日本株）。

v77 で既定にした条件を、後知恵（テーマの構成銘柄が今のもの）に強い方法で確かめ直し、改良案と比べる。
A  今の既定：テーマ3M上位40%か★
B  テーマ外の銘柄は業種で判定：テーマ3M上位40% または（テーマ外 かつ 業種3M上位40%）か★
C  B の逆向き：テーマに入っている銘柄はテーマで、入っていない銘柄は残す（テーマの弱さで外すだけ）
D  偽テーマ（プラシーボ）：テーマの銘柄の組み合わせだけをでたらめに入れ替え（テーマの数・大きさ・入っている銘柄は同じ）、
   同じ「3M上位40%か★」。本物のテーマが偽テーマより良ければ「テーマのまとまり」に意味がある。
   偽テーマでも同じくらい良ければ、効いているのはテーマではなく「テーマに入っている銘柄（後知恵）」や「銘柄自身の勢い」。
E  銘柄自身の勢い：テーマに入っていて、自分の3M騰落率が全銘柄の上位40%か★（テーマの強さの代わりに自分の強さ）
F  自分を除いたテーマの強さ（その銘柄を除いた中央値で順位）：テーマ3M上位40%か★
G  テーマ3M上位40%（構成8銘柄以上のテーマだけ）か★
H  後知恵のない細かい業種（TradingView の industry、約120区分）3M上位40%か★
I  テーマ3M上位40% かつ 業種3M上位60%（テーマ外は業種3M上位40%）か★
J  今の業種：業種3M上位40%か★（v76 までの既定）
運用：今のサイトと同じ（★が先、ADR% 2.5 に近い順、時価総額1000億未満の★なしは見送り）。10・20銘柄、25%をランダムに外して RUNS 通り。
テーマの網羅：年ごとの「合図のうちテーマに入っている割合」と、2024–26 の合図でテーマに入っていない業種の上位。
出力：research/strength2_summary.md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cloud as RC  # noqa: E402
import research_rank2 as R2  # noqa: E402
import research_strength as S1  # noqa: E402

ROOT, OUT = R2.ROOT, R2.OUT
RUNS = int(os.environ.get("RUNS", "20"))
NPLACEBO = int(os.environ.get("NPLACEBO", "12"))
PERIODS = S1.PERIODS


def ranks3(C, gmap, minn=5, loo_df=None, pos=None):
    """3M（63日）の中央値の順位だけ。loo_df を渡すと合図の銘柄を除いた中央値で、合図ごとの値を返す。"""
    pairs = [(c, g) for c in C.columns for g in gmap.get(c, [])]
    cols = [p[0] for p in pairs]
    grp = np.array([p[1] for p in pairs])
    X = C[cols].to_numpy(np.float64)
    R = X / np.vstack([np.full((63, X.shape[1]), np.nan), X[:-63]]) - 1
    names = sorted(set(grp))
    gi = {g: np.where(grp == g)[0] for g in names}
    med = np.full((len(C), len(names)), np.nan)
    for j, g in enumerate(names):
        sub = R[:, gi[g]]
        ok = np.isfinite(sub).sum(1) >= minn
        with np.errstate(all="ignore"):
            m = np.nanmedian(sub, 1)
        med[:, j] = np.where(ok, m, np.nan)
    rk = pd.DataFrame(med, index=C.index, columns=names).rank(axis=1, pct=True)
    if loo_df is None:
        return rk
    # 自分を除いた中央値で、その日の全テーマの中の順位を出し直す（合図ごと）
    colpos = {c: i for i, c in enumerate(C.columns)}
    Rall = C.to_numpy(np.float64)
    out = np.full(len(loo_df), np.nan)
    for k, (p, t) in enumerate(zip(pos, loo_df["tic"])):
        if p < 63 or t not in gmap:
            continue
        best = np.nan
        for g in gmap[t]:
            if g not in gi:
                continue
            idx = gi[g]
            sub = R[p, idx]
            own = colpos.get(t)
            if own is not None:
                mask = np.array([cols[i] != t for i in idx])
                sub = sub[mask]
            sub = sub[np.isfinite(sub)]
            if len(sub) < minn:
                continue
            m = np.median(sub)
            row = med[p].copy()
            row[names.index(g)] = m
            v = row[np.isfinite(row)]
            r = (np.sum(v < m) + (np.sum(v == m) + 1) / 2) / len(v)
            best = r if not np.isfinite(best) else max(best, r)
        out[k] = best
        _ = Rall
    return out


def main():
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    print("signals", len(df), flush=True)
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    sec = {f"{c}.T": [s] for c, s in zip(uni["code"], uni["sector"].fillna("")) if s}
    js = json.load(open(os.path.join(ROOT, "data", "themes_jp.json"), encoding="utf-8"))
    thm: dict = {}
    sizes = {}
    for th in js["themes"]:
        mem = [f"{m['code']}.T" for m in th.get("members", [])]
        sizes[th["name"]] = len(mem)
        for t in mem:
            thm.setdefault(t, []).append(th["name"])
    try:
        ind = {f"{c}.T": [v] for c, v in S1_industry().items() if v}
    except Exception as e:  # noqa: BLE001
        print("industry failed", e, file=sys.stderr)
        ind = {}
    tick = sorted(set(sec) | set(thm) | set(df["tic"]))
    prices = RC.dl(tick)
    print("downloaded", len(prices), flush=True)
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    C = C[C.index >= "1999-06-01"].astype("float32")
    pos = C.index.get_indexer(pd.to_datetime(df["date"]))
    thm = {t: v for t, v in thm.items() if t in C.columns}
    sec = {t: v for t, v in sec.items() if t in C.columns}
    ind = {t: v for t, v in ind.items() if t in C.columns}

    def at(rk, gmap):
        return np.nan_to_num(S1.at_signal(rk, df, pos, gmap), nan=-1.0)

    star = df["star"].astype(bool).to_numpy()
    inth = np.array([t in thm for t in df["tic"]])
    T3 = at(ranks3(C, thm), thm)
    S3 = at(ranks3(C, sec), sec)
    big = {t: [g for g in v if sizes.get(g, 0) >= 8] for t, v in thm.items()}
    big = {t: v for t, v in big.items() if v}
    T3b = at(ranks3(C, big), big)
    I3 = at(ranks3(C, ind), ind) if ind else np.full(len(df), -1.0)
    print("ranks done", flush=True)
    T3loo = np.nan_to_num(ranks3(C, thm, loo_df=df, pos=pos), nan=-1.0)
    print("loo done", flush=True)
    R63 = (C / C.shift(63) - 1)
    own = R63.rank(axis=1, pct=True)
    ci = own.columns.get_indexer(df["tic"])
    O3 = np.full(len(df), -1.0)
    okk = (pos >= 0) & (ci >= 0)
    O3[okk] = np.nan_to_num(own.to_numpy()[pos[okk], ci[okk]], nan=-1.0)
    del own, R63

    # 偽テーマ：テーマに入っている（銘柄, テーマ）の組を、テーマの大きさを保ったままでたらめに配り直す
    pairs = [(t, g) for t, gs in thm.items() for g in gs]
    rng = np.random.default_rng(7)
    placebo = []
    for b in range(NPLACEBO):
        stocks = [p[0] for p in pairs]
        rng.shuffle(stocks)
        pm: dict = {}
        for (t, g) in zip(stocks, [p[1] for p in pairs]):
            if g not in pm.setdefault(t, []):
                pm[t].append(g)
        placebo.append((at(ranks3(C, pm), pm) > 0.6) | star)
        print("placebo", b, flush=True)
    del C

    V = {
        "J 業種3M上位40%か★（v76までの既定）": (S3 > 0.6) | star,
        "A テーマ3M上位40%か★（今の既定）": (T3 > 0.6) | star,
        "B テーマ3M上位40% または（テーマ外かつ業種3M上位40%）か★": (T3 > 0.6) | (~inth & (S3 > 0.6)) | star,
        "C テーマ3M上位40% または テーマ外（弱いテーマだけ外す）か★": (T3 > 0.6) | ~inth | star,
        "E テーマに入っていて自分の3M上位40%か★（銘柄自身の勢い）": (inth & (O3 > 0.6)) | star,
        "F 自分を除いたテーマ3M上位40%か★": (T3loo > 0.6) | star,
        "G テーマ3M上位40%（8銘柄以上のテーマ）か★": (T3b > 0.6) | star,
        "H 細かい業種（TV industry）3M上位40%か★": (I3 > 0.6) | star,
        "I テーマ3M上位40%かつ業種3M上位60%（テーマ外は業種3M上位40%）か★": (((T3 > 0.6) & (S3 > 0.4)) | (~inth & (S3 > 0.6))) | star,
        "K テーマに入っていれば（強さ見ない）か★": inth | star,
        "絞らない": np.ones(len(df), bool),
    }
    for b, kp in enumerate(placebo):
        V[f"D 偽テーマ{b + 1} 3M上位40%か★"] = kp
    for k, kp in V.items():
        print(f"{k}: 残る {kp.mean() * 100:.0f}%", flush=True)

    yv = df["y"].to_numpy()
    yd = df["yd"].to_numpy()
    lr = np.log1p(df["ret"].clip(-0.99, None)).to_numpy()
    L = ["# 強いテーマの条件の確かめ直しと改良案（自動生成）", "",
         f"合図 {len(df)} 回（日本株）。テーマ {len(js['themes'])}、テーマに入っている銘柄 {len(thm)}。偽テーマ {NPLACEBO} 通り。", "",
         "## (0) テーマの網羅：合図のうちテーマに入っている割合（年ごと）", "",
         "| 年 | " + " | ".join(str(y) for y in range(2008, 2027)) + " |", "|---|" + "---|" * 19,
         "| 割合 | " + " | ".join(f"{inth[yv == y].mean() * 100:.0f}%" for y in range(2008, 2027)) + " |", "",
         "2024–26 の合図でテーマに入っていない銘柄の業種（多い順15）：" +
         "、".join(f"{k} {v}" for k, v in pd.Series([sec.get(t, ['?'])[0] for t, i, y in zip(df['tic'], inth, yv) if not i and y >= 2024]).value_counts().head(15).items()), "",
         "## (1) 残る合図の1回の損益：同じ月の平均との差％／対数平均％／残る割合", "",
         "| 方式 | 2008–19 | 2020–26 | 2021–26 |", "|---|---|---|---|"]
    for k, kp in V.items():
        if k.startswith("D ") and not k.startswith("D 偽テーマ1 "):
            continue
        cells = []
        for a, z in ((2008, 2020), (2020, 2027), (2021, 2027)):
            m = kp & (yv >= a) & (yv < z)
            base = (yv >= a) & (yv < z)
            cells.append(f"{yd[m].mean() * 100:+.2f}／{lr[m].mean() * 100:+.2f}／{m.sum() / max(base.sum(), 1) * 100:.0f}%")
        L.append(f"| {k} | " + " | ".join(cells) + " |")
    # 偽テーマ全体の1回の損益
    for a, z, nm in ((2008, 2020, "2008–19"), (2020, 2027, "2020–26")):
        vals = [yd[kp & (yv >= a) & (yv < z)].mean() * 100 for kp in placebo]
        real = yd[V["A テーマ3M上位40%か★（今の既定）"] & (yv >= a) & (yv < z)].mean() * 100
        L.append(f"\n偽テーマ {nm}：同じ月の平均との差 平均 {np.mean(vals):+.2f}（最小 {np.min(vals):+.2f}・最大 {np.max(vals):+.2f}）、本物 {real:+.2f}、本物以上の偽テーマ {sum(v >= real for v in vals)}/{len(vals)}")
    L.append("")
    open(os.path.join(OUT, "strength2_summary.md"), "w").write("\n".join(L))

    adr = np.nan_to_num(-np.abs(df["adr"].astype(float).to_numpy() - 2.5), nan=-99)
    RC_dl = RC.dl
    RC.dl = lambda tickers, adjusted=False: {t: prices[t] for t in tickers if t in prices}
    P = R2.portfolio_setup(df)
    RC.dl = RC_dl
    del prices
    base_k = "J 業種3M上位40%か★（v76までの既定）"
    cur_k = "A テーマ3M上位40%か★（今の既定）"
    for slots in (10, 20):
        rng2 = np.random.default_rng(41)
        acc = {k: [] for k in V}
        for r in range(RUNS):
            drop = rng2.random(len(df)) >= 0.25
            for k, kp in V.items():
                acc[k].append(S1.metrics(P["cal"], R2.sim(P, drop & kp, adr, slots)))
            print("slots", slots, "run", r, flush=True)
        L += [f"## (2) 運用 {slots}銘柄（年率％±標準誤差／最大の落ち込み％、{RUNS}通り）", "",
              "| 方式 | " + " | ".join(p[0] for p in PERIODS) + " | Aとの差 2008–19 | Aとの差 2020–26 | Jとの差 2008–19 | Jとの差 2020–26 | Aに勝った年 |",
              "|---|" + "---|" * (len(PERIODS) + 5)]
        for k in V:
            if k.startswith("D ") and not k.startswith("D 偽テーマ1 "):
                continue
            cells = []
            for pn, *_ in PERIODS:
                c = np.array([m[pn][0] for m in acc[k]]); d = np.array([m[pn][1] for m in acc[k]])
                cells.append(f"{c.mean():.1f}±{c.std(ddof=1) / np.sqrt(RUNS):.1f}／{d.mean():.0f}")
            dd = []
            for ref, pn in ((acc[cur_k], "2008–19 作る"), (acc[cur_k], "2020–26 確かめる"), (acc[base_k], "2008–19 作る"), (acc[base_k], "2020–26 確かめる")):
                x = np.array([acc[k][i][pn][0] - ref[i][pn][0] for i in range(RUNS)])
                dd.append(f"{x.mean():+.2f}±{x.std(ddof=1) / np.sqrt(RUNS):.2f}")
            wins = sum(1 for Y in range(2008, 2027) if np.mean([m[Y][0] for m in acc[k]]) > np.mean([m[Y][0] for m in acc[cur_k]]))
            L.append(f"| {k} | " + " | ".join(cells) + " | " + " | ".join(dd) + f" | {wins}/19 |")
        # 偽テーマのまとめ
        for pn in ("2008–19 作る", "2020–26 確かめる", "2021–26 テーマ期"):
            pv = [np.mean([m[pn][0] for m in acc[k]]) for k in V if k.startswith("D ")]
            real = np.mean([m[pn][0] for m in acc[cur_k]])
            L.append(f"\n偽テーマ（{len(pv)}通り）{pn}：年率 平均 {np.mean(pv):.1f}（最小 {np.min(pv):.1f}・最大 {np.max(pv):.1f}）、本物 {real:.1f}、本物以上 {sum(v >= real for v in pv)}/{len(pv)}")
        L += ["", f"単年の損益％（{slots}銘柄）", "| 方式 | " + " | ".join(str(Y) for Y in range(2008, 2027)) + " |", "|---|" + "---|" * 19]
        for k in V:
            if k.startswith("D ") and not k.startswith("D 偽テーマ1 "):
                continue
            L.append(f"| {k} | " + " | ".join(f"{np.mean([m[Y][0] for m in acc[k]]):+.0f}" for Y in range(2008, 2027)) + " |")
        L.append("")
        open(os.path.join(OUT, "strength2_summary.md"), "w").write("\n".join(L))
    print("\n".join(L))


def S1_industry():
    import research_sector as RS
    return RS.tv_industry()


if __name__ == "__main__":
    main()
