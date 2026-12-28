"""信用の平均建値を 2026-09-25 より前へさかのぼる推定（cost_est.py）は、どこまで正しいか。

① 銘柄別：J-Quants の実際の金額（2026-09-25〜12-25、毎営業日）で答え合わせ。9〜10月で決め方を合わせ、11〜12月で確かめる
② さかのぼり：最後に分かっている実際の値で、過去の推定のずれを直す（ずれ×ρ^週）。ρ は10月末を起点に決め、12月末を起点に確かめる
③ 市場全体：毎週公表されている金額の合計（過去推移表、一般・制度別）と、推定の合計を10年分比べる
出力：research/cost3_eval.md（集計した数字だけ）、build/jq/est.json（サイト用。公開しない）
"""
from __future__ import annotations

import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cost_est as CE  # noqa: E402
import research_cost as K  # noqa: E402
import splits  # noqa: E402

DIR = os.path.join(K.ROOT, "build", "jq", "margin")
TY = {"bN": (4, 10, "買い・一般"), "bS": (5, 11, "買い・制度"), "sN": (2, 8, "売り・一般"), "sS": (3, 9, "売り・制度")}
SPLIT = pd.Timestamp("2026-10-31")
G: dict = {}


def raw():
    """{種類: 残高（今の株数）}、{種類: 実際の平均建値（今の株数）}"""
    Q, V = {t: {} for t in TY}, {t: {} for t in TY}
    for f in sorted(os.listdir(DIR)):
        fn = os.path.join(DIR, f)
        if os.path.getsize(fn) <= 5:
            continue
        d, js = pd.Timestamp(f[:10]), json.load(open(fn))
        has = any(len(v) >= 12 for v in js.values())
        for t, (i, j, _) in TY.items():
            Q[t][d] = {c: v[i] or 0 for c, v in js.items()}
            if has:
                V[t][d] = {c: v[j] / v[i] for c, v in js.items() if len(v) >= 12 and v[i] and v[j]}
    Q = {t: pd.DataFrame(q).T.sort_index().astype("float64") for t, q in Q.items()}
    F = splits.factor(Q["bN"].index, Q["bN"].columns, splits.read())
    Q = {t: q.fillna(0) * F for t, q in Q.items()}
    V = {t: pd.DataFrame(v).T.sort_index().reindex(columns=F.columns).astype("float64") for t, v in V.items()}
    return Q, {t: v / F.loc[v.index] for t, v in V.items()}


PF = os.path.join(K.ROOT, "research", "cost_prm.json")


def estimate(idx, cols, vol, p):
    """決めた決め方で、買い・売りの平均建値の推定（idx の日×cols）。ほかの検証（research_cost2）から使う"""
    PRM = json.load(open(PF, encoding="utf-8"))
    Q, _ = raw()
    Q = {t: q.reindex(index=idx, columns=cols).ffill().fillna(0) for t, q in Q.items()}
    E = {t: CE.cohort(Q[t], vol, p, idx, *PRM[t], std=t[1] == "S") for t in TY}
    out = []
    for s in "bs":
        n, m = Q[s + "N"].to_numpy(), Q[s + "S"].to_numpy()
        z = np.where(n + m > 0, (np.nan_to_num(E[s + "N"]) * n + np.nan_to_num(E[s + "S"]) * m) / np.maximum(n + m, 1e-9), np.nan)
        z[z <= 0] = np.nan
        out.append(z)
    return out


def fit1(a):
    t, prm = a
    E = CE.cohort(G["B"][t], G["vol"], G["p"], G["dates"], *prm, std=t[1] == "S")
    e = np.log(E[G["iv"]] / G["V"][t])
    e = np.where(G["ok"] & (G["B"][t][G["iv"]] * G["c"][G["iv"]] > 3e6), e, np.nan)
    m = G["fit"]
    return t, prm, float(np.nanmedian(np.abs(e[m]))), float(np.nanmedian(np.abs(e[~m]))), float(np.nanmean(np.minimum(np.abs(e[m]), .3)))


def main():
    Q, V = raw()
    _, _, X = K.load_px()
    C = X["close"]
    cols = [c for c in Q["bN"].columns if c in C.columns]
    Q0 = Q
    Q, V = {t: q[cols] for t, q in Q.items()}, {t: v[cols] for t, v in V.items()}
    X = {q: v[cols] for q, v in X.items()}
    C = X["close"]
    D = Q["bN"].index
    vol, p, cw = K.weekly(Q["bN"], C, X["high"], X["low"], X["volume"])
    tv = (C * X["volume"]).rolling(20, min_periods=15).mean()
    ip = np.maximum(C.index.searchsorted(D, side="right") - 1, 0)
    c, tvn = C.ffill().to_numpy()[ip], tv.ffill().to_numpy()[ip]
    dv = V["bN"].index
    iv = D.get_indexer(dv)
    a0 = max(D.searchsorted(pd.Timestamp("2024-06-01")), 0)
    print("days", len(D), D[0].date(), D[-1].date(), "value days", len(dv), dv[0].date(), dv[-1].date(), "codes", len(cols), flush=True)
    R = ["# 信用の平均建値を過去へさかのぼる推定（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), "",
         f"残高 {len(D)}日（{D[0].date()}〜）、実際の金額 {len(dv)}日（{dv[0].date()}〜{dv[-1].date()}）、{len(cols)}銘柄", ""]
    G.update(B={t: q.to_numpy()[a0:] for t, q in Q.items()}, vol=vol[a0:], p=p[a0:], dates=D[a0:], iv=iv - a0, V={t: v.to_numpy() for t, v in V.items()}, c=c[a0:], ok=tvn[iv] >= 1e8, fit=np.asarray(dv <= SPLIT))
    rng = np.random.default_rng(1)
    N = int(os.environ.get("NTRY", "160"))
    jobs = [(t, (float(10 ** rng.uniform(-2.2, .3)), float(rng.choice([.3, .5, .7, .85, 1.])), float(10 ** rng.uniform(.5, 2.7)), float(rng.choice([0, 0, 1, 2, 4, -1, -2])), float(rng.choice([0, 0, -.01, .01, -.02])))) for t in TY for _ in range(N)]
    best = {}
    keep = os.path.exists(PF) and "--fit" not in sys.argv   # 決め方は決めたものを使う（選び直すのは --fit のときだけ）
    if keep:
        PR0 = json.load(open(PF, encoding="utf-8"))
        jobs = [(t, tuple(PR0[t])) for t in TY]
    with Pool(os.cpu_count()) as pool:
        for rnd in range(1 if keep else 3):
            for t, prm, e1, e2, l in pool.imap_unordered(fit1, jobs):
                best.setdefault(t, []).append((l, prm, e1, e2))
            jobs = []
            for t in TY:   # 良かったもののまわりを探す
                best[t].sort(key=lambda z: z[0])
                for l, prm, *_ in best[t][:5]:
                    for _ in range(N // 16):
                        jobs.append((t, (prm[0] * float(np.exp(rng.normal(0, .3))), float(np.clip(prm[1] + rng.normal(0, .1), .1, 1.2)), prm[2] * float(np.exp(rng.normal(0, .4))), prm[3] + float(rng.normal(0, .7)), float(np.clip(prm[4] + rng.normal(0, .005), -.04, .04)))))
    PRM = {t: best[t][0][1] for t in TY}
    if not keep:
        json.dump(PRM, open(PF, "w"))
    R += ["## 選んだ決め方", "", "| 種類 | k・g・tau・w・b | ずれの中央値 合わせた9〜10月 | 確かめた11〜12月 |", "|---|---|---|---|"]
    for t in TY:
        l, prm, e1, e2 = best[t][0]
        R.append(f"| {TY[t][2]} | " + "・".join(f"{x:.3g}" for x in prm) + f" | {e1 * 100:.1f}% | {e2 * 100:.1f}% |")
    E = {t: CE.cohort(Q[t], vol, p, D, *PRM[t], std=t[1] == "S") for t in TY}

    def both(E, s, B=Q):
        n, m = B[s + "N"].to_numpy(), B[s + "S"].to_numpy()
        return np.where(n + m > 0, (np.nan_to_num(E[s + "N"]) * n + np.nan_to_num(E[s + "S"]) * m) / np.maximum(n + m, 1e-9), np.nan)
    ER, RE = {s: both(E, s) for s in "bs"}, {}
    for s in "bs":
        n, m = Q[s + "N"].to_numpy()[iv], Q[s + "S"].to_numpy()[iv]
        RE[s] = np.where(n + m > 0, (np.nan_to_num(V[s + "N"].to_numpy()) * n + np.nan_to_num(V[s + "S"].to_numpy()) * m) / np.maximum(n + m, 1e-9), np.nan)
        RE[s][RE[s] <= 0] = np.nan
        ER[s][ER[s] <= 0] = np.nan
    old = {s: K.cost((Q[s + "N"] + Q[s + "S"]).to_numpy(), vol, p, k) for s, k in (("b", .005), ("s", .002))}
    v75 = ((C * X["volume"]).rolling(75, min_periods=40).sum() / X["volume"].rolling(75, min_periods=40).sum()).to_numpy()[ip]
    ti = V["bN"].index

    def score(est, s, days):
        """est：実際のある日×銘柄。ずれ（建値の比）の中央値・90%点、株価との上下の一致、含み損10%以上の一致"""
        r, cc = RE[s][days], c[iv][days]
        bal = (Q[s + "N"].to_numpy() + Q[s + "S"].to_numpy())[iv][days] * cc
        m = (tvn[iv][days] >= 1e8) & np.isfinite(r) & np.isfinite(est) & (bal > 3e6)
        e = np.abs(np.log(est / r))[m]
        a, b = (cc / r - 1)[m], (cc / est - 1)[m]
        bad = a <= -.1 if s == "b" else a >= .1
        hat = b <= -.1 if s == "b" else b >= .1
        return f"{np.median(e) * 100:.1f}% | {np.quantile(e, .9) * 100:.1f}% | {np.mean((a > 0) == (b > 0)) * 100:.0f}% | {pd.Series(a).corr(pd.Series(b), method='spearman'):.2f} | {(bad & hat).sum() / max(hat.sum(), 1) * 100:.0f}% | {(bad & hat).sum() / max(bad.sum(), 1) * 100:.0f}% |"
    H = "ずれの中央値 | ずれの90%点 | 株価との上下の一致 | 損益率の順位相関 | 含み損10%以上と出た中で本当 | 本当の含み損10%以上を拾えた |"
    last = [int(np.where(ti <= w)[0][-1]) for w in pd.date_range("2026-11-06", ti[-1] + pd.Timedelta(days=6), freq="W-FRI") if (ti <= w).any()]
    last = sorted(set(last))
    R += ["", "## ① 銘柄別の答え合わせ（11〜12月の週末、売買代金1億円以上）", "", "| 残高 | 推定のしかた | " + H, "|---|---|" + "---|" * 6]
    for s, n in (("b", "買い"), ("s", "売り")):
        for nm, z in (("新しい推定（層に分ける）", ER[s][iv]), ("これまでの推定", old[s][iv]), ("75日の出来高加重平均", v75[iv])):
            R.append(f"| {n} | {nm} | " + score(z[last], s, last))
    # ② さかのぼり
    R += ["", "## ② さかのぼり（実際の値で過去の推定を直す）", "", "起点より前の週の、推定と実際のずれの中央値（買い／売り）", ""]
    wk = [int(np.where(ti <= w)[0][-1]) for w in pd.date_range("2026-09-25", ti[-1] + pd.Timedelta(days=6), freq="W-FRI")]
    wk = sorted(set(wk))
    LG = {s: np.log(RE[s] / ER[s][iv]) for s in "bs"}

    def back(s, a, rho, tgt):
        n = (ti[a] - ti[tgt]).days / 7
        d = np.nan_to_num(LG[s][a]) * rho ** n
        return ER[s][iv][tgt] * np.exp(d)
    RHO = {}
    aO = max(w for w in wk if ti[w] <= SPLIT)
    for s in "bs":
        z = []
        for rho in (0., .7, .8, .85, .9, .95, .98, 1.):
            e = [np.nanmedian(np.where(tvn[iv][w] >= 1e8, np.abs(np.log(back(s, aO, rho, w) / RE[s][w])), np.nan)) for w in wk if w < aO]
            z.append((float(np.mean(e)) if e else 9, rho))
        RHO[s] = min(z)[1]
    R += [f"ρ：買い {RHO['b']}・売り {RHO['s']}（10月末を起点に決めた）", "", "| 起点（12月末）から | 直さない 買い／売り | 直す 買い／売り |", "|---|---|---|"]
    aD = wk[-1]
    for w in reversed(wk[:-1]):
        g = lambda s, rho: np.nanmedian(np.where(tvn[iv][w] >= 1e8, np.abs(np.log(back(s, aD, rho, w) / RE[s][w])), np.nan)) * 100  # noqa: E731,B023
        R.append(f"| {round((ti[aD] - ti[w]).days / 7)}週前（{ti[w].date()}） | {g('b', 0.):.1f}%／{g('s', 0.):.1f}% | {g('b', RHO['b']):.1f}%／{g('s', RHO['s']):.1f}% |")
    R += ["", "| 12月末を起点に8〜13週前 | " + H, "|---|" + "---|" * 6]
    far = [w for w in wk if (ti[aD] - ti[w]).days >= 53]
    for s, n in (("b", "買い"), ("s", "売り")):
        for nm, rho in (("直さない", 0.), ("直す", RHO[s])):
            if far:
                R.append(f"| {n}・{nm} | " + score(np.array([back(s, aD, rho, w) for w in far]), s, far))
    # サイト用：公表が始まる前の2年分（当時の株数での値段。最初の実際の値で直す）。jquants_margin.publish が暗号化して置く
    FF = splits.factor(D, cols, splits.read()).to_numpy()
    k0, k1 = D.searchsorted(ti[0] - pd.Timedelta(days=760)), D.searchsorted(ti[0])
    wt = np.array([(ti[0] - d).days / 7 for d in D[k0:k1]])[:, None]
    P = {s: ER[s][k0:k1] * np.exp(np.nan_to_num(LG[s][0]) * RHO[s] ** wt) * FF[k0:k1] for s in "bs"}
    ds, est = [d.strftime("%y%m%d") for d in D[k0:k1]], {}
    r5 = lambda v: float(f"{v:.4g}") if np.isfinite(v) and v > 0 else None  # noqa: E731
    for j, cd in enumerate(cols):
        z = [[ds[i], r5(P["s"][i, j]), r5(P["b"][i, j])] for i in range(k1 - k0)]
        z = [q for q in z if q[1] or q[2]]
        if z:
            est[cd] = z
    json.dump(est, open(os.path.join(os.path.dirname(DIR), "est.json"), "w"), separators=(",", ":"))
    print("est codes", len(est), "days", k1 - k0, flush=True)
    # ③ 市場全体
    tot = pd.read_csv(glob.glob(os.path.join(K.ROOT, "research", "margin", "total_20260925_mtgk_*.csv"))[0], header=None, skiprows=1)
    tot[0] = pd.to_datetime(tot[0], errors="coerce", format="mixed")
    tot = tot.dropna(subset=[0]).set_index(0).apply(pd.to_numeric, errors="coerce")
    O = {"sN": (5, 6), "sS": (7, 8), "bN": (9, 10), "bS": (11, 12)}
    R += ["", "## ③ 市場全体の金額との比べ（推定の合計÷公表の合計。株価のある銘柄の株数の割合で割り戻し、年ごとの中央値と幅）", "", "| 年 | " + " | ".join(f"{TY[t][2]}（株数の割合）" for t in TY) + " |", "|---|" + "---|" * 4]
    J = [d for d in D if d in tot.index]
    ix = D.get_indexer(J)
    F0 = splits.factor(D, Q0["bN"].columns, splits.read())
    Z = {}
    for t in TY:
        q = Q[t].to_numpy()[ix]
        amt = np.nansum(q * np.nan_to_num(E[t][ix]), axis=1) / 1e6
        rs = (Q0[t] / F0)[cols].to_numpy()[ix] * np.isfinite(E[t][ix])
        cov = np.nansum(rs, axis=1) / 1e3 / tot.loc[J, O[t][0]].to_numpy()
        Z[t] = pd.DataFrame({"r": amt / tot.loc[J, O[t][1]].to_numpy(), "cov": cov}, index=pd.DatetimeIndex(J))
    for y in range(2017, 2027):
        L = []
        for t in TY:
            z = Z[t][Z[t].index.year == y]
            L.append(f"{z['r'].median():.3f}・{z['r'].quantile(.1):.3f}〜{z['r'].quantile(.9):.3f}（{z['cov'].median() * 100:.0f}%）" if len(z) else "—")
        R.append(f"| {y} | " + " | ".join(L) + " |")
    open(os.path.join(K.M5.OUT, "cost3_eval.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
