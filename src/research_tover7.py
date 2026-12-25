"""B24 に取り入れる2つの候補の詰め：①「細り」を値段の位置で分ける ②「寄らずS高」の銘柄ごとの実績。日本株。

① 細り＝出来高の20日平均が120日平均の0.7倍以下。位置＝60日の高値・安値の範囲のどこか。安い（45%以下）・まん中・高い（75%以上）
  全銘柄との差（同じ日）と、同じ日・同じ位置で細っていない銘柄との差。後のほうで「細りそのもの」の効き目が分かる。翌日の寄りで買う
  決め方（先に決めた）：60営業日後の「同じ位置で細っていない銘柄との差」が、全期間で誤差の2倍以上マイナス、かつ 2020–22 と 2023–26 もマイナスの位置だけ注意を残す
② S高のおよその代わり＝+14%以上で高値引け（売買代金の20日平均1000万円以上）。夜間＝引け→翌朝の寄り、日中＝翌日の寄り→引け。±40%で切る
  B2 の行は「過去10年のその銘柄の中央値」を出すので、中央値で、過去3回以上・5回以上の両方を見る
  決め方（先に決めた）：過去の中央値がプラスの銘柄とそれ以外の差が、全期間で誤差の3倍以上、4期間とも同じ向きなら、銘柄ごとの実績を出す価値がある
  注意：S高で張り付いた引けでは、ふつう買えない。持っている人が翌朝まで持つかの目安
出力：research/tover7_summary.md
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_tover as T1  # noqa: E402
import research_tover6 as T6  # noqa: E402
import research_volume as RV  # noqa: E402

PER = T1.PER


def thin(C, O, H, L, V, floor=1e8):
    ok = np.array(((C * V).rolling(20, min_periods=14).mean() >= floor) & V.notna() & C.rolling(200, min_periods=150).mean().notna() & C.shift(1).notna() & (C.index.year >= 2008)[:, None])
    t = T1.Test(C, O, ok)
    th = (V.rolling(20, min_periods=12).mean() / V.rolling(120, min_periods=72).mean() <= .7).to_numpy()[ok]
    hi, lo = H.rolling(60).max(), L.rolling(60).min()
    ps = ((C - lo) / (hi - lo).where(hi > lo)).to_numpy()[ok]
    band = np.where(ps <= .45, 0, np.where(ps >= .75, 2, 1))
    band[~np.isfinite(ps)] = 3
    R = []
    for h in (20, 60):
        y, w, v = t.y[h]
        R += [f"## ① 細り × 値段の位置・{h}営業日後", "", "| 位置 | 割合 | 比べる相手 | " + " | ".join(p[0] for p in PER) + " | 勝率の差 全期間 | 勝率の差 2023–26 | 判定 |", "|---|---|---|" + "---|" * 8]
        for b, nm in enumerate(("安い（45%以下）", "まん中", "高い（75%以上）")):
            s, o = v & th & (band == b), v & ~th & (band == b)
            nn = np.bincount(t.di[o], minlength=t.n)
            ex = lambda z: z - (np.bincount(t.di[o], weights=z[o], minlength=t.n) / np.maximum(nn, 1))[t.di]  # noqa: B023,E731
            for lab, a, c, g in (("全銘柄", y, w, s), ("同じ位置で細っていない銘柄", ex(y), ex(w), s & (nn[t.di] >= 10))):
                st = lambda z, p, q: RV.stat(z[k], t.mm[k]) if (k := g & (t.yy >= p) & (t.yy < q)).any() else None  # noqa: B023,E731
                x = [st(a, p, q) for _, p, q in PER]
                good = lab != "全銘柄" and all(x) and x[-1][0] <= -2 * x[-1][1] and x[2][0] < 0 and x[3][0] < 0
                R.append(f"| {nm} | {s.sum() / v.sum() * 100:.1f}% | {lab} | " + " | ".join(RV.fm(i) for i in x) + f" | {RV.fm(st(c, 2008, 2027))} | {RV.fm(st(c, 2023, 2027))} | {('—' if lab == '全銘柄' else '**残す**' if good else '外す') if h == 60 else '（60日で決める）'} |")
        R.append("")
    return R


def limit(C, O, H, L, V):
    f = RV.fm
    lu = ((C / C.shift(1) - 1 >= .14) & (C >= H * .9999)).to_numpy() & np.array((C * V).rolling(20, min_periods=14).mean() >= 1e7)
    one = (H <= L * 1.0001).to_numpy()
    ov, dy = np.clip((O.shift(-1) / C - 1).to_numpy() * 100, -40, 40), np.clip((C.shift(-1) / O.shift(-1) - 1).to_numpy() * 100, -40, 40)
    ev = []
    for j in range(C.shape[1]):
        ii = np.nonzero(lu[:, j] & np.isfinite(ov[:, j]) & np.isfinite(dy[:, j]))[0]
        for n, i in enumerate(ii):
            p = ii[:n]
            p = p[p >= i - 2450]
            ev.append((C.index[i].year, (C.index[i].year - 2000) * 12 + C.index[i].month, ov[i, j], dy[i, j], one[i, j], len(p), np.median(ov[p, j]) if len(p) else np.nan, np.median(dy[p, j]) if len(p) else np.nan))
    E = pd.DataFrame(ev, columns=["yr", "mm", "ov", "dy", "one", "n", "po", "pd"])
    G = {"ぜんぶ": E.n >= 0, "一本値": E.one, "一本値でない": ~E.one, "過去3回以上・夜間の中央値がプラス": (E.n >= 3) & (E.po > 0), "過去3回以上・0以下": (E.n >= 3) & (E.po <= 0), "過去3回未満": E.n < 3,
         "一本値でない・過去の中央値プラス": ~E.one & (E.n >= 3) & (E.po > 0), "一本値でない・過去の中央値0以下": ~E.one & (E.n >= 3) & (E.po <= 0)}
    R = ["## ② S高の翌日", "", "| 区分 | 期間 | 回数 | 夜間 平均 | 夜間 中央値 | 夜間プラス | 日中 平均 | 日中 中央値 | 日中プラス |", "|---|---|---|---|---|---|---|---|---|"]
    for k, m in G.items():
        for nm, a, b in PER:
            if nm not in ("全期間", "2023–26"):
                continue
            q = E[m & (E.yr >= a) & (E.yr < b)]
            if len(q) >= 100:
                R.append(f"| {k} | {nm} | {len(q):,} | {f(RV.stat(q.ov.to_numpy(), q.mm.to_numpy()))} | {q.ov.median():+.1f} | {(q.ov > 0).mean() * 100:.0f}% | {f(RV.stat(q.dy.to_numpy(), q.mm.to_numpy()))} | {q.dy.median():+.1f} | {(q.dy > 0).mean() * 100:.0f}% |")
    R += ["", "### 過去の中央値がプラスの銘柄 − それ以外", "", "| 見るもの | 過去の回数 | 当日 | " + " | ".join(p[0] for p in PER) + " | 判定 |", "|---|---|---|" + "---|" * 6]
    for c, p, nm in (("ov", "po", "夜間"), ("dy", "pd", "日中")):
        for k in (3, 5):
            for d, dm in (("ぜんぶ", E.n >= 0), ("一本値でない", ~E.one)):
                x = []
                for _, a, b in PER:
                    q = E[dm & (E.n >= k) & (E.yr >= a) & (E.yr < b)]
                    u, z = q[q[p] > 0], q[q[p] <= 0]
                    x.append(T6.two((u[c].to_numpy(), u.mm.to_numpy()), (z[c].to_numpy(), z.mm.to_numpy()), None))
                good = all(x) and abs(x[-1][0]) >= 3 * x[-1][1] and len({np.sign(i[0]) for i in x}) == 1
                R.append(f"| {nm} | {k}回以上 | {d} | " + " | ".join("—" if not i else f"{i[0]:+.2f}±{i[1]:.2f}" for i in x) + f" | {'**価値あり**' if good else 'はっきりしない'} |")
    return R


def main():
    from research_margin4 import dl_all
    u = pd.read_csv(os.path.join(RV.ROOT, "data", "universe_jp.csv"), dtype=str).dropna(subset=["code"]).drop_duplicates("code")
    F = [x.astype("float64") for x in RV.frames(dl_all(sorted(u["code"] + ".T")))]
    R = ["# 細りと寄らずS高の詰め（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""] + thin(*F) + limit(*F)
    open(os.path.join(RV.OUT, "tover7_summary.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
