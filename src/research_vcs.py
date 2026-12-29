"""VCS（縮みの点数。高いほど縮んでいる）が高くなったあと、下がり始めた（＝縮みが解けて動き出した）銘柄の期待値。

形と区切りは計算の前に固定：
- 対象：いまのサイトの銘柄。売買代金の20日平均が日本1億円・米国1,000万ドル以上の日だけ。今も上場している銘柄だけなので、成績そのものより「差」を見る
- 縮み：前の日までの10日間の VCS の最大が70以上（比べる相手は40未満）
- 解けた日：その日の VCS が、10日間の最大から20以上下がった最初の日（前の日はまだ20以上下がっていない）
- 向き：その日の終値が、前の日までの10日間の高値を超えた＝上に／安値を割った＝下に／どちらでもない＝中
- 上に抜けただけの日との比べ：10日高値を終値で超えた日（前の日は超えていない）を、縮みの強さ（VCS の最大）で分ける
- 翌日の寄りで買い、5・20・60営業日後の引けまで。差＝同じ日の対象銘柄すべての平均との差（％）。t は日ごとの合計で、保有期間の重なりを Newey–West で直す
出力：research/vcs_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as RUN  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HZ = (5, 20, 60)
PER = [("全期間", 2001, 2026), ("2001–14", 2001, 2014), ("2015–19", 2015, 2019), ("2020–26", 2020, 2026), ("2023–26", 2023, 2026)]


def feats(d, is_jp):
    d = d[(d["volume"] > 0)]
    d = d[~d.index.duplicated()]
    if len(d) < 300:
        return None
    o, h, lo, c, v = (d[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    vc = pd.Series(RUN.vcs_series(d), index=d.index)
    mx = vc.shift(1).rolling(10).max()
    mx0 = vc.rolling(10).max()
    dn = (mx - vc) >= 20
    H, L = h.shift(1).rolling(10).max(), lo.shift(1).rolling(10).min()
    f = pd.DataFrame(index=d.index)
    tv = (c * v).rolling(20).mean()
    f["el"] = (tv >= (1e8 if is_jp else 1e7)) & (np.arange(len(d)) >= 250) & ((c / c.shift(1) - 1).abs() < .6)
    f["vc"], f["mx"], f["mx0"] = vc, mx, mx0
    f["rel"] = dn & ~dn.shift(1, fill_value=False)
    f["dir"] = np.where(c > H, 1, np.where(c < L, -1, 0))
    f["bo"] = (c > H) & ~(c.shift(1) > H.shift(1))
    f["vr"] = v / v.shift(1).rolling(20).mean()
    m200 = c.rolling(200).mean()
    f["up"] = (c > m200) & (m200 > m200.shift(20)) & (c >= h.rolling(250).max() * .85)
    e = o.shift(-1)
    for k in HZ:
        r = (c.shift(-k) / e - 1) * 100
        f[f"f{k}"] = r.where((r > -95) & (r < 400))
    return f


def main():
    L = ["# VCS が高くなったあとの下がり（縮みが解けた日）の検証（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(ROOT, "data", f"universe_{m}.csv"), dtype=str)
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        px = RUN.download(tk, period="max")
        fr = []
        for i, (t, d) in enumerate(px.items()):
            try:
                f = feats(d[d.index >= "1999-06-01"], m == "jp")
            except Exception as e:  # noqa: BLE001
                print("fail", t, e)
                continue
            if f is None:
                continue
            f = f[f["el"] & (f.index >= "2001-01-01")].drop(columns="el")
            f = f.astype({k: "float32" for k in ("vc", "mx", "mx0", "vr", "f5", "f20", "f60")})
            f["date"] = f.index
            f["i"] = i
            fr.append(f.reset_index(drop=True))
        px = None
        D = pd.concat(fr, ignore_index=True)
        fr = None
        D["y"] = D["date"].dt.year.astype("int16")
        for k in HZ:
            a, b = np.nanpercentile(D[f"f{k}"], [.1, 99.9])
            D[f"f{k}"] = D[f"f{k}"].clip(a, b)
            D[f"x{k}"] = D[f"f{k}"] - D.groupby("date")[f"f{k}"].transform("mean")
        print(m, len(D), flush=True)
        days = pd.DatetimeIndex(np.sort(D["date"].unique()))

        def st(z, k):
            z = z[z[f"x{k}"].notna()]
            if len(z) < 100:
                return f"—（{len(z)}）"
            mu = z[f"x{k}"].mean()
            dd = days[(days >= z["date"].min()) & (days <= z["date"].max())]
            e = (z[f"x{k}"] - mu).groupby(z["date"]).sum().reindex(dd, fill_value=0).to_numpy(float)
            v = (e ** 2).sum() + 2 * sum((1 - j / (k + 1)) * (e[j:] * e[:-j]).sum() for j in range(1, k + 1))
            return f"{mu:+.2f}（t{mu / (max(v, 1e-9) ** .5 / len(z)):+.1f}・勝{(z[f'f{k}'] > 0).mean() * 100:.0f}%・{len(z):,}）"

        def dif(a, b, k):
            """2つの組の差と t（日ごとの合計から）"""
            a, b = a[a[f"x{k}"].notna()], b[b[f"x{k}"].notna()]
            if min(len(a), len(b)) < 100:
                return "—"
            ma, mb = a[f"x{k}"].mean(), b[f"x{k}"].mean()
            e = ((a[f"x{k}"] - ma).groupby(a["date"]).sum().reindex(days, fill_value=0) / len(a) - (b[f"x{k}"] - mb).groupby(b["date"]).sum().reindex(days, fill_value=0) / len(b)).to_numpy(float)
            v = (e ** 2).sum() + 2 * sum((1 - j / (k + 1)) * (e[j:] * e[:-j]).sum() for j in range(1, k + 1))
            return f"{ma - mb:+.2f}（t{(ma - mb) / max(v, 1e-12) ** .5:+.1f}）"

        def tab(title, rows, difs=()):
            for k in HZ:
                L.extend([f"**{title}：{k}営業日後**", "", "| 組 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)])
                for n, z in rows:
                    L.append(f"| {n} | " + " | ".join(st(z[z["y"].between(a, b)], k) for _, a, b in PER) + " |")
                for n, p, q in difs:
                    L.append(f"| 差：{n} | " + " | ".join(dif(p[p["y"].between(a, b)], q[q["y"].between(a, b)], k) for _, a, b in PER) + " |")
                L.append("")
        L += [f"## {'日本株' if m == 'jp' else '米国株'}（{D['i'].nunique():,}銘柄・{len(D):,}銘柄日）", "",
              "全体の平均（％）：" + "、".join(f"{k}日 {D['f%d' % k].mean():+.2f}・勝{(D['f%d' % k].dropna() > 0).mean() * 100:.0f}%" for k in HZ), ""]
        hi = D["mx"] >= 70
        R, B = D[D["rel"] & hi], D[D["bo"]]
        tab("縮んでいる間と、解けた日", [("VCS が70以上（まだ縮んでいる）", D[D["vc"] >= 70]), ("VCS が80以上（まだ縮んでいる）", D[D["vc"] >= 80]), ("解けた日（向きを問わない）", R), ("　上に解けた", R[R["dir"] == 1]), ("　中で解けた", R[R["dir"] == 0]), ("　下に解けた", R[R["dir"] == -1]),
                                        ("　最大80以上から上に", R[(R["dir"] == 1) & (R["mx"] >= 80)])],
            [("上に解けた − まだ縮んでいる", R[R["dir"] == 1], D[D["vc"] >= 70])])
        U = B[B["up"]]
        g = lambda q, a, b: q[(q["mx"] >= a) & (q["mx"] < b)]  # noqa: E731
        tab("10日高値を上に抜けた日を、直前の縮みで分ける", [("すべて", B), ("最大40未満（縮んでいない）", g(B, -1, 40)), ("40〜59", g(B, 40, 60)), ("60〜69", g(B, 60, 70)), ("70〜79", g(B, 70, 80)), ("80以上", g(B, 80, 999))],
            [("70以上 − 40未満", g(B, 70, 999), g(B, -1, 40))])
        tab("同じ（上昇トレンド：200日線の上で上向き、1年の高値から15%以内）", [("すべて", U), ("最大40未満（縮んでいない）", g(U, -1, 40)), ("40〜59", g(U, 40, 60)), ("60〜69", g(U, 60, 70)), ("70〜79", g(U, 70, 80)), ("80以上", g(U, 80, 999)),
             ("70以上 × 出来高1.5倍以上", g(U, 70, 999)[lambda z: z["vr"] >= 1.5]), ("70以上 × 出来高1.5倍未満", g(U, 70, 999)[lambda z: z["vr"] < 1.5]), ("40未満 × 出来高1.5倍以上", g(U, -1, 40)[lambda z: z["vr"] >= 1.5]), ("上昇トレンドで、まだ縮んでいる（VCS 70以上）", D[D["up"] & (D["vc"] >= 70)])],
            [("70以上 − 40未満", g(U, 70, 999), g(U, -1, 40)), ("出来高1.5倍以上どうし 70以上 − 40未満", g(U, 70, 999)[lambda z: z["vr"] >= 1.5], g(U, -1, 40)[lambda z: z["vr"] >= 1.5])])
        open(os.path.join(ROOT, "research", "vcs_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
