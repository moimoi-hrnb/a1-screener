"""出来高の50日平均の向き（上向き・ヨコヨコ・下向き）で、その後の成績が変わるか。

「平均の線が上向き＝市場参加者が増えている＝株価が伸び続ける」が正しいかを確かめる。形と区切りは計算の前に固定：
- 対象：いまのサイトの銘柄。売買代金の20日平均が日本1億円・米国1,000万ドル以上の日だけ。今も上場している銘柄だけなので、成績そのものより「差」を見る
- 向き：出来高の50日平均（B24 の平均の線）を20営業日前と比べる。+10%以上＝上向き（うち+50%以上＝急な上向き）、−10%以下＝下向き、その間＝ヨコヨコ
- 場面：①すべての日 ②株価が上昇トレンドの日（src/vcsb.py の up：200日線の上で上向き、1年の高値から15%以内） ③上昇トレンドで、20日高値を終値で超えた最初の日 ④株価が200日線の下の日
- 翌日の寄りで買い、5・20・60・120営業日後の引けまで。差＝同じ日の対象銘柄すべての平均との差（％）
- 値上がりの勢いをそろえた差：出来高が増えるのは株価が大きく動いたあとなので、同じ日・直前60日の騰落が同じくらい（10等分）の銘柄どうしで比べる。出来高の向きだけの効き目はこちら
- t は日ごとの合計で、保有期間の重なりを Newey–West で直す。「変わる」と言うのは、全期間で |t|≥3、2001–14・2015–19・2020–26 の向きがすべて同じとき
出力：research/volslope_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vcsb as VB  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HZ = (5, 20, 60, 120)
PER = [("全期間", 2001, 2026), ("2001–14", 2001, 2014), ("2015–19", 2015, 2019), ("2020–26", 2020, 2026), ("2023–26", 2023, 2026)]


def feats(d, is_jp):
    d = d[(d["volume"] > 0)]
    d = d[~d.index.duplicated()]
    if len(d) < 300:
        return None
    o, h, c, v = (d[k].astype(float) for k in ("open", "high", "close", "volume"))
    a = v.rolling(50).mean()
    f = pd.DataFrame(index=d.index)
    _, up, tv = VB.parts(d)
    f["el"] = (tv >= (1e8 if is_jp else 1e7)) & (np.arange(len(d)) >= 250) & ((c / c.shift(1) - 1).abs() < .6)
    f["sl"] = (a / a.shift(20) - 1) * 100
    H = h.shift(1).rolling(20).max()
    f["up"] = up
    f["bo"] = (c > H) & ~(c.shift(1) > H.shift(1))
    f["dn"] = c < c.rolling(200).mean()
    f["p60"] = (c / c.shift(60) - 1) * 100
    e = o.shift(-1)
    for k in HZ:
        r = (c.shift(-k) / e - 1) * 100
        f[f"f{k}"] = r.where((r > -97) & (r < 900))
    return f


def frame(px, is_jp):
    fr = []
    for i, (t, d) in enumerate(px.items()):
        try:
            f = feats(d[d.index >= "1999-06-01"], is_jp)
        except Exception as e:  # noqa: BLE001
            print("fail", t, e)
            continue
        if f is None:
            continue
        f = f[f["el"] & (f.index >= "2001-01-01")].drop(columns="el")
        f = f.astype({k: "float32" for k in ["sl", "p60"] + [f"f{k}" for k in HZ]})
        f["date"], f["i"] = f.index, i
        fr.append(f.reset_index(drop=True))
    D = pd.concat(fr, ignore_index=True)
    D = D[D["sl"].notna() & D["p60"].notna()].reset_index(drop=True)
    D["y"] = D["date"].dt.year.astype("int16")
    D["q"] = (D.groupby("date")["p60"].rank(pct=True) * 10).clip(upper=9.999).astype("int8")
    for k in HZ:
        a, b = np.nanpercentile(D[f"f{k}"], [.1, 99.9])
        D[f"f{k}"] = D[f"f{k}"].clip(a, b)
        D[f"x{k}"] = D[f"f{k}"] - D.groupby("date")[f"f{k}"].transform("mean")
    return D


def report(D, name):
    days = pd.DatetimeIndex(np.sort(D["date"].unique()))

    def nw(s, k):
        e = s.reindex(days, fill_value=0).to_numpy(float)
        return max((e ** 2).sum() + 2 * sum((1 - j / (k + 1)) * (e[j:] * e[:-j]).sum() for j in range(1, k + 1)), 1e-12) ** .5

    def st(z, k, col="x"):
        z = z[z[f"{col}{k}"].notna()]
        if len(z) < 100:
            return f"—（{len(z)}）"
        mu = z[f"{col}{k}"].mean()
        t = mu / (nw((z[f"{col}{k}"] - mu).groupby(z["date"]).sum(), k) / len(z))
        return f"{mu:+.2f}（t{t:+.1f}・勝{(z[f'f{k}'] > 0).mean() * 100:.0f}%・{len(z):,}）"

    def dif(a, b, k, col="x"):
        a, b = a[a[f"{col}{k}"].notna()], b[b[f"{col}{k}"].notna()]
        if min(len(a), len(b)) < 100:
            return "—"
        ma, mb = a[f"{col}{k}"].mean(), b[f"{col}{k}"].mean()
        s = ((a[f"{col}{k}"] - ma).groupby(a["date"]).sum() / len(a)).sub((b[f"{col}{k}"] - mb).groupby(b["date"]).sum() / len(b), fill_value=0)
        return f"{ma - mb:+.2f}（t{(ma - mb) / nw(s, k):+.1f}）"

    L = [f"## {name}（{D['i'].nunique():,}銘柄・{len(D):,}銘柄日）", "",
         "全体の平均（％）：" + "、".join(f"{k}日 {D[f'f{k}'].mean():+.2f}・勝{(D[f'f{k}'].dropna() > 0).mean() * 100:.0f}%" for k in HZ), ""]
    cut = {"急な上向き（+50%以上）": lambda z: z["sl"] >= 50, "上向き（+10%以上、急な上向きを含む）": lambda z: z["sl"] >= 10,
           "ヨコヨコ（±10%未満）": lambda z: z["sl"].abs() < 10, "下向き（−10%以下）": lambda z: z["sl"] <= -10}
    for title, S in (("① すべての日", D), ("② 株価が上昇トレンドの日", D[D["up"]]), ("③ 上昇トレンドで20日高値を超えた日", D[D["up"] & D["bo"]]), ("④ 株価が200日線の下の日", D[D["dn"]])):
        S = S.copy()
        for k in HZ:   # 同じ日・直前60日の騰落が同じくらいの銘柄どうし（場面の中で）
            S[f"m{k}"] = S[f"f{k}"] - S.groupby(["date", "q"])[f"f{k}"].transform("mean")
        G = {n: S[g(S)] for n, g in cut.items()}
        u, y, w, s5 = G["上向き（+10%以上、急な上向きを含む）"], G["ヨコヨコ（±10%未満）"], G["下向き（−10%以下）"], G["急な上向き（+50%以上）"]
        L += [f"### {title}", "", "割合：" + "、".join(f"{n} {len(z) / max(len(S), 1) * 100:.0f}%" for n, z in G.items()) + "。直前60日の騰落の中央値：" + "、".join(f"{n.split('（')[0]} {z['p60'].median():+.1f}%" for n, z in G.items()), ""]
        for k in HZ:
            L += [f"**{k}営業日後**", "", "| 組 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
            P = lambda z: [z[z["y"].between(a, b)] for _, a, b in PER]  # noqa: E731
            for n, z in G.items():
                L.append(f"| {n} | " + " | ".join(st(q, k) for q in P(z)) + " |")
            for n, a, b in (("上向き − 下向き", u, w), ("上向き − ヨコヨコ", u, y), ("急な上向き − ヨコヨコ", s5, y)):
                L.append(f"| 差：{n} | " + " | ".join(dif(p, q, k) for p, q in zip(P(a), P(b))) + " |")
                L.append(f"| 勢いをそろえた差：{n} | " + " | ".join(dif(p, q, k, "m") for p, q in zip(P(a), P(b))) + " |")
            L.append("")
    return L


def main():
    import run as RUN
    L = ["# 出来高の50日平均の向きと、その後の成績（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(ROOT, "data", f"universe_{m}.csv"), dtype=str)
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        px = RUN.download(tk, period="max")
        D = frame(px, m == "jp")
        px = None
        print(m, len(D), flush=True)
        L += report(D, "日本株" if m == "jp" else "米国株")
        D = None
        open(os.path.join(ROOT, "research", "volslope_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
