"""波の番号（安値切り上げが第何波か）の検証。「第3波がいちばん期待値が高い」は本当か。形と区切りは計算の前に固定。

- 数え方は src/hl.py の number・waves（Liquidity Pools の価格ラベルの番号と同じ。切り下げた安値＝(0)、高値を切り上げるたびに (1)(3)(5)、そのあいだの切り上げた谷が (2)(4)(6)）
- 奇数＝上げの波（谷が決まってから。谷の5本後に分かる）、偶数＝押しの波。起点の谷を割ったら数えない。その日までに分かっていたことだけを使う
- ① 状態：その日が第何波かで分ける（サイトの絞り込みと同じ見方）　② 入り口：谷が決まった日（切り上げを確かめた最初の日）と、前の高値を終値で初めて超えた日
- 重ね：上昇トレンド・VCS 今日80以上・押しの深さ・週足の波・第4波の谷が第1波の高値より上か（エリオットの決まり）
- 全銘柄：売買代金の20日平均が日本1億円・米国1,000万ドル以上の日。翌日の寄りで買い、20・60営業日後の引けまで。差＝同じ日の対象銘柄の平均との差（％）。t は日ごとの合計で Newey–West。今も上場している銘柄だけなので、強い条件は甘く出る
- ③ 損切りつき：②の入り口で、起点の谷を割ったら損切り、60営業日で手じまい（費用0.2%）。1回の損益（％）と、損切り幅を1とした倍数（幅が1%未満は1%とみなす）
  追試（1回目の結果で、日本株の第3波の上抜けがいちばん大きく見えたあとに足した）：損切りつきの損益の差に t を付ける。同じ日の市場の動きを除くため、同じ日の対象銘柄の60営業日の平均を引いてから比べる。押しの深さ・損切り幅で分けても残るかも見る
- ④ A1 の買う候補：research/ext_trades.json（今の売り方の損益。％）。差＝同じ月の合図の平均との差
- 「いちばん良い」と書く決まり：第3波とほかの上げの波（第1・第5・第7以降）の差が、全期間と 2020–26 のどちらでもプラスで、どちらも t≥2
出力：research/wave_eval.md
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hl as HL  # noqa: E402
import run as RUN  # noqa: E402
import vcsb as VB  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HZ = (20, 60)
PER = [("全期間", 2001, 2026), ("2001–14", 2001, 2014), ("2015–19", 2015, 2019), ("2020–26", 2020, 2026), ("2023–26", 2023, 2026)]
w = lambda k: (lambda z: z["w"] == k)  # noqa: E731
w7 = lambda z: (z["w"] >= 7) & (z["w"] % 2 == 1)  # noqa: E731
w8 = lambda z: (z["w"] >= 6) & (z["w"] % 2 == 0)  # noqa: E731
WV = [("第1波", w(1)), ("第2波（押し）", w(2)), ("第3波", w(3)), ("第4波（押し）", w(4)), ("第5波", w(5)), ("第6波以降の押し", w8), ("第7波以降の上げ", w7), ("数えられない（起点割れ）", w(0))]
UPW = [WV[0], WV[2], WV[4], WV[6]]
AND = lambda f, g: (lambda z: f(z) & g(z))  # noqa: E731
GR = WV + [("第3波：前の高値を超える前", lambda z: (z["w"] == 3) & (z["x"] == 0)), ("第3波：前の高値を超えた", lambda z: (z["w"] == 3) & (z["x"] == 1)), ("第5波：前の高値を超えた", lambda z: (z["w"] == 5) & (z["x"] == 1)),
           ("第3波：押しが浅い（38%未満）", lambda z: (z["w"] == 3) & (z["r"] < .382)), ("第3波：押し38〜62%", lambda z: (z["w"] == 3) & z["r"].between(.382, .618)), ("第3波：押しが深い（62%超）", lambda z: (z["w"] == 3) & (z["r"] > .618)),
           ("第5波：谷が第1波の高値より上", lambda z: (z["w"] == 5) & (z["ov"] == 0)), ("第5波：谷が第1波の高値より下", lambda z: (z["w"] == 5) & (z["ov"] == 1))]
GR += [(n + "・上昇トレンド", AND(f, lambda z: z["up"] == 1)) for n, f in UPW] + [(n + "・上昇トレンドでない", AND(f, lambda z: z["up"] == 0)) for n, f in UPW]
GR += [(n + "・上昇トレンド・VCS 今日80以上", AND(f, lambda z: (z["up"] == 1) & (z["vc"] >= 80))) for n, f in UPW]
GR += [("週足で" + n, lambda z, f=f: f({"w": z["ww"]})) for n, f in WV]
GR += [("週足で第3波・日足でも第3波", lambda z: (z["ww"] == 3) & (z["w"] == 3)), ("週足で第3波・上昇トレンド", lambda z: (z["ww"] == 3) & (z["up"] == 1)), ("週足で第5波・上昇トレンド", lambda z: (z["ww"] == 5) & (z["up"] == 1)), ("週足で第1波・上昇トレンド", lambda z: (z["ww"] == 1) & (z["up"] == 1))]


def wv(d):
    return HL.waves(HL.swing_points(d), *(d[k].to_numpy(float) for k in ("high", "low", "close")))


def feats(a):
    t, d = a
    try:
        d = d[d["volume"] > 0]
        d = d[~d.index.duplicated()]
        if len(d) < 300:
            return None
        W = wv(d)
        f = pd.DataFrame({"w": W["w"], "x": W["x"].astype(int), "r": W["r"]}, index=d.index)
        ww, tp, b, vl = W["w"], W["top"], W["b"], W["v"]
        # 第1波の高値＝第2波に入ったときの前の高値。第4波の谷がそれより下なら重なり（エリオットの決まりに合わない）
        t1 = pd.Series(np.where(ww == 2, tp, np.nan)).ffill().to_numpy()
        f["ov"] = np.where(ww == 5, (vl < t1).astype(int), -1)
        f["vc"] = np.nan_to_num(np.asarray(RUN.vcs_series(d), float))
        f["up"] = VB.parts(d)[1].astype(int)
        g = d.groupby(d.index.to_period("W-FRI")).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
        f["ww"] = pd.Series(wv(g)["w"].astype(float), index=g.index).shift(1).reindex(d.index.to_period("W-FRI")).fillna(0).to_numpy()   # 前の週まで
        c, o = d["close"].astype(float), d["open"].astype(float)
        tv = (c * d["volume"]).rolling(20).mean()
        f["tv"] = tv
        f["el"] = (np.arange(len(d)) >= 250) & ((c / c.shift(1) - 1).abs() < .6) & (d.index >= "2001-01-01")
        for q in HZ:
            r = (c.shift(-q) / o.shift(-1) - 1) * 100
            f[f"f{q}"] = r.where((r > -95) & (r < 400))
        # 入り口：1＝谷が決まった日、2＝前の高値を初めて終値で超えた日（同じ起点につき1回ずつ）
        n = len(d)
        odd = (ww % 2 == 1)
        e1 = odd & (np.r_[-1, b[:-1]] != b)
        e2 = np.zeros(n, bool)
        seen = set()
        for i in np.where(odd & W["x"])[0]:
            if b[i] not in seen:
                seen.add(b[i])
                e2[i] = True
        seen = set()
        for i in np.where(e1)[0]:
            if b[i] in seen:
                e1[i] = False
            seen.add(b[i])
        f["e1"], f["e2"] = e1.astype(int), e2.astype(int)
        O, L, C = o.to_numpy(), d["low"].to_numpy(float), c.to_numpy()
        for k in ("st", "sr"):
            f[k] = np.nan
        st, sr = np.full(n, np.nan), np.full(n, np.nan)
        for i in np.where((e1 | e2) & f["el"].to_numpy())[0]:
            if i + 60 >= n:
                continue
            ep, s = O[i + 1], vl[i]
            if not ep > s:
                st[i], sr[i] = np.nan, np.nan      # 寄りですでに割っていたら買わない
                continue
            k = np.where(L[i + 1:i + 61] < s)[0]
            p = min(O[i + 1 + k[0]], s) if len(k) and k[0] else s if len(k) else C[i + 60]
            st[i] = (p / ep - 1) * 100 - .2
            sr[i] = st[i] / max((1 - s / ep) * 100, 1.0)
        f["st"], f["sr"] = np.where((st > -95) & (st < 400), st, np.nan), np.clip(sr, -5, 40)
        f = f.astype("float32")
        f["date"] = d.index
        return t, f.reset_index(drop=True)
    except Exception as e:  # noqa: BLE001
        print("fail", t, repr(e), file=sys.stderr)
        return None


def main():
    tr = json.load(open(os.path.join(ROOT, "research", "ext_trades.json")))
    L = ["# 波の番号（第何波か）の検証（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(ROOT, "data", f"universe_{m}.csv"), dtype=str)
        A = pd.DataFrame(tr[m])
        A["date"] = pd.to_datetime(A["date"])
        ag = dict(tuple(A.groupby("tic")))
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        px = RUN.download(sorted(set(tk) | set(ag)), period="max")
        fr, ar = [], []
        with Pool() as pool:
            for r in pool.imap_unordered(feats, list(px.items()), chunksize=8):
                if r is None:
                    continue
                t, f = r
                if t in ag:
                    ar.append(ag[t][["date", "ret"]].merge(f[["date", "w", "x", "r", "ov", "vc", "up", "ww"]], on="date"))
                fr.append(f[(f["el"] > 0) & (f["tv"] >= (1e8 if m == "jp" else 1e7))].drop(columns=["el", "tv"]))
        px = None
        D = pd.concat(fr, ignore_index=True)
        fr = None
        D["y"] = D["date"].dt.year.astype("int16")
        for q in HZ:
            a, b = np.nanpercentile(D[f"f{q}"], [.1, 99.9])
            D[f"f{q}"] = D[f"f{q}"].clip(a, b)
            D[f"x{q}"] = D[f"f{q}"] - D.groupby("date")[f"f{q}"].transform("mean")
        days = pd.DatetimeIndex(np.sort(D["date"].unique()))
        D["d"] = days.searchsorted(D["date"]).astype("int32")
        print(m, len(D), flush=True)

        def nw(e, q):
            return (e ** 2).sum() + 2 * sum((1 - j / (q + 1)) * (e[j:] * e[:-j]).sum() for j in range(1, min(q + 1, len(e))))

        def st(z, q):
            z = z[z[f"x{q}"].notna()]
            if len(z) < 100:
                return f"—（{len(z)}）"
            v = z[f"x{q}"].to_numpy(float)
            mu = v.mean()
            e = np.bincount(z["d"] - z["d"].min(), weights=v - mu)
            return f"{mu:+.2f}（t{mu / (max(nw(e, q), 1e-9) ** .5 / len(z)):+.1f}・勝{(z[f'f{q}'] > 0).mean() * 100:.0f}%・{len(z):,}）"

        def df(z1, z2, q):
            z1, z2 = z1[z1[f"x{q}"].notna()], z2[z2[f"x{q}"].notna()]
            if min(len(z1), len(z2)) < 100:
                return "—"
            a, b = z1[f"x{q}"].to_numpy(float), z2[f"x{q}"].to_numpy(float)
            e = np.bincount(z1["d"], weights=(a - a.mean()) / len(a), minlength=len(days)) - np.bincount(z2["d"], weights=(b - b.mean()) / len(b), minlength=len(days))
            return f"{a.mean() - b.mean():+.2f}（t{(a.mean() - b.mean()) / max(nw(e, q), 1e-12) ** .5:+.1f}）"
        hd = ["", "| 組 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
        cut = lambda z: [z[z["y"].between(a, b)] for _, a, b in PER]  # noqa: E731
        L += [f"## {'日本株' if m == 'jp' else '米国株'}（{len(D):,}銘柄日）", "", "全体の平均（％）：" + "、".join(f"{q}日 {D['f%d' % q].mean():+.2f}" for q in HZ), ""]
        for q in HZ:
            L += [f"**① その日の波：{q}営業日後の差**"] + hd
            for nm, fn in GR:
                L.append(f"| {nm} | " + " | ".join(st(z, q) for z in cut(D[fn(D)])) + " |")
            L.append("")
        EN = [("谷が決まった日", "e1"), ("前の高値を超えた日", "e2")]
        for q in HZ:
            L += [f"**② 入り口：{q}営業日後の差**"] + hd
            for en, k in EN:
                for nm, fn in UPW:
                    if k == "e2" and nm == "第1波":
                        continue
                    for s, g in (("", None), ("・上昇トレンド", 1)):
                        z = D[(D[k] == 1) & fn(D) & (True if g is None else D["up"] == 1)]
                        L.append(f"| {en}：{nm}{s} | " + " | ".join(st(c, q) for c in cut(z)) + " |")
            L.append("")
        L += ["**第3波 − ほかの上げの波（20・60営業日後の差の差）**"] + hd
        for q in HZ:
            for lab, base in (("その日の波", D["w"] > 0), ("その日の波・上昇トレンド", D["up"] == 1), ("谷が決まった日", D["e1"] == 1), ("前の高値を超えた日", D["e2"] == 1)):
                Z = D[base]
                for nm, fn in (UPW[0], UPW[2], UPW[3]):
                    if lab.startswith("前の高値") and nm == "第1波":
                        continue
                    L.append(f"| {q}日・{lab}：第3波−{nm} | " + " | ".join(df(a, b, q) for a, b in zip(cut(Z[Z["w"] == 3]), cut(Z[fn(Z)]))) + " |")
        L.append("")

        def ss(z):
            z = z[z["st"].notna()]
            if len(z) < 100:
                return f"—（{len(z)}）"
            return f"{z['st'].mean():+.2f}%・{z['sr'].mean():+.2f}倍・勝{(z['st'] > 0).mean() * 100:.0f}%（{len(z):,}）"
        L += ["**③ 損切りつき（起点の谷を割ったら損切り・60営業日）：1回の損益・損切り幅の何倍か**"] + hd
        for en, k in EN:
            for nm, fn in UPW:
                if k == "e2" and nm == "第1波":
                    continue
                for s, g in (("", None), ("・上昇トレンド", 1)):
                    z = D[(D[k] == 1) & fn(D) & (True if g is None else D["up"] == 1)]
                    L.append(f"| {en}：{nm}{s} | " + " | ".join(ss(c) for c in cut(z)) + " |")
        L.append("")
        # 追試：損切りつきの差
        D["sx"] = D["st"] - D.groupby("date")["f60"].transform("mean")

        def ds(z1, z2, k="sx"):
            z1, z2 = z1[z1[k].notna()], z2[z2[k].notna()]
            if min(len(z1), len(z2)) < 100:
                return "—"
            a, b = z1[k].to_numpy(float), z2[k].to_numpy(float)
            e = np.bincount(z1["d"], weights=(a - a.mean()) / len(a), minlength=len(days)) - np.bincount(z2["d"], weights=(b - b.mean()) / len(b), minlength=len(days))
            return f"{a.mean() - b.mean():+.2f}（t{(a.mean() - b.mean()) / max(nw(e, 60), 1e-12) ** .5:+.1f}）"
        L += ["**③の追試：損切りつきの損益の差（第3波 − ほかの波。同じ日の市場の平均を引いたもの）**"] + hd
        for en, k in EN:
            for s, U in (("", True), ("・上昇トレンド", D["up"] == 1), ("・上昇トレンドでない", D["up"] == 0)):
                Z = D[(D[k] == 1) & U]
                for nm, fn in (UPW[0], UPW[2], UPW[3], ("ほかの上げの波すべて", lambda z: (z["w"] != 3) & (z["w"] % 2 == 1))):
                    if k == "e2" and nm == "第1波":
                        continue
                    L.append(f"| {en}{s}：第3波−{nm} | " + " | ".join(ds(a, b) for a, b in zip(cut(Z[Z["w"] == 3]), cut(Z[fn(Z)]))) + " |")
        Z = D[(D["e2"] == 1) & (D["up"] == 1)]
        for nm, fn in (("押し38%未満", lambda z: z["r"] < .382), ("押し38〜62%", lambda z: z["r"].between(.382, .618)), ("押し62%超", lambda z: z["r"] > .618)):
            q = Z[fn(Z)]
            L.append(f"| 前の高値を超えた日・上昇トレンド・{nm}：第3波−第5波以降 | " + " | ".join(ds(a, b) for a, b in zip(cut(q[q["w"] == 3]), cut(q[q["w"] >= 5]))) + " |")
        L.append("")
        T = pd.concat(ar, ignore_index=True)
        T["ret"] = T["ret"].astype(float) * 100
        T["ym"], T["y"] = T["date"].dt.to_period("M"), T["date"].dt.year
        T["x_"] = T["ret"] - T.groupby("ym")["ret"].transform("mean")

        def sa(z):
            if len(z) < 30:
                return f"—（{len(z)}）"
            mu = z["x_"].mean()
            se = ((z["x_"] - mu).groupby(z["ym"]).sum() ** 2).sum() ** .5 / len(z)
            return f"{mu:+.2f}（t{mu / max(se, 1e-9):+.1f}・平均{z['ret'].mean():+.1f}・勝{(z['ret'] > 0).mean() * 100:.0f}%・{len(z):,}）"
        L += [f"**④ A1 の買う候補（{len(T):,}回）：合図の日の波**"] + hd
        for nm, fn in [("すべて", lambda z: z["w"] > -9)] + GR:
            L.append(f"| {nm} | " + " | ".join(sa(z) for z in cut(T[fn(T)])) + " |")
        L.append("")
        open(os.path.join(ROOT, "research", "wave_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
