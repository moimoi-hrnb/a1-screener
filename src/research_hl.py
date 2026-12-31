"""安値の切り上げ（サイトの絞り込み「安値切り上げ」）の検証。形と区切りは計算の前に固定。

- 決め方は src/hl.py（Liquidity Pools と同じ山谷。谷の右の5本が出そろってから使う）
- 組：切り上げ／切り上げで谷を割っていない／2回以上続けて切り上げ・割っていない／切り上げたが谷を割った／切り下げ
- 重ね：VCS（今日の値・直近10日の最大）80以上、月足が上向き（月足パラボリックか月足MAクラウドの中心のどちらか。前の月まで）、上昇トレンド（src/vcsb.py）
- 全銘柄：売買代金の20日平均が日本1億円・米国1,000万ドル以上の日。翌日の寄りで買い、20・60営業日後の引けまで。差＝同じ日の対象銘柄の平均との差（％）。t は日ごとの合計で Newey–West。今も上場している銘柄だけなので、強い条件は甘く出る
- A1 の買う候補：research/ext_trades.json（今の売り方の損益。％）。差＝同じ月の合図の平均との差
- 使う決まり：全期間と 2020–26 が同じ向きで、どちらも |t|≥2 のものだけ「有利」と書く
出力：research/hl_eval.md
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A1  # noqa: E402
import hl as HL  # noqa: E402
import run as RUN  # noqa: E402
import vcsb as VB  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HZ = (20, 60)
PER = [("全期間", 2001, 2026), ("2001–14", 2001, 2014), ("2015–19", 2015, 2019), ("2020–26", 2020, 2026), ("2023–26", 2023, 2026)]
u = lambda z: z["k"] == 1  # noqa: E731
h = lambda z: u(z) & (z["br"] == 0)  # noqa: E731
GR = [("安値切り上げ", u), ("　谷を割っていない", h), ("　2回以上続けて・割っていない", lambda z: h(z) & (z["n"] >= 2)), ("　3回以上続けて・割っていない", lambda z: h(z) & (z["n"] >= 3)), ("　谷を割った", lambda z: u(z) & (z["br"] == 1)), ("安値切り下げ", lambda z: z["k"] == -1),
      ("月足が上向き", lambda z: z["mo"] == 1), ("VCS 今日80以上", lambda z: z["vc"] >= 80), ("VCS 10日の最大80以上", lambda z: z["vx"] >= 80), ("上昇トレンド", lambda z: z["up"] == 1),
      ("切り上げ（割っていない）＋月足", lambda z: h(z) & (z["mo"] == 1)), ("切り上げ（割っていない）＋上昇トレンド", lambda z: h(z) & (z["up"] == 1)), ("上昇トレンドで、それ以外", lambda z: ~h(z) & (z["up"] == 1)),
      ("切り上げ＋VCS 今日80以上", lambda z: u(z) & (z["vc"] >= 80)), ("VCS 今日80以上＋月足", lambda z: (z["vc"] >= 80) & (z["mo"] == 1)),
      ("3つとも（切り上げ・今日80以上・月足）", lambda z: u(z) & (z["vc"] >= 80) & (z["mo"] == 1)), ("3つとも（割っていない・今日80以上・月足）", lambda z: h(z) & (z["vc"] >= 80) & (z["mo"] == 1)), ("3つとも（割っていない・10日の最大80以上・月足）", lambda z: h(z) & (z["vx"] >= 80) & (z["mo"] == 1)),
      ("3つとも＋上昇トレンド", lambda z: h(z) & (z["vx"] >= 80) & (z["mo"] == 1) & (z["up"] == 1)),
      # 2回目（切り分け）：上昇トレンドの中で、どの条件が効いているか。VCS はサイトの絞り込みと同じ今日の値
      ("上昇トレンドの中：VCS 今日80以上", lambda z: (z["up"] == 1) & (z["vc"] >= 80)), ("上昇トレンドの中：VCS 今日80以上＋切り上げ", lambda z: (z["up"] == 1) & (z["vc"] >= 80) & h(z)),
      ("上昇トレンドの中：VCS 今日80以上で、切り上げでない", lambda z: (z["up"] == 1) & (z["vc"] >= 80) & ~h(z)), ("上昇トレンドの中：VCS 今日80以上＋月足", lambda z: (z["up"] == 1) & (z["vc"] >= 80) & (z["mo"] == 1)),
      ("上昇トレンドの中：3つとも（VCS は今日）", lambda z: (z["up"] == 1) & (z["vc"] >= 80) & h(z) & (z["mo"] == 1)), ("上昇トレンドの中：VCS 今日80未満", lambda z: (z["up"] == 1) & (z["vc"] < 80)),
      ("上昇トレンドでない：3つとも（VCS は今日）", lambda z: (z["up"] == 0) & (z["vc"] >= 80) & h(z) & (z["mo"] == 1)),
      ("上昇トレンドの中：3つとも・ADR 0.6%以上", lambda z: (z["up"] == 1) & (z["vc"] >= 80) & h(z) & (z["mo"] == 1) & (z["ad"] >= .6)), ("上昇トレンドの中：3つとも・ADR 0.6%未満（買収など）", lambda z: (z["up"] == 1) & (z["vc"] >= 80) & h(z) & (z["mo"] == 1) & (z["ad"] < .6))]


def feats(a):
    t, d = a
    try:
        d = d[d["volume"] > 0]
        d = d[~d.index.duplicated()]
        if len(d) < 300:
            return None
        k, n, _, br = HL.series(RUN.swing_points(d), d["low"].to_numpy(float))
        f = pd.DataFrame({"k": k, "n": n, "br": br.astype(int)}, index=d.index)
        vc = pd.Series(np.nan_to_num(np.asarray(RUN.vcs_series(d), float)), index=d.index)
        f["vc"], f["vx"] = vc, vc.rolling(10, min_periods=1).max()
        f["up"] = VB.parts(d)[1].astype(int)
        per = d.index.to_period("M")
        M = d.groupby(per).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
        ps = np.asarray(A1.ps_state(*(M[x].to_numpy(float) for x in ("high", "low", "close")))[0], float) if len(M) > 7 else np.zeros(len(M))
        cm = ((M["high"].rolling(6).mean() + M["low"].rolling(6).mean()) / 2).diff() > 0
        f["mo"] = pd.Series(((ps == 1) | cm.to_numpy()).astype(float), index=M.index).shift(1).reindex(per).fillna(0).to_numpy()
        c, o = d["close"].astype(float), d["open"].astype(float)
        f["ad"] = ((d["high"] / d["low"]).rolling(20).mean() - 1) * 100
        f["tv"] = (c * d["volume"]).rolling(20).mean()
        f["el"] = (np.arange(len(d)) >= 250) & ((c / c.shift(1) - 1).abs() < .6) & (d.index >= "2001-01-01")
        for q in HZ:
            r = (c.shift(-q) / o.shift(-1) - 1) * 100
            f[f"f{q}"] = r.where((r > -95) & (r < 400))
        f = f.astype("float32")
        f["date"] = d.index
        return t, f.reset_index(drop=True)
    except Exception as e:  # noqa: BLE001
        print("fail", t, e, file=sys.stderr)
        return None


def main():
    tr = json.load(open(os.path.join(ROOT, "research", "ext_trades.json")))
    L = ["# 安値切り上げの検証（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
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
                    ar.append(ag[t][["date", "ret"]].merge(f[["date", "k", "n", "br", "vc", "vx", "up", "mo", "ad"]], on="date"))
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
        print(m, len(D), flush=True)

        def st(z, q):
            z = z[z[f"x{q}"].notna()]
            if len(z) < 100:
                return f"—（{len(z)}）"
            mu = float(z[f"x{q}"].mean())
            dd = days[(days >= z["date"].min()) & (days <= z["date"].max())]
            e = (z[f"x{q}"] - mu).groupby(z["date"]).sum().reindex(dd, fill_value=0).to_numpy(float)
            v = (e ** 2).sum() + 2 * sum((1 - j / (q + 1)) * (e[j:] * e[:-j]).sum() for j in range(1, q + 1))
            return f"{mu:+.2f}（t{mu / (max(v, 1e-9) ** .5 / len(z)):+.1f}・勝{(z[f'f{q}'] > 0).mean() * 100:.0f}%・{len(z):,}）"
        hd = ["", "| 組 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]
        L += [f"## {'日本株' if m == 'jp' else '米国株'}（{len(D):,}銘柄日）", "", "全体の平均（％）：" + "、".join(f"{q}日 {D['f%d' % q].mean():+.2f}" for q in HZ), ""]
        for q in HZ:
            L += [f"**全銘柄：{q}営業日後**"] + hd
            for nm, fn in GR:
                z = D[fn(D)]
                L.append(f"| {nm} | " + " | ".join(st(z[z["y"].between(a, b)], q) for _, a, b in PER) + " |")
            L.append("")
        T = pd.concat(ar, ignore_index=True)
        T["ret"] = T["ret"].astype(float) * 100
        T["ym"], T["y"] = T["date"].dt.to_period("M"), T["date"].dt.year
        T["x"] = T["ret"] - T.groupby("ym")["ret"].transform("mean")

        def sa(z):
            if len(z) < 30:
                return f"—（{len(z)}）"
            mu = z["x"].mean()
            se = ((z["x"] - mu).groupby(z["ym"]).sum() ** 2).sum() ** .5 / len(z)
            return f"{mu:+.2f}（t{mu / max(se, 1e-9):+.1f}・平均{z['ret'].mean():+.1f}・勝{(z['ret'] > 0).mean() * 100:.0f}%・{len(z):,}）"
        L += [f"**A1 の買う候補（{len(T):,}回）：合図の日の状態**"] + hd
        for nm, fn in [("すべて", lambda z: z["k"] > -9)] + GR:
            z = T[fn(T)]
            L.append(f"| {nm} | " + " | ".join(sa(z[z["y"].between(a, b)]) for _, a, b in PER) + " |")
        L.append("")
        open(os.path.join(ROOT, "research", "hl_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
