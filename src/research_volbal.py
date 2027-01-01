"""大きい出来高と、買い・売りのポケットピボットの「偏り」「値段の節目」で、その後の成績が分かれるか。

1日ずつの印・2日連続・上げ下げの出来高の比（U/D）は、前の検証で効き目が無かった。ここでは、まだ確かめていない使い方だけを見る。計算の前に固定：
- 対象：いまのサイトの銘柄。売買代金の20日平均が日本1億円・米国1,000万ドル以上の日だけ（今も上場している銘柄だけなので「差」を見る）
- 青＝買いのポケットピボット（上げた日の出来高が、直前10日のどの下げの日よりも多い）、紫＝その逆。大商い＝50日平均の1.5倍以上。B24 と同じ式
- ①偏り：直近N日の 青−紫、大商いの上げ−下げ の回数。出来高の超過分の差、終値の位置で重みを付けた出来高（CMF）は、その日の上位・下位10%
- ②大商いの値幅：直近60日でいちばん出来高が多かった日（2倍以上）の高値・安値と、いまの終値
- ③青の日の安値を割った・紫の日の高値を取り返した（20日以内。最初の日だけ）
- ④押し目の静けさ：5日で3%以上下げた所で、5日平均の出来高が50日平均の何倍か
- 翌日の寄りで買い、20・60営業日後の引けまで。そろえた差＝同じ日に、直前20日と直前60日の騰落がどちらも同じくらい（5×5の組）の銘柄との差（出来高だけの効き目）。全体との差＝同じ日の対象銘柄すべてとの差（買った人の成績）
- 選び方：2001〜15年のそろえた差で |t|≥3。合格：2016〜26年だけで |t|≥3、向きが同じで、2016–20年・2021–26年も同じ向き。t は保有期間の重なりを Newey–West で直す
出力：research/volbal_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vcsb as VB  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HZ = (20, 60)
PER = [("2001–15（選ぶ）", 2001, 2015), ("2016–26（答え合わせ）", 2016, 2026), ("2016–20", 2016, 2020), ("2021–26", 2021, 2026), ("2023–26", 2023, 2026)]
RANK = {"超過出来高の差20日": "ex20", "超過出来高の差50日": "ex50", "CMF20日": "cmf"}


def pocket(c, v, n=10):
    up, dn = c > c.shift(1), c < c.shift(1)
    md, mu = v.where(dn, 0.0).rolling(n).max().shift(1), v.where(up, 0.0).rolling(n).max().shift(1)
    return up & (md > 0) & (v > md), dn & (mu > 0) & (v > mu), up, dn


def last_level(x, flag, n=20):
    """前の日までで最後に flag が立った日の x（n 日以内）"""
    i = pd.Series(np.arange(len(x), dtype=float), index=x.index)
    age = i - i.where(flag).ffill().shift(1)
    return x.where(flag).ffill().shift(1).where(age <= n)


def big_day(h, l, v, rv, n=60):
    """前の日までの n 日でいちばん出来高が多い日（50日平均の2倍以上）の高値・安値"""
    a = v.to_numpy()
    H, Lo = np.full(len(a), np.nan), np.full(len(a), np.nan)
    if len(a) > n:
        w = np.lib.stride_tricks.sliding_window_view(a, n)[:-1]
        k = w.argmax(1) + np.arange(len(w))
        ok = rv.to_numpy()[k] >= 2
        H[n:], Lo[n:] = np.where(ok, h.to_numpy()[k], np.nan), np.where(ok, l.to_numpy()[k], np.nan)
    return pd.Series(H, index=h.index), pd.Series(Lo, index=h.index)


def feats(d, is_jp):
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    if len(d) < 320:
        return None
    o, h, l, c, v = (d[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    a = v.rolling(50).mean()
    rv = v / a
    pp, sp, up, dn = pocket(c, v)
    f = pd.DataFrame(index=d.index)
    _, tr, tv = VB.parts(d)
    f["el"] = (tv >= (1e8 if is_jp else 1e7)) & (np.arange(len(d)) >= 250) & ((c / c.shift(1) - 1).abs() < .6)
    f["p20"], f["p60"], p5 = (c / c.shift(20) - 1) * 100, (c / c.shift(60) - 1) * 100, c / c.shift(5) - 1
    H20 = h.shift(1).rolling(20).max()
    f["s_up"], f["s_bo"] = tr, tr & (c > H20) & ~(c.shift(1) > H20.shift(1))
    f["s_pb"], f["s_dn"] = tr & (p5 <= -.03), c < c.rolling(200).mean()
    net = pp.astype(int) - sp.astype(int)
    big = (rv >= 1.5) * (up.astype(int) - dn.astype(int))
    for n, ks in ((10, (2, 3)), (20, (3, 4)), (50, (4, 6))):
        r = net.rolling(n).sum()
        for k in ks:
            f[f"青−紫 {n}日で+{k}以上"], f[f"青−紫 {n}日で−{k}以下"] = r >= k, r <= -k
    for n, ks in ((20, (3, 5)), (50, (5, 8))):
        r = big.rolling(n).sum()
        for k in ks:
            f[f"大商いの上げ−下げ {n}日で+{k}以上"], f[f"大商いの上げ−下げ {n}日で−{k}以下"] = r >= k, r <= -k
    ex = (v - a).clip(lower=0) * (up.astype(int) - dn.astype(int)) / a
    f["ex20"], f["ex50"] = ex.rolling(20).sum(), ex.rolling(50).sum()
    rg = h - l
    f["cmf"] = (((2 * c - h - l) / rg.where(rg > 0)).fillna(0) * v).rolling(20).sum() / v.rolling(20).sum()
    BH, BL = big_day(h, l, v, rv)
    f["大商いの日の高値より上"], f["大商いの日の値幅の中"], f["大商いの日の安値より下"] = c > BH, (c <= BH) & (c >= BL), c < BL
    f["大商いの日の高値を今日超えた"], f["大商いの日の安値を今日割った"] = (c > BH) & (c.shift(1) <= BH), (c < BL) & (c.shift(1) >= BL)
    PL, SH = last_level(l, pp), last_level(h, sp)
    f["青の日の安値より上（20日以内）"], f["青の日の安値を今日割った"] = c >= PL, (c < PL) & (c.shift(1) >= PL)
    f["紫の日の高値より下（20日以内）"], f["紫の日の高値を今日取り返した"] = c <= SH, (c > SH) & (c.shift(1) <= SH)
    q = v.rolling(5).mean() / a
    pb = p5 <= -.03
    f["押し目で静か（0.7倍以下）"], f["押し目で多い（1.3倍以上）"] = pb & (q <= .7), pb & (q >= 1.3)
    f["青のあと10日以内の静かな押し目"] = pb & (q <= .7) & pp.shift(1).rolling(10).max().eq(1)
    f["大商いの上げのあと静か（安値は割らず）"] = (rv <= .7) & (big.shift(1).rolling(10).max() == 1) & (c >= BL)
    e = o.shift(-1)
    for k in HZ:
        r = (c.shift(-k) / e - 1) * 100
        f[f"f{k}"] = r.where((r > -97) & (r < 900))
    return f


def frame(px, is_jp):
    fr = []
    for t, d in px.items():
        try:
            f = feats(d[d.index >= "1999-06-01"], is_jp)
        except Exception as e:  # noqa: BLE001
            print("fail", t, e)
            continue
        if f is None:
            continue
        f = f[f["el"] & (f.index >= "2001-01-01") & f["p60"].notna()].drop(columns="el")
        for k in f.columns:
            f[k] = f[k].astype(bool if f[k].dtype in (bool, object) else "float32")
        f["date"] = f.index
        fr.append(f.reset_index(drop=True))
    D = pd.concat(fr, ignore_index=True)
    fr = None
    g = D.groupby("date")
    for n, k in RANK.items():
        r = g[k].rank(pct=True)
        D[f"{n} 上位10%"], D[f"{n} 下位10%"] = r > .9, r <= .1
        del D[k]
    q = [(g[k].rank(pct=True) * 5).clip(upper=4.999).astype("int8") for k in ("p20", "p60")]
    D["cell"] = (q[0] * 5 + q[1]).astype("int8")
    D["y"] = D["date"].dt.year.astype("int16")
    for k in HZ:
        a, b = np.nanpercentile(D[f"f{k}"], [.1, 99.9])
        D[f"f{k}"] = D[f"f{k}"].clip(a, b)
        D[f"x{k}"] = (D[f"f{k}"] - g[f"f{k}"].transform("mean")).astype("float32")
    return D


def report(D, name):
    days = np.sort(D["date"].unique())
    di, y = np.searchsorted(days, D["date"].to_numpy()), D["y"].to_numpy()
    cols = [k for k in D.columns if D[k].dtype == bool and not k.startswith("s_")]

    def st(val, m, k):
        v, i = val[m], di[m]
        if len(v) < 300:
            return None
        mu = float(v.mean(dtype="float64"))
        e = np.bincount(i, weights=v.astype("float64") - mu, minlength=len(days))
        s = (e ** 2).sum() + 2 * sum((1 - j / (k + 1)) * (e[j:] * e[:-j]).sum() for j in range(1, k + 1))
        return mu, mu / (max(s, 1e-12) ** .5 / len(v)), len(v)

    show = lambda r: "—" if r is None else f"{r[0]:+.2f}（t{r[1]:+.1f}）"  # noqa: E731
    L, ok, tried, sel = [f"## {name}（{len(D):,}銘柄日）", ""], [], 0, 0
    SC = (("すべての日", np.ones(len(D), bool)), ("上昇トレンド", D["s_up"].to_numpy()), ("上昇トレンドで20日高値を超えた日", D["s_bo"].to_numpy()),
          ("上昇トレンドの押し目（5日で−3%以下）", D["s_pb"].to_numpy()), ("200日線の下", D["s_dn"].to_numpy()))
    for sn, sm in SC:
        S = D[sm]
        for k in HZ:
            M = np.full(len(D), np.nan, "float32")
            M[sm] = (S[f"f{k}"] - S.groupby(["date", "cell"])[f"f{k}"].transform("mean")).to_numpy("float32")
            X, good = D[f"x{k}"].to_numpy(), sm & D[f"f{k}"].notna().to_numpy()
            win = (D[f"f{k}"].to_numpy() > 0)
            L += [f"### {sn}・{k}営業日後（勝率の平均 {win[good].mean() * 100:.0f}%）", "", "| 形 | 割合 | そろえた差：" + " | ".join(p[0] for p in PER) + " | 全体との差：2001–26 | 2016–26 | 2023–26 | 勝率 | 判定 |", "|---|---|" + "---|" * (len(PER) + 5)]
            for n in cols:
                f = good & D[n].to_numpy()
                if f.sum() < 1000 or f.sum() > good.sum() * .97:
                    continue
                P = [st(M, f & (y >= a) & (y <= b), k) for _, a, b in PER]
                Z = [st(X, f & (y >= a), k) for a in (2001, 2016, 2023)]
                tried += 1
                v = ""
                if P[0] and abs(P[0][1]) >= 3:
                    sel += 1
                    sg = np.sign(P[0][0])
                    if all(P[j] and np.sign(P[j][0]) == sg for j in (1, 2, 3)) and abs(P[1][1]) >= 3:
                        v = "**良い**" if sg > 0 else "**悪い**"
                        ok.append(f"- {v}：{sn}・{n}・{k}日後　答え合わせ {show(P[1])}、2023–26 {show(P[4])}、全体との差 {show(Z[0])}、2023–26 {show(Z[2])}、割合 {f.sum() / good.sum() * 100:.1f}%")
                    else:
                        v = "不合格"
                L.append(f"| {n} | {f.sum() / good.sum() * 100:.1f}% | " + " | ".join(show(p) for p in P) + " | " + " | ".join(show(z) for z in Z) + f" | {win[f].mean() * 100:.0f}% | {v} |")
            L.append("")
    L[1:1] = ["", f"調べた組み合わせ {tried}、2001–15年で選ばれたもの {sel}、合格 {len(ok)}（偶然だけでも、向きの違いを問わず |t|≥3 は約0.3%）", ""] + ok
    return L, ok


def main():
    import run as RUN
    L = ["# 大きい出来高とポケットピボットの偏り・節目（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(ROOT, "data", f"universe_{m}.csv"), dtype=str)
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        px = RUN.download(tk, period="max")
        D = frame(px, m == "jp")
        px = None
        print(m, len(D), flush=True)
        r, _ = report(D, "日本株" if m == "jp" else "米国株")
        L += r
        D = None
        open(os.path.join(ROOT, "research", "volbal_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
