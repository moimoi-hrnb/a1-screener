"""B24 を売買代金でも見られるようにするための確かめ：注意の印は、出来高と売買代金のどちらで決めるほうがよいか。売買代金でだけ分かることに効き目はあるか。

売買代金＝(高値+安値+終値)÷3×出来高。平均の倍率は、どちらも50日平均（今日を含む。B24 と同じ）。翌日の寄りで買い、同じ日の全銘柄の平均との差（%）
対象：売買代金の20日平均が 日本 1億円以上・米国 500万ドル以上（金額の大きさの表だけは 日本 1000万円以上・米国 50万ドル以上）
決め方（結果を見る前に決めた）
  ① 注意の印の元を売買代金に替えるのは、「売買代金でだけ印が付く日」がはっきり弱く、「出来高でだけ印が付く日」が弱くないときだけ。それ以外は出来高のまま（見る数字を替えても印は変わらない）
  ② 新しい印（金額の大きさ・資金の入り方）は、20日後か60日後で |差÷誤差|≥3、4期間とも同じ向き、いまの注意が無い日だけで見ても |差÷誤差|≥3 のときだけ加える
注意：時価総額に対する割合は調べない（いまの株数で昔を計算すると、でたらめな株価でも「強い」と出てしまう。中身は出来高÷株数で、売買代金ならではの情報でもない）。上場廃止の銘柄はほぼ入っていない
出力：research/tover_summary.md
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_volume as RV  # noqa: E402

ROOT, OUT = RV.ROOT, RV.OUT
PER = [("2008–14", 2008, 2015), ("2015–19", 2015, 2020), ("2020–22", 2020, 2023), ("2023–26", 2023, 2027), ("全期間", 2008, 2027)]


def marks(C, O, H, L, X):
    """X＝出来高か売買代金。B24 v8 と同じ形"""
    P = C.shift(1)
    r = X / X.rolling(50, min_periods=30).mean()
    rg = H > L
    top = ~rg | (C >= H - .35 * (H - L))
    up, dn, sg = C > P, C < P, r >= 3
    w = (up & sg & ~top) | (dn & sg)
    j = up & sg & top & (C / P >= 1.10)
    z = X.fillna(0)
    md = z.where(dn, 0).rolling(10).max().shift(1)
    mu = z.where(up, 0).rolling(10).max().shift(1)
    return {"▼▼ 飛びつき": j, "▼ 弱い形": w, "極端に少ない": r <= .2, "細り": X.rolling(20, min_periods=12).mean() / X.rolling(120, min_periods=72).mean() <= .7,
            "● 目印": up & sg & ~w & ~j, "青（上げのポケットピボット）": up & (md > 0) & (X > md), "紫（売りのポケットピボット）": dn & (mu > 0) & (X > mu),
            "1年で最大": X > X.rolling(252, min_periods=250).max().shift(1)}


class Test:
    def __init__(s, C, O, ok):
        s.n, s.ok = len(C), ok
        yr = C.index.year.to_numpy()
        s.di, _ = np.nonzero(ok)
        s.yy, s.mm = yr[s.di], ((yr - 2008) * 12 + C.index.month.to_numpy() - 1)[s.di]
        ent = O.shift(-1).where(lambda x: x > 0)
        s.y = {}
        for h in (20, 60):
            f = ((C.shift(-h) / ent - 1).clip(-.9, 3) * 100).to_numpy("float64")[ok]
            v = np.isfinite(f)
            nd = np.maximum(np.bincount(s.di[v], minlength=s.n), 1)
            dm = lambda z: np.where(v, z - (np.bincount(s.di[v], weights=z[v], minlength=s.n) / nd)[s.di], 0)  # noqa: B023,E731
            s.y[h] = dm(f), dm((f > 0) * 100.0), v

    def row(s, k, m, h, base=None):
        y, w, v = s.y[h]
        g = m.to_numpy()[s.ok] & v
        if base is not None:
            g &= base
        st = lambda z, a, b: RV.stat(z[q], s.mm[q]) if (q := g & (s.yy >= a) & (s.yy < b)).any() else None  # noqa: E731
        t = [st(y, a, b) for _, a, b in PER]
        full = t[-1]
        ok = full and abs(full[0]) >= 3 * full[1] and all(x and np.sign(x[0]) == np.sign(full[0]) for x in t[:-1])
        return f"| {k} | {g.sum() / v.sum() * 100:.2f}% | " + " | ".join(RV.fm(x) for x in t) + f" | {RV.fm(st(w, 2008, 2027))} | {RV.fm(st(w, 2023, 2027))} | {('**弱い**' if full[0] < 0 else '**強い**') if ok else '—'} |"


HD = ["| 形 | 割合 | " + " | ".join(p[0] for p in PER) + " | 勝率の差 全期間 | 勝率の差 2023–26 | はっきり |", "|---|---|" + "---|" * (len(PER) + 3)]


def market(nm, px, floor, bands, unit, uname):
    C, O, H, L, V = (x.astype("float64") for x in RV.frames(px))
    print(nm, C.shape, flush=True)
    T = (H + L + C) / 3 * V
    tv20 = (C * V).rolling(20, min_periods=14).mean()
    m200 = C.rolling(200, min_periods=150).mean()
    pre = np.array(V.notna() & m200.notna() & C.shift(1).notna() & (C.index.year >= 2008)[:, None])
    A, B = marks(C, O, H, L, V), marks(C, O, H, L, T)
    t = Test(C, O, pre & np.array(tv20 >= floor))
    Lm = [f"# {nm}", ""]
    for h in (20, 60):
        Lm += [f"## {nm}・{h}営業日後：出来高で決める／売買代金で決める", ""] + HD
        for k in A:
            a, b = A[k], B[k]
            Lm += [t.row(f"{k}：出来高", a, h), t.row(f"{k}：売買代金", b, h), t.row("└ 両方", a & b, h), t.row("└ 出来高でだけ", a & ~b, h), t.row("└ 売買代金でだけ", b & ~a, h)]
        Lm.append("")
    warn = A["▼▼ 飛びつき"] | A["▼ 弱い形"] | A["極端に少ない"] | A["細り"]
    quiet = (~warn).to_numpy()[t.ok]
    P = C.shift(1)
    r60 = C / C.shift(60) - 1
    big = bands[-2]
    cross = (tv20 >= big) & (tv20.shift(1) < big) & (tv20.shift(1).rolling(120, min_periods=100).max() < big)
    f20 = T.rolling(20, min_periods=14).mean() / T.rolling(120, min_periods=84).mean()
    N = {f"20日平均が{big / unit:g}{uname}を120日ぶりに超えた日": cross, "資金が増えた（20日平均が120日平均の1.5倍以上）": f20 >= 1.5, "└ 60日の上げが10%未満": (f20 >= 1.5) & (r60 < .1), "└ 60日の上げが30%以上": (f20 >= 1.5) & (r60 >= .3)}
    for h in (20, 60):
        Lm += [f"## {nm}・{h}営業日後：売買代金でだけ分かること（下の段は、いまの注意が無い日だけ）", ""] + HD
        for k, m in N.items():
            Lm += [t.row(k, m, h), t.row("　注意なしの日だけ", m, h, quiet)]
        Lm.append("")
    t2 = Test(C, O, pre & np.array(tv20 >= bands[0]))
    e = bands + [np.inf]
    for h in (20, 60):
        Lm += [f"## {nm}・{h}営業日後：20日平均の売買代金の大きさ", ""] + HD
        for a, b in zip(e[:-1], e[1:]):
            Lm.append(t2.row(f"{a / unit:g}〜{'' if b == np.inf else f'{b / unit:g}'}{uname}", (tv20 >= a) & (tv20 < b), h))
        Lm.append("")
    return Lm


def main():
    from research_margin4 import dl_all
    R = ["# 出来高と売買代金の比べ（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for nm, m, suf, fl, bands, unit, un in (("日本株", "jp", ".T", 1e8, [1e7, 5e7, 1e8, 3e8, 1e9, 1e10], 1e8, "億円"), ("米国株", "us", "", 5e6, [5e5, 2e6, 5e6, 2e7, 1e8, 1e9], 1e6, "百万ドル")):
        u = pd.read_csv(os.path.join(ROOT, "data", f"universe_{m}.csv"), dtype=str).dropna(subset=["code"]).drop_duplicates("code")
        tk = u["code"] + ".T" if suf else u["code"].str.replace(".", "-", regex=False)
        R += market(nm, dl_all(sorted(tk)), fl, bands, unit, un)
        open(os.path.join(OUT, "tover_summary.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
