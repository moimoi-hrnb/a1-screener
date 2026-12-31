"""朝の型（src/asa.py）と、相場全体の急落（src/crash.py）の検証。条件と区切りは計算の前に固定。

- データ：取り込みずみの J-Quants（2016-12〜2026-12、上場廃止を含む。時価総額はその日の値）。業種は33分類。日経平均は Yahoo
- 買い方：条件を満たした日の翌朝の寄りで買う。売り方は、その日の引け・5営業日後の引け・20営業日後の引け。B だけは「翌日、前の日の高値を超えたら買い、その日の引けで売る。超えない日は買わない」
- 差＝同じ日の「売買代金の20日平均が1億円以上の全銘柄」の平均との差（％）。費用は引いていない。t は日ごとの合計で、保有期間の重なりを Newey–West で直す
- 合格：全期間 |t|≥2.5 かつ 前半・後半とも同じ向きで |t|≥1.5
出力：research/asa_eval.md・research/crash_eval.md
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crash as K  # noqa: E402
import research_jq as J  # noqa: E402
import asa as Y  # noqa: E402

HZ = (1, 5, 20)
NM = {"A": "A 連想（強い業種の、まだ上げの小さい銘柄）", "B": "B 方向待ち（前の日の高値を超えたら買い、引けで売り）", "C": "C 節目（25日線から−25〜−35%）", "D": "D 投げ（−10%以下＋3か月の安値圏）", "E": "E 連れ安（指数が−1.5%以下の日の大型株）"}


def crash_study():
    import run as RUN
    d = RUN.download(["^N225"], period="max", adjusted=False)["^N225"]
    d = d[~d.index.duplicated() & d["close"].notna()].loc["2000-06-01":]
    c, o = d["close"].astype(float), d["open"].astype(float)
    n, hz = len(c), (5, 20, 60)
    f = {k: (c.shift(-k) / o.shift(-1) - 1) * 100 for k in hz}
    st = c.index >= "2001-01-01"
    ev = [i for i in K.events(c) if st[i] and i + 1 < n]
    lo = [float((c.iloc[i + 1:i + 61].min() / o.iloc[i + 1] - 1) * 100) for i in ev]
    L = ["# 相場全体の急落の翌朝に日経平均を買う（自動生成）", "", (K.__doc__ or "").strip(), "", f"日経平均（Yahoo の ^N225）{str(c.index[st][0].date())}〜{str(c.index[-1].date())}。翌朝の寄りで買い、N営業日後の引けまで。費用・配当は入れていない。", "",
         "| 満たした日 | 25日線から | 5営業日後 | 20営業日後 | 60営業日後 | 60日の間のいちばん下（終値） |", "|---|---|---|---|---|---|"]
    p = lambda v: "—" if not v == v else f"{v:+.1f}%"  # noqa: E731
    dv = K.dev(c)
    for i, w in zip(ev, lo):
        L.append(f"| {c.index[i].date()} | {dv.iloc[i]:+.1f}% | " + " | ".join(p(float(f[k].iloc[i])) for k in hz) + f" | {p(w)} |")
    L += ["", "| 期間 | 回数 | 5営業日後 | 20営業日後 | 60営業日後 | 60営業日後の勝ち負け | 比べ：ふだんの60営業日 |", "|---|---|---|---|---|---|---|"]
    for t, a, b in (("全期間（2001年〜）", "2001", "2026"), ("2001–19年", "2001", "2019"), ("2020年〜", "2020", "2026")):
        q = [i for i in ev if a <= str(c.index[i].year) <= b]
        r = {k: f[k].iloc[q].dropna() for k in hz}
        al = f[60][(c.index.year >= int(a)) & (c.index.year <= int(b))].dropna()
        L.append(f"| {t} | {len(q)} | " + " | ".join(p(r[k].mean()) for k in hz) + f" | {int((r[60] > 0).sum())}勝{int((r[60] <= 0).sum())}敗 | {p(al.mean())}（勝率{(al > 0).mean() * 100:.0f}%） |")
    J.out("crash_eval.md", L)


def main():
    crash_study()
    J.HZ = HZ + (60,)
    J.panel()
    G, W, ix = J.G, J.G["W"], J.G["ix"]
    C = W["C"]
    up = (C / C.ffill().shift(1) - 1) * 100
    d25 = (C / C.ffill().rolling(25).mean() - 1) * 100
    lo63 = C / C.ffill().rolling(63).min()
    tv, mc = W["Va"] / 1e8, G["mc"] / 1e8
    m = J.read("/equities/master", ["Date", "Code", "S33"]).sort_values("Date").drop_duplicates("Code", keep="last").set_index("Code")["S33"].reindex(C.columns)
    s = up.where(G["li"]).T.groupby(m.to_numpy()).median().T
    rk = s.rank(axis=1, ascending=False, method="min")
    sec, rank = s.reindex(columns=m.to_numpy()), rk.reindex(columns=m.to_numpy())
    sec.columns = rank.columns = C.columns
    t = J.read("/indices/bars/daily/topix", ["Date", "C"]).drop_duplicates("Date").set_index("Date")["C"].astype(float)
    t.index = pd.to_datetime(t.index)
    tx = (t.sort_index().reindex(ix).ffill().pct_change() * 100)
    ixm = pd.DataFrame(np.repeat(tx.to_numpy()[:, None], C.shape[1], axis=1), index=ix, columns=C.columns)
    T = Y.types(up, d25, tv, mc, lo63, sec, rank, ixm)
    # B：前の日の高値を超えたら買い（寄りが上なら寄り）、引けで売り。比べる相手も、同じ買い方の全銘柄
    el = G["el"]
    h1, o1, c1 = W["H"].shift(-1), W["O"].shift(-1), C.shift(-1)
    e = np.maximum(o1, W["H"])
    fb = ((c1 / e - 1) * 100).where((h1 > W["H"]) & el)
    a, b = np.nanpercentile(fb.to_numpy(), [.1, 99.9])
    fb = fb.clip(a, b)
    xb = fb.sub(fb.mean(axis=1), axis=0)
    tx25 = K.dev(t.sort_index()).reindex(ix)
    calm = pd.DataFrame(np.repeat(((tx25 > -8) & (tx > -3)).to_numpy()[:, None], C.shape[1], axis=1), index=ix, columns=C.columns)   # 相場全体の急落の日を除く

    def ev(q, brk=False):
        di, ci = np.where((q & el).to_numpy())
        z = pd.DataFrame({"d": di, "c": ci, "y": ix.year.to_numpy()[di]})
        for k in HZ:
            z[f"x{k}"] = (xb if brk else G["x"][k]).to_numpy()[di, ci]
            z[f"f{k}"] = (fb if brk else G["f"][k]).to_numpy()[di, ci]
        return z[z["x1"].notna() & (z["y"] >= 2018)]
    rows, B = [], []
    for k in Y.KEYS:
        (B if k == "B" else rows).append((NM[k], ev(T[k], k == "B")))
        (B if k == "B" else rows).append(("　相場全体が急落した日を除く", ev(T[k] & calm, k == "B")))
    a4 = (rank <= 3) & (sec >= 1.5) & (tv >= 10)
    rows += [("比べ：A と同じ業種で、業種より大きく上げた銘柄", ev(a4 & (up >= sec) & (d25 < 12))), ("注意：25日線から+50%以上（上がりすぎ）", ev((d25 >= 50) & (tv >= 1)))]
    L = ["# 朝の型を、引けの後の数字だけで選んだ場合（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), "", (Y.__doc__ or "").strip(), ""]
    n = {k: (T[k] & el).loc["2018":].sum(axis=1) for k in Y.KEYS}
    L += ["1日あたりの銘柄数（0の日の割合）：" + "、".join(f"{k} {v.mean():.1f}（{(v == 0).mean() * 100:.0f}%）" for k, v in n.items()), "", "## 同じ日の全銘柄との差", ""]
    J.table(L, "翌朝に買う", rows, HZ)
    J.table(L, "B：前の日の高値を超えたら買い、その日の引けで売り（比べる相手も同じ買い方の全銘柄）", B, (1,))
    L += ["## 損益率そのもの（全銘柄との差ではない）", ""]
    for k in HZ:
        L += [f"**{'その日の引け' if k == 1 else f'{k}営業日後の引け'}（％）**", "", "| 組 | " + " | ".join(p[0] for p in J.PER) + " |", "|---|" + "---|" * len(J.PER)]
        for nm, z in rows + (B if k == 1 else []):
            L.append(f"| {nm} | " + " | ".join(J.cell(z[z["y"].between(a, b)], k, "f") for _, a, b in J.PER) + " |")
        L.append("")
    # 「上がりすぎ」は、A1 の買う候補の中でも弱いか（売り方はサイトと同じ。1回あたり・費用を引いたあと）
    J.study1()
    S = G["S"]
    v = d25.to_numpy()[S["d"], S["c"]]
    L += ["## A1 の買う候補を、25日線からの離れで分ける（損切り−25%・利確+25%・60営業日。費用を引いたあと）", "", "| 25日線から | " + " | ".join(p[0] for p in J.PER) + " |", "|---|" + "---|" * len(J.PER)]
    for nm, q in (("+15%未満", S[v < 15]), ("+15〜30%", S[(v >= 15) & (v < 30)]), ("+30〜50%", S[(v >= 30) & (v < 50)]), ("+50%以上（上がりすぎ）", S[v >= 50])):
        L.append(f"| {nm} | " + " | ".join((lambda r: f"{r.mean():+.2f}%・勝{(r > 0).mean() * 100:.0f}%（{len(r):,}回）" if len(r) >= 30 else f"—（{len(r)}）")(q[q["y"].between(a, b)]["ret"]) for _, a, b in J.PER) + " |")
    L.append("")
    J.out("asa_eval.md", L)


if __name__ == "__main__":
    main()
