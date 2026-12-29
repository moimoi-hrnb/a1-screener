"""A1 の買いシグナル × 信用 × 業種・★ の仕上げの検証（research_combo.py で残った候補だけ。候補は計算の前に固定）。

テーマは使わない（構成銘柄が今のもので、「上がったからテーマに入った」後知恵が混ざる。業種は固定の区分なので混ざらない）。
① 信用の色 × 業種の強さ（3か月の騰落の中央値の順位：強い＝上位40%、弱い＝下位40%） × ★
② 「弱い業種 × 相場が強い（200日線の上の銘柄が60%以上）」は避けるべきか。2008–16年も見る。区切りの数字も動かす
③ 点数：良い要素＋1（★・強い業種・緑）、悪い要素−1（赤・売残0.3〜1日分か0・弱い業種・25日線から+15%以上・月足が両方下向き）。点が高いほど良いか
④ おすすめに入れたら良くなるか（同じ日の候補どうしの比べ。research_pick と同じやり方）
値：同じ月の合図の平均との差（％）。誤差は同じ月をひとかたまり。p＝同じ月・同じ色の中で要素の付き方をでたらめに入れ替えて、これ以上の差が出る割合（2,000回）
⑤ サイトの「後押し点」（docs/index.html の bstP と同じ定義。片方だけ変えない）：赤でない買う候補だけに付ける
   ＋1：★／強い業種（3か月の上位40%）／信用が追い風　−1：売残0.3〜1日分か0／弱い業種（下位40%）／25日線から+15%以上／月足が両方下向き
   合格（色を付けてよい）：全期間 |t|≥2、前半・後半とも |t|≥2 で同じ向き、3期間とも同じ向き
出力：research/combo2_eval.md、docs/data/boost.json（集計した数字だけ。毎月作り直し）
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_combo as C1  # noqa: E402
import research_pick as RP  # noqa: E402

PR = [("2017–19", 2017, 2020), ("2020–22", 2020, 2023), ("2023–26", 2023, 2027)]
HV = [("前半17–21", 2017, 2022), ("後半22–26", 2022, 2027)]


def main():
    d = pd.read_pickle(C1.PKL) if os.path.exists(C1.PKL) and "--rebuild" not in sys.argv else C1.feats()
    d["star"] = d["star"].fillna(False).astype(bool)
    d = d[~((d["mcap"] < 1000) & ~d["star"])].reset_index(drop=True)
    d["yr"], d["r"] = d["date"].str[:4].astype(int), d["ret"] * 100
    rw = d["r"].clip(-50, 100)
    d["y"] = rw - rw.groupby(d["mon"]).transform("mean")
    sd, bd = d["sdy"], d["bdy"]
    have = sd.notna() & (d["m_s"] + d["m_b"] > 0) & (d["date"] >= "2017-01-20")
    cr = np.where(~have, "", np.where((sd >= 1) | (bd >= 5), "ng", np.where((sd >= .1) & (sd < .2) & (bd >= .5), "ok", np.where((sd >= .3) | (sd == 0), "wk", "nm"))))
    d["cr"] = cr
    y, mon, yr = d["y"].to_numpy(), pd.factorize(d["mon"])[0], d["yr"].to_numpy()
    sp = lambda a, b: (yr >= a) & (yr < b)  # noqa: E731
    new, old = cr != "", sp(2008, 2017)
    ST, WK, BR, STAR = (d["sec3"] >= .6).to_numpy(), (d["sec3"] < .4).to_numpy(), (d["br"] >= .6).to_numpy(), d["star"].to_numpy()
    HOT, MDN = (d["d25"] >= .15).to_numpy(), ((d["mpA"] == 0) & (d["mpB"] <= 0)).to_numpy()
    NG, OK, WS = cr == "ng", cr == "ok", cr == "wk"
    rng = np.random.default_rng(3)

    def cell(g, m):
        if (g & m).sum() < 25 or (g & ~m).sum() < 25:
            return f"—（{int((g & m).sum())}回）"
        b, t, _ = C1.tstat(m[g].astype(float)[:, None], y[g], mon[g])
        return f"{b[0]:+.1f}（t{t[0]:+.1f}、{int((g & m).sum())}回）"

    def pval(g, m, n=2000):
        if (g & m).sum() < 25:
            return "—"
        yg, mg, k = y[g], mon[g], m[g]
        b = yg[k].mean() - yg[~k].mean()
        od, c = np.argsort(mg, kind="stable"), 0
        for _ in range(n):
            q = np.empty(len(k), bool)
            q[od] = k[np.lexsort((rng.random(len(k)), mg))]
            c += abs(yg[q].mean() - yg[~q].mean()) >= abs(b)
        return f"{(c + 1) / (n + 1):.3f}"
    desc = lambda m: f"{int(m.sum()):,}回・{d['r'][m].mean():+.1f}%・勝{(d['r'][m] > 0).mean() * 100:.0f}%・真ん中{d['r'][m].median():+.1f}%" if m.sum() >= 15 else f"{int(m.sum())}回"  # noqa: E731
    R = ["# A1 の買いシグナル × 信用 × 業種・★ の仕上げ（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    # ①
    R += ["## ① 信用の色 × 業種の強さ × ★（成績そのもの）", "", "| 信用 | 組み合わせ | 全期間 | " + " | ".join(p[0] for p in PR) + " |", "|---|---|---|---|---|---|"]
    A = np.ones(len(d), bool)
    COL = {"緑": OK, "色なし（売残0.3日分未満）": cr == "nm", "色なし（売残0.3〜1日分か0）": WS, "赤": NG}
    for cn, c in COL.items():
        for n, m in {"全部": A, "★": STAR, "★でない": ~STAR, "強い業種": ST, "真ん中の業種": ~ST & ~WK, "弱い業種": WK, "★か強い業種": STAR | ST, "★でも強い業種でもない": ~STAR & ~ST, "弱い業種×相場が強い": WK & BR, "過熱（25日線から+15%以上）": HOT}.items():
            R.append(f"| {cn} | {n} | {desc(c & m)} | " + " | ".join(desc(c & m & sp(a, b)) for _, a, b in PR) + " |")
    # 固定した仮説
    H = [("赤 の中の ★", NG, STAR), ("赤 の中の 強い業種", NG, ST), ("赤 の中の 弱い業種", NG, WK), ("赤 の中の 売残2日分以上", NG, (sd >= 2).to_numpy()), ("赤 の中の 弱い業種×相場が強い", NG, WK & BR), ("赤 の中の 過熱", NG, HOT), ("赤 の中の ★か強い業種", NG, STAR | ST),
         ("緑 の中の ★", OK, STAR), ("緑 の中の 強い業種", OK, ST), ("緑 の中の 弱い業種", OK, WK), ("緑 の中の 弱い業種×相場が強い", OK, WK & BR), ("緑 の中の 過熱", OK, HOT), ("緑 の中の ★か強い業種", OK, STAR | ST),
         ("色なし の中の ★", new & ~NG & ~OK, STAR), ("色なし の中の 強い業種", new & ~NG & ~OK, ST), ("色なし の中の 弱い業種", new & ~NG & ~OK, WK), ("色なし の中の 弱い業種×相場が強い", new & ~NG & ~OK, WK & BR), ("色なし の中の 売残0.3〜1日分か0", new & ~NG & ~OK, WS),
         ("全部 の中の 弱い業種×相場が強い", new, WK & BR), ("全部 の中の 弱い業種×相場は強くない", new, WK & ~BR), ("全部 の中の 強い業種×相場が強い", new, ST & BR)]
    R += ["", "## ①② 差（あり − なし）", "", "| 比べ | 全期間 | " + " | ".join(p[0] for p in HV + PR) + " | p | 2008–16（色を問わない） |", "|---|" + "---|" * 8]
    for n, g, m in H:
        R.append(f"| {n} | {cell(g, m)} | " + " | ".join(cell(g & sp(a, b), m) for _, a, b in HV + PR) + f" | {pval(g, m)} | {cell(old, m) if '売残' not in n else '（信用）'} |")
    R += ["", "区切りを動かす（信用の色を問わない。2017–21／2022–26／2008–16）", "", "| 弱い業種の区切り | 相場 50%以上 | 60%以上 | 70%以上 | 相場を問わない |", "|---|---|---|---|---|"]
    for q in (.2, .3, .4, .5):
        R.append(f"| 下位{q * 100:.0f}% | " + " | ".join("／".join(cell(g, ((d["sec3"] < q) & (d["br"] >= z)).to_numpy()) for g in (new & sp(2017, 2022), new & sp(2022, 2027), old)) for z in (.5, .6, .7, 0)) + " |")
    # ③
    base = STAR.astype(int) + ST - WK - HOT - MDN
    S = base + OK - NG - WS
    R += ["", "## ③ 点数ごとの成績", "", "| 点 | 全期間 | " + " | ".join(p[0] for p in PR) + " | 2008–16（信用の3つを除いた点） |", "|---|---|---|---|---|---|"]
    for n, f in (("−3以下", lambda s: s <= -3), ("−2", lambda s: s == -2), ("−1", lambda s: s == -1), ("0", lambda s: s == 0), ("+1", lambda s: s == 1), ("+2以上", lambda s: s >= 2)):
        R.append(f"| {n} | {desc(new & f(S))} | " + " | ".join(desc(new & f(S) & sp(a, b)) for _, a, b in PR) + f" | {desc(old & f(base))} |")
    R += ["", "差（同じ月の平均との差、％）", "", "| 比べ | 全期間 | " + " | ".join(p[0] for p in HV + PR) + " | 2008–16 |", "|---|" + "---|" * 7]
    for n, f in (("−2以下 とそれ以外", lambda s: s <= -2), ("+1以上 とそれ以外", lambda s: s >= 1), ("+2以上 とそれ以外", lambda s: s >= 2)):
        R.append(f"| {n} | {cell(new, f(S))} | " + " | ".join(cell(new & sp(a, b), f(S)) for _, a, b in HV + PR) + f" | {cell(old, f(base))} |")
    for cn, c in COL.items():
        R.append(f"| {cn} の中で：信用以外の点が+1以上 | {cell(c, base >= 1)} | " + " | ".join(cell(c & sp(a, b), base >= 1) for _, a, b in HV + PR) + " | |")
        R.append(f"| {cn} の中で：信用以外の点が−1以下 | {cell(c, base <= -1)} | " + " | ".join(cell(c & sp(a, b), base <= -1) for _, a, b in HV + PR) + " | |")
    R.append("")
    # ④
    e = d[new].copy()
    e["S"], e["base"], e["wb"], e["y"] = S[new], base[new], (WK & BR)[new], e["yr"]
    e["up_m"] = (e["mpA"].fillna(0) > 0) | (e["mpB"].fillna(0) > 0)
    ok = lambda q: q["up_m"] & (q["adr"] < 8) & ~(q["atrx"] >= 10) & (q["up"] < 10) & ~(q["vol"] >= 5)  # noqa: E731
    adr = lambda q: (q["adr"] - 2.5).abs()  # noqa: E731
    site = lambda q: ok(q) & (q["cr"] != "ng")  # noqa: E731
    o0 = lambda q: (~q["star"]) * 100 + adr(q)  # noqa: E731
    RP.table(e, RP.PM, {"いま（避けるを外す・★→ADR）": (site, o0), "＋赤でも★は残す": (lambda q: ok(q) & ((q["cr"] != "ng") | q["star"]), o0), "＋弱い業種×強い相場を外す": (lambda q: site(q) & ~q["wb"], o0), "＋弱い業種×強い相場を外す（★は残す）": (lambda q: site(q) & (~q["wb"] | q["star"]), o0),
                        "いま・緑を先に（緑→★→ADR）": (site, lambda q: (q["cr"] != "ok") * 1e4 + o0(q)), "いま・★→緑→ADR": (site, lambda q: (~q["star"]) * 1e4 + (q["cr"] != "ok") * 100 + adr(q)), "いま・点数の順→ADR": (site, lambda q: -q["S"] * 100 + adr(q)), "点数0以上だけ・点数の順→ADR": (lambda q: site(q) & (q["S"] >= 0), lambda q: -q["S"] * 100 + adr(q))}, R, "④ おすすめに入れたら（2017年から）")
    # ⑤ サイトの後押し点（赤は除く）
    P, g = base + OK - WS, new & ~NG
    js = {"asof": str(dt.date.today()), "from": "2017", "n": int(g.sum()), "b": {}, "t": {}}
    stat = lambda m: {"n": int(m.sum()), "m": round(float(d["r"][m].mean()), 1), "w": round(float((d["r"][m] > 0).mean() * 100)), "md": round(float(d["r"][m].median()), 1)}  # noqa: E731
    R += ["", "## ⑤ サイトの後押し点（信用が赤の合図は除く）", "", "| 後押し点 | 全期間 | " + " | ".join(p[0] for p in PR) + " | 2008–16（信用の要素を除いた点） |", "|---|---|---|---|---|---|"]
    for k, n, f in (("p2", "+2以上", lambda q: q >= 2), ("p1", "+1", lambda q: q == 1), ("z", "0", lambda q: q == 0), ("m1", "−1", lambda q: q == -1), ("m2", "−2以下", lambda q: q <= -2)):
        R.append(f"| {n} | {desc(g & f(P))} | " + " | ".join(desc(g & f(P) & sp(a, b)) for _, a, b in PR) + f" | {desc(old & f(base))} |")
        js["b"][k] = {**stat(g & f(P)), "r": stat(g & f(P) & sp(2023, 2027))}
    R += ["", "| 比べ（同じ月の平均との差） | 全期間 | " + " | ".join(p[0] for p in HV + PR) + " | p | 2008–16 | 合格 |", "|---|" + "---|" * 9]
    for k, n, f, sg in (("up", "+1以上 とそれ以外", lambda q: q >= 1, 1), ("dn", "−2以下 とそれ以外", lambda q: q <= -2, -1), ("dn1", "−1以下 とそれ以外", lambda q: q <= -1, -1)):
        z = [C1.tstat(f(P)[q].astype(float)[:, None], y[q], mon[q]) for q in [g] + [g & sp(a, b) for _, a, b in HV + PR]]
        ok_ = all(sg * x[1][0] >= 2 for x in z[:3]) and all(sg * x[0][0] > 0 for x in z[3:])
        R.append(f"| {n} | {cell(g, f(P))} | " + " | ".join(cell(g & sp(a, b), f(P)) for _, a, b in HV + PR) + f" | {pval(g, f(P))} | {cell(old, f(base))} | {'**合格**' if ok_ else '—'} |")
        js["t"][k] = {"pass": bool(ok_), "d": round(float(z[0][0][0]), 1), "t": round(float(z[0][1][0]), 1), "o": round(float(C1.tstat(f(base)[old].astype(float)[:, None], y[old], mon[old])[0][0]), 1), **stat(g & f(P))}
    e["P"] = P[new]
    R.append("")
    RP.table(e, RP.PM, {"いま": (site, o0), "後押し +1以上だけ": (lambda q: site(q) & (q["P"] >= 1), o0), "後押し 0以上だけ": (lambda q: site(q) & (q["P"] >= 0), o0), "いま・−2以下だけ外す": (lambda q: site(q) & (q["P"] > -2), o0)}, R, "おすすめを後押し点で絞ったら（2017年から）")
    e0 = d[old].copy()
    e0["P"], e0["y"], e0["cr"] = base[old], e0["yr"], ""
    e0["up_m"] = (e0["mpA"].fillna(0) > 0) | (e0["mpB"].fillna(0) > 0)
    RP.table(e0, [("2008–16", 2008, 2016), ("2008–12", 2008, 2012), ("2013–16", 2013, 2016)], {"いま（信用なし）": (ok, o0), "後押し +1以上だけ": (lambda q: ok(q) & (q["P"] >= 1), o0), "後押し 0以上だけ": (lambda q: ok(q) & (q["P"] >= 0), o0)}, R, "同じことを 2008–16年で（信用の要素なし）")
    json.dump(js, open(os.path.join(C1.ROOT, "docs", "data", "boost.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    open(os.path.join(C1.M5.OUT, "combo2_eval.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
