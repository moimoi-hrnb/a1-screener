"""信用残の段に出す「信用の判定」の最終確認（research_margin5 で見つけた分け方を、サイトで使う定義そのままで確かめる）。毎月作り直し、サイトはこの結果の数字を読む。

サイトの定義（docs/index.html の mgV と同じ。日分＝残高 ÷ 20日平均の出来高）
  避ける     売残が1日分以上、または買残が5日分以上
  追い風     売残が0.1〜0.2日分で、買残が0.5〜5日分（v179。research_margin7 が 2016–20年だけで選び、2021–26年で確かめた）
  弱め（直近） 売残が0.3〜1日分、または売残が0（貸借でない銘柄など）。2020年以降だけ弱いので、色は付けず文字だけ
  ふつう     どれでもない
持ち株の印（手放しを考える）
  重くなった 売残が1日分以上で、その前の8週のどこかで1日分未満だった
  しこり     買残が5日分以上で、終値が50日線の下
合格（先に決めた）
  避ける・追い風：全銘柄の60営業日後が3期間とも同じ向きで |t|≥2、かつ A1 の合図で全期間 2標準誤差以上同じ向き、はっきり逆の期間が無い
  持ち株の印：A1 で買った銘柄の「そこから決済までの残りの損益」が、同じ月に持っていたほかの銘柄より 2.5標準誤差以上悪く、3期間とも悪く、残りの損益そのものが全期間でも2023年以降でもマイナス
値の作り方は margin5 と同じ。出力：research/margin6_eval.md、docs/data/margin_verdict.json（集計した数字だけ）
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_margin5 as M5  # noqa: E402
import research_rank2 as R2  # noqa: E402
from research_margin3 import load_adj  # noqa: E402
from research_margin4 import dl_all  # noqa: E402
from research_signs import cdiff  # noqa: E402

P3, f, fc = M5.P3, M5.f, M5.fc
NAME = {"ng": "避ける", "ok": "追い風", "lt": "参考：売残0.1日分未満で買残1日分未満（v172 までの追い風）", "wk": "弱め（直近）", "nm": "ふつう", "heavy": "売残が最近重くなった", "stuck": "しこり（買残5日分以上 × 50日線の下）",
        "ng_s3": "├ 避ける：売残3日分以上", "ng_s1": "├ 避ける：売残1〜3日分", "ng_b5": "├ 避ける：買残5〜10日分（売残は1日分未満）", "ng_b10": "├ 避ける：買残10日分以上（売残は1日分未満）", "ng_b": "└ 避ける：買残5日分以上（売残は1日分未満）",
        "wk_su": "├ 弱め：売残0.3〜1日分で4週に1.5倍以上", "wk_s": "├ 弱め：売残0.3〜1日分", "wk_0": "└ 弱め：売残0", "ur": "参考：信用倍率1倍未満（売残は1日分未満）", "r10": "参考：信用倍率10倍以上"}


def verdict(X):
    sd, bd = X["sd"], X["bd"]
    return pd.Series(np.select([(sd >= 1) | (bd >= 5), (sd >= .1) & (sd < .2) & (bd >= .5), (sd >= .3) | (sd == 0)], ["ng", "ok", "wk"], "nm"), index=X.index)


def parts(X):
    """避ける・弱めの内訳（どの理由にも根拠があるかを別々に見る。判定は変えない）"""
    sd, bd = X["sd"], X["bd"]
    return {"lt": (sd > 0) & (sd < .1) & (bd < 1), "ng_s3": sd >= 3, "ng_s1": (sd >= 1) & (sd < 3), "ng_b5": (bd >= 5) & (bd < 10) & (sd < 1), "ng_b10": (bd >= 10) & (sd < 1), "ng_b": (bd >= 5) & (sd < 1),
            "wk_su": (sd >= .3) & (sd < 1) & (X["s"] >= 1.5 * X["s4"]) & (X["s4"] > 0), "wk_s": (sd >= .3) & (sd < 1), "wk_0": sd == 0, "ur": (X["s"] > 0) & (X["b"] < X["s"]) & (sd < 1), "r10": (X["s"] > 0) & (X["b"] >= 10 * X["s"])}


def holds(X):
    return {"heavy": (X["sd"] >= 1) & (X["sdmin8"] < 1), "stuck": (X["bd"] >= 5) & (X["up"] == 0)}


def add8(X, S, AV, codes, dates, pub):
    """その前の8週でいちばん軽かったときの売残の日分"""
    ia = AV.index.searchsorted(S.index, side="right") - 1
    A = AV.reindex(columns=S.columns).iloc[np.maximum(ia, 0)].to_numpy()
    SD = S.to_numpy() / np.where(A > 0, A, np.nan)
    m8 = pd.DataFrame(SD).rolling(8, min_periods=4).min().shift(1).to_numpy()
    si = {c: i for i, c in enumerate(S.columns)}
    j = S.index.searchsorted(pd.to_datetime(dates) - pd.Timedelta(days=pub), side="right") - 1
    X["sdmin8"] = [m8[a, si[c]] if c in si and a >= 0 else np.nan for a, c in zip(j, codes)]
    return X


def main():
    S, B = load_adj()
    pr = dl_all([f"{c}.T" for c in S.columns])
    C, O, V = (pd.DataFrame({t[:-2]: p[k] for t, p in pr.items() if p is not None and len(p)}).sort_index().astype("float64") for k in ("close", "open", "volume"))
    k = C.index >= "2015-06-01"
    sg = R2.RK.prep(json.load(open(os.path.join(M5.OUT, "rank_trades.json")))["jp"])
    run(S, B, C[k], O[k], V[k], sg[sg["date"] >= "2017-01-20"].reset_index(drop=True))


def run(S, B, C, O, V, sg, save=True):
    cols = [c for c in S.columns if c in C.columns]
    S, B = S[cols].astype(float), B[cols].astype(float)
    A = M5.build(S, B, C, O, V)
    AV, MA50 = V.rolling(20, min_periods=15).mean(), C.rolling(50, min_periods=40).mean()
    A = add8(A, S, AV, A["c"], A["d"], 0)
    A["v"] = verdict(A)
    ha = holds(A)
    js = {"asof": str(dt.date.today()), "data": f"{S.index[0].date()}〜{S.index[-1].date()}", "weeks": len(S), "v": {}, "h": {}}
    R = ["# 信用の判定（サイトで使う定義の確かめ、自動生成・毎月）", "", (__doc__ or "").split("値の作り方")[0].strip(), "",
         f"データ：申込日 {js['data']}（{len(S)}週）、売買代金の20日平均1億円以上、{A['c'].nunique():,}銘柄、のべ{len(A):,}", ""]
    # 買うとき
    X = add8(M5.state_at(S, B, AV, MA50, C, sg["date"], [t[:-2] for t in sg["tic"]]), S, AV, [t[:-2] for t in sg["tic"]], sg["date"], 5)
    have = X["sd"].notna() & (X["s"] + X["b"] > 0)
    vx, yr, ret, y = verdict(X).where(have, ""), sg["date"].str[:4].astype(int), sg["ret"] * 100, sg["yd"] * 100
    R += ["## 買うとき", "", "| 判定 | 全銘柄の割合 | 全銘柄 60日後（似た銘柄との差）" + "／".join(p[0] for p in P3[:3]) + " | 全期間 | 似た銘柄に勝った割合 全期間・2023–26 | A1 の合図 " + "／".join(p[0] for p in P3[:3]) + " | 全期間 | 勝率 あり／なし | 平均 あり／なし（2023–26） | 合格 |", "|---|---|---|---|---|---|---|---|---|---|"]
    pa, px = parts(A), parts(X)
    for k in ("ok", "nm", "wk", "wk_su", "wk_s", "wk_0", "ng", "ng_s3", "ng_s1", "ng_b5", "ng_b10", "ng_b", "lt", "ur", "r10"):
        m, mx = (pa[k], have & px[k]) if k in pa else (A["v"] == k, have & (vx == k))
        if m.sum() < 100 or mx.sum() < 30:
            R.append(f"| {NAME[k]} | {m.mean() * 100:.1f}% | " + "／".join(f(M5.st(A, m, "e60", a, z, 12)) for _, a, z in P3[:3]) + f" | {f(M5.st(A, m, 'e60', *P3[3][1:], 12))} | | | A1 の合図は{int(mx.sum())}回（少ないので計算しない） | | | — |")
            continue
        e = [M5.st(A, m, "e60", a, z, 12) for _, a, z in P3]
        e20 = [M5.st(A, m, "e20", a, z, 4) for _, a, z in P3]
        c = [cdiff(y[have & (yr >= a) & (yr < z)], mx[have & (yr >= a) & (yr < z)], sg["mon"]) for _, a, z in P3]
        r, p, q = A[m & A["raw60"].notna()], ret[mx], ret[have & ~mx]
        sgn = 1 if k == "ok" else -1
        ok = k in ("ok", "ng") and all(e) and all(np.sign(x[0]) == sgn and abs(x[1]) >= 2 for x in e[:3]) and c[3] and sgn * c[3]["m"] >= 2 * c[3]["se"] and all(not x or sgn * x["m"] > -x["se"] for x in c[:3])
        R.append(f"| {NAME[k]} | {m.mean() * 100:.0f}% | " + "／".join(f(x) for x in e[:3]) + f" | {f(e[3])} | {r['w60'].mean():.0f}%・{r.loc[r['y'] >= 2023, 'w60'].mean():.0f}% | " + "／".join(fc(x) for x in c[:3]) + f" | {fc(c[3])} | {(p > 0).mean() * 100:.0f}%／{(q > 0).mean() * 100:.0f}% | {p.mean():+.1f}%／{q.mean():+.1f}%（{ret[mx & (yr >= 2023)].mean():+.1f}%／{ret[have & ~mx & (yr >= 2023)].mean():+.1f}%） | {'**合格**' if ok else '—'} |")
        g = lambda z: None if z is None else {"m": round(z[0], 2), "t": round(z[1], 1)}  # noqa: E731
        js["v"][k] = {"pass": bool(ok), "share": round(float(m.mean()), 3), "e60": g(e[3]), "r60": g(e[2]), "e20": g(e20[3]), "w": round(float(r["w60"].mean()), 0), "wr": round(float(r.loc[r["y"] >= 2023, "w60"].mean()), 0),
                      "a1": c[3], "a1r": c[2], "a1w": [round(float((p > 0).mean() * 100)), round(float((q > 0).mean() * 100))], "a1m": [round(float(p.mean()), 1), round(float(q.mean()), 1)]}
    # 持っているとき
    idx, ci = C.index, {c: i for i, c in enumerate(C.columns)}
    Ov, rows = O.to_numpy(), []
    e0, x0 = idx.searchsorted(pd.to_datetime(sg["ed"])), idx.searchsorted(pd.to_datetime(sg["xd"]))
    dw = np.array([d.weekday() for d in idx])
    for i, (t, a, z, r) in enumerate(zip(sg["tic"], e0, x0, sg["ret"])):
        q = ci.get(t[:-2])
        if q is None or a >= len(idx) or z >= len(idx) or not Ov[a, q] > 0:
            continue
        for p in range(a + 1, z - 1):
            if dw[p] == 2 and Ov[p + 1, q] > 0:
                rows.append((i, idx[p], t[:-2], ((1 + r) * Ov[a, q] / Ov[p + 1, q] - 1) * 100))
    H = pd.DataFrame(rows, columns=["i", "date", "c", "rem"])
    H["rem"] = H["rem"].clip(-50, 100)
    X = add8(M5.state_at(S, B, AV, MA50, C, H["date"], list(H["c"])), S, AV, list(H["c"]), H["date"], 5)
    have = X["sd"].notna() & (X["s"] + X["b"] > 0)
    H["mon"], yy = H["date"].dt.strftime("%Y-%m"), H["date"].dt.year
    H["e"] = H["rem"] - H.groupby("mon")["rem"].transform("mean")
    vh, hh = verdict(X).where(have, ""), holds(X)
    R += ["", f"## 持っているとき（A1 で買った銘柄の、そこから決済までの残りの損益。のべ{int(have.sum()):,}週）", "", "| 状態 | 割合 | 差 " + " | 差 ".join(p[0] for p in P3) + " | 残りの損益そのもの 全期間・2023–26 | プラスの割合 全期間・2023–26 | 全銘柄 60日後（似た銘柄との差）" + "／".join(p[0] for p in P3[:3]) + " | 合格 |", "|---|---|" + "---|" * 8]
    for k, m, ma in [(k, m & have, ha[k]) for k, m in hh.items()] + [("both", (hh["heavy"] | hh["stuck"]) & have, ha["heavy"] | ha["stuck"])] + [(k, have & (vh == k), A["v"] == k) for k in ("ng", "ok", "wk", "nm")]:
        c = [cdiff(H["e"][have & (yy >= a) & (yy < z)], m[have & (yy >= a) & (yy < z)], H["mon"]) for _, a, z in P3]
        p, pr = H.loc[m, "rem"], H.loc[m & (yy >= 2023), "rem"]
        if len(p) < 30:
            continue
        ok = all(c) and c[3]["m"] <= -2.5 * c[3]["se"] and all(x["m"] < 0 for x in c[:3]) and p.mean() < 0 and pr.mean() < 0
        e = [M5.st(A, ma.fillna(False).astype(bool), "e60", a, z, 12) for _, a, z in P3]
        R.append(f"| {NAME.get(k, '上の2つのどちらか')} | {m[have].mean() * 100:.1f}% | " + " | ".join(fc(x) for x in c) + f" | {p.mean():+.1f}%・{pr.mean():+.1f}% | {(p > 0).mean() * 100:.0f}%・{(pr > 0).mean() * 100:.0f}% | " + "／".join(f(x) for x in e[:3]) + f" | {'**合格**' if ok else '—'} |")
        js["h"][k] = {"pass": bool(ok), "d": c[3], "dr": c[2], "rem": [round(float(p.mean()), 1), round(float(pr.mean()), 1)], "win": [round(float((p > 0).mean() * 100)), round(float((pr > 0).mean() * 100))]}
    if save:
        open(os.path.join(M5.OUT, "margin6_eval.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
        json.dump(js, open(os.path.join(M5.R2.ROOT, "docs", "data", "margin_verdict.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("\n".join(R))


if __name__ == "__main__":
    main()
