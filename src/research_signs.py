"""v150 検証：判定のメモに出す「良いサイン（緑）・悪いサイン（赤）」を、A1 の合図（日本株 2008–26）で総当たりに確かめる。

候補（しきい値は検証の前に決めた。サイトの表の値と同じ定義で計算できるものだけ）：
  合図の日の値（rank_trades.json）：RS・出来高倍・上げ%・ADR%・ATR倍・週足Stage・月足パラボリックの月数・★
  株価から：25日線乖離・20日騰落・52週高値からの位置・50日線と200日線・売買代金
比べ方：同じ月の合図の平均との差（yd、%、決済までの1回の損益）で、サインあり − なし。
  標準誤差は同じ月の合図をひとかたまりに。期間：2008–14／2015–19／2020–22／2023–26。
採用（候補が多いので厳しめ）：
  全期間（2008–26）で |差÷標準誤差| ≥ 2.5、かつ 30回以上ある期間の向きが全部同じ（3期間以上）、
  かつどの期間もはっきり逆（差が標準誤差より大きく逆）ではない、かつ合図の5〜60%に当てはまる（多すぎ・少なすぎは目印にならない）
v155：「注目が先」（売買代金は増えたが株価はまだ）は「25日線に近い」などと重なりうるので、採用済みのほかのサインを同時に入れた回帰
  （月ごとのかたまりの標準誤差）で上乗せを測り、|上乗せ÷標準誤差| ≥ 2 で、どの期間もはっきり逆でないときだけ採用（条件は結果を見る前に決めた）
直近（2020–26）だけで一貫するものは「参考」として記録（色なし）。
出力：research/signs_eval.md、docs/data/sign_rules.json（サイトが読む。毎月作り直し）
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_rank2 as R2  # noqa: E402
from research_margin4 import dl_all  # noqa: E402

ROOT = R2.ROOT
OUT = R2.OUT
PERS = [("2008–14", "2008", "2015"), ("2015–19", "2015", "2020"), ("2020–22", "2020", "2023"), ("2023–26", "2023", "2027")]
ALLP = ("2008–26", "2008", "2027")

# key, 名前, 説明（サイトの値での定義）, 式（df の列）
CANDS = [
    ("rs95", "RS 95以上", "RS（相対的な強さの順位）が95以上", lambda d: d["rs"] >= 95),
    ("rs80", "RS 80未満", "RS が80未満", lambda d: d["rs"] < 80),
    ("vol2", "出来高 2倍以上", "合図の日の出来高が20日平均の2倍以上", lambda d: d["vol"] >= 2),
    ("vol12", "出来高 1.2倍未満", "合図の日の出来高が20日平均の1.2倍未満", lambda d: d["vol"] < 1.2),
    ("up8", "上げ 8%以上", "合図の日の騰落率が+8%以上", lambda d: d["up"] >= 8),
    ("up2", "上げ 2%未満", "合図の日の騰落率が+2%未満", lambda d: d["up"] < 2),
    ("adrm", "値幅ほどよい（ADR% 2〜3.5）", "ADR%（1日の値幅の平均）が2〜3.5", lambda d: (d["adr"] >= 2) & (d["adr"] <= 3.5)),
    ("adrh", "値幅大（ADR% 6以上）", "ADR% が6以上", lambda d: d["adr"] >= 6),
    ("atrh", "ATR倍 8以上", "50日線からの距離が ATR の8倍以上", lambda d: d["atrx"] >= 8),
    ("wst2", "週足 Stage2", "週足の Stage が2（上昇の段階）", lambda d: d["wst"] == 2),
    ("mpa0", "月足パラボリック下向き", "月足のパラボリックが下向き", lambda d: d["mpA"] == 0),
    ("mpa13", "月足パラボリック上向き13か月以上", "月足のパラボリックが上向きになって13か月以上", lambda d: d["mpA"] >= 13),
    ("star", "★あり", "★（月足のパラボリックが上向きに変わって1〜3か月）", lambda d: d["star"] == 1),
    ("d25l", "25日線に近い（+8%以内）", "25日線からの乖離が+8%以内", lambda d: d["d25"] <= 8),
    ("d25h", "25日線から離れすぎ（+20%以上）", "25日線からの乖離が+20%以上", lambda d: d["d25"] >= 20),
    ("r20h", "20日で+30%以上", "20日の騰落率が+30%以上", lambda d: d["r20"] >= 30),
    ("r20l", "20日で+5%以下", "20日の騰落率が+5%以下", lambda d: d["r20"] <= 5),
    ("hi95", "52週高値の近く（95%以上）", "終値が52週高値の95%以上", lambda d: d["h52"] >= 0.95),
    ("hi75", "52週高値から遠い（75%未満）", "終値が52週高値の75%未満", lambda d: d["h52"] < 0.75),
    ("tmpl", "50日線＞200日線の上", "終値が50日線の上、50日線が200日線の上", lambda d: d["tmpl"] == 1),
    ("u200n", "200日線の下", "終値が200日線の下", lambda d: d["u200"] == 0),
    ("tv10", "売買代金 10億円以上", "売買代金20日平均が10億円以上", lambda d: d["tv"] >= 10),
    ("attf", "注目が先（売買代金は増、株価はまだ）", "20日平均の売買代金が120日平均より（市場全体の増減を差し引いて）増え、20日の騰落率が+10%未満", lambda d: (d["att"] > 0) & (d["r20"] < 10)),
    ("tv1", "売買代金 1億円未満", "売買代金20日平均が1億円未満", lambda d: d["tv"] < 1),
]


NEED = {"d25l": "d25", "d25h": "d25", "r20h": "r20", "r20l": "r20", "hi95": "h52", "hi75": "h52", "tmpl": "tmpl", "u200n": "u200",
        "tv10": "tv", "tv1": "tv", "attf": "att"}
GATE = {"attf"}   # 上乗せ（ほかのサインを差し引いた差）も条件にするもの


def adj_effect(y, X, col, month):
    """y を X（0/1 の列）に同時に回帰したときの col の係数と、月ごとのかたまりの標準誤差"""
    if X[col].sum() < 30 or (1 - X[col]).sum() < 30:
        return None
    keep = [col] + [c for c in X.columns if c != col and 0 < X[c].sum() < len(X)]
    A = np.column_stack([np.ones(len(X)), X[keep].to_numpy(float)])
    b, *_ = np.linalg.lstsq(A, y.to_numpy(float), rcond=None)
    u = pd.DataFrame(A * (y.to_numpy(float) - A @ b)[:, None]).groupby(month.to_numpy()).sum().to_numpy()
    iv = np.linalg.pinv(A.T @ A)
    V = iv @ (u.T @ u) @ iv
    return {"m": round(float(b[1]), 2), "se": round(float(np.sqrt(V[1, 1])), 2), "n": int(X[col].sum())}


def cdiff(y, m, month):
    y1, y0 = y[m], y[~m]
    if len(y1) < 30 or len(y0) < 30:
        return None

    def cse(v):
        e = (v - v.mean()).groupby(month[v.index]).sum()
        return float((e ** 2).sum()) / len(v) ** 2
    return {"m": round(float(y1.mean() - y0.mean()), 2), "se": round(float(np.sqrt(cse(y1) + cse(y0))), 2), "n": int(len(y1))}


def main():
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    df = df[df["date"] >= "2008-01-01"].reset_index(drop=True)
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    mkt = {f"{c}.T" for c in uni["code"]}   # 市場全体の売買代金（注目の増え方から差し引く）
    prices = dl_all(sorted(set(df["tic"]) | mkt))
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    V = pd.DataFrame({t: p["volume"] for t, p in prices.items()}).reindex(C.index)
    C, V = C.astype("float64"), V.astype("float64")
    ma25, ma50, ma200 = C.rolling(25, min_periods=20).mean(), C.rolling(50, min_periods=40).mean(), C.rolling(200, min_periods=150).mean()
    h252 = C.rolling(252, min_periods=120).max()
    tv = (C * V).rolling(20, min_periods=10).mean() / 1e8
    TVD = C * V
    mt = TVD[[c for c in TVD.columns if c in mkt]].sum(axis=1)
    att = ((TVD.rolling(20, min_periods=14).mean() / TVD.rolling(120, min_periods=84).mean())
           .div(mt.rolling(20, min_periods=14).mean() / mt.rolling(120, min_periods=84).mean(), axis=0) - 1) * 100
    pos = C.index.searchsorted(pd.to_datetime(df["date"]), side="right") - 1
    cols = {k: np.full(len(df), np.nan) for k in ("d25", "r20", "h52", "tmpl", "u200", "tv", "att")}
    for i, (p, t) in enumerate(zip(pos, df["tic"])):
        if t not in C.columns or p < 200:
            continue
        j = C.columns.get_loc(t)
        c = C.iat[p, j]
        if not c == c:
            continue
        cols["d25"][i] = (c / ma25.iat[p, j] - 1) * 100
        cols["r20"][i] = (c / C.iat[p - 20, j] - 1) * 100
        cols["h52"][i] = c / h252.iat[p, j]
        m50, m200 = ma50.iat[p, j], ma200.iat[p, j]
        cols["tmpl"][i] = float(c > m50 and m50 > m200) if m200 == m200 else np.nan
        cols["u200"][i] = float(c > m200) if m200 == m200 else np.nan
        cols["tv"][i] = tv.iat[p, j]
        cols["att"][i] = att.iat[p, j]
    for k, v in cols.items():
        df[k] = v
    print("signals", len(df), "with prices", int(df["d25"].notna().sum()), flush=True)
    y = df["yd"].astype(float) * 100
    month = df["mon"]
    yr = df["date"].str[:4]
    out, L = [], ["# 判定のメモの良いサイン・悪いサイン（A1 の合図、日本株、自動生成・毎月）", "",
                  f"合図 {len(df):,} 回（2008–26）。値＝同じ月の合図の平均との差（％、決済までの1回の損益）の、サインあり − なし ± 標準誤差（同じ月をひとかたまり）（あり の回数）。",
                  "採用＝全期間で |差÷標準誤差| ≥ 2.5、30回以上ある期間（3つ以上）の向きが全部同じ、どの期間もはっきり逆ではない、合図の5〜60%に当てはまる。", "",
                  "| サイン | 当てはまる割合 | " + " | ".join(p[0] for p in PERS) + f" | {ALLP[0]} | 判定 |", "|---|---|" + "---|" * (len(PERS) + 2)]
    for key, name, rule, fn in CANDS:
        m = fn(df).fillna(False).astype(bool)
        valid = df[NEED[key]].notna() if key in NEED else pd.Series(True, index=df.index)
        share = float(m[valid].mean())
        per = []
        for pn, a, z in PERS:
            sub = valid & (yr >= a) & (yr < z)
            per.append(cdiff(y[sub], m[sub], month))
        sub = valid & (yr >= ALLP[1]) & (yr < ALLP[2])
        al = cdiff(y[sub], m[sub], month)
        ok = [p for p in per if p]
        sign = 0
        why = ""
        if al and al["se"] > 0:
            sa = np.sign(al["m"])
            cons = len(ok) >= 3 and all(np.sign(p["m"]) == sa for p in ok)
            noop = not any(np.sign(p["m"]) == -sa and abs(p["m"]) > p["se"] for p in ok)
            if abs(al["m"]) / al["se"] >= 2.5 and cons and noop and 0.05 <= share <= 0.60:
                sign = int(sa)
            why = ("採用（良い）" if sign > 0 else "採用（悪い）") if sign else (
                "当てはまる合図が多すぎる・少なすぎる" if not 0.05 <= share <= 0.60 and abs(al["m"]) / al["se"] >= 2.5 and cons else
                "全期間の差がはっきりしない" if abs(al["m"]) / al["se"] < 2.5 else "期間で向きが変わる")
        recent = 0
        if not sign and per[2] and per[3] and np.sign(per[2]["m"]) == np.sign(per[3]["m"]) and all(abs(p["m"]) >= 2 * p["se"] for p in per[2:]):
            recent = int(np.sign(per[3]["m"]))
            why += "・2020年以降だけ" + ("良い" if recent > 0 else "悪い")
        note = ""
        if sign and ok and per[3] and per[0] and abs(per[3]["m"]) < 0.5 * abs(per[0]["m"]):
            note = "直近（2023–26）は弱まっている"
        elif sign and per[3] and abs(per[3]["m"]) >= 2 * abs(al["m"]):
            note = "直近（2023–26）ほど強い"
        f = lambda p: "—" if not p else f"{p['m']:+.1f}±{p['se']:.1f}（{p['n']}）"  # noqa: E731
        L.append(f"| {name} | {share * 100:.0f}% | " + " | ".join(f(p) for p in per) + f" | {f(al)} | {why}{'・' + note if note else ''} |")
        out.append({"k": key, "name": name, "rule": rule, "sign": sign, "recent": recent, "why": why, "note": note,
                    "share": round(share, 3), "per": per, "all": al})
    # 上乗せ：採用済みのサインを同時に入れて、それぞれの差を測り直す
    base = [o["k"] for o in out if o["sign"]]
    fns = {k: f_ for k, _, _, f_ in CANDS}
    X = pd.DataFrame({k: fns[k](df).fillna(False).astype(int) for k in base})
    okx = df[["d25", "r20", "att"]].notna().all(axis=1) & y.notna()
    L += ["", "## 上乗せ（採用済みのサインを同時に入れた回帰。ほかのサインで説明できる分を差し引いた差）", "",
          "| サイン | " + " | ".join(p[0] for p in PERS) + f" | {ALLP[0]} |", "|---|" + "---|" * (len(PERS) + 1)]
    for o in out:
        if not o["sign"]:
            continue
        ad = []
        for _, a, z in PERS + [ALLP]:
            sub = okx & (yr >= a) & (yr < z)
            ad.append(adj_effect(y[sub], X[sub], o["k"], month[sub]))
        o["adj"], o["adjp"] = ad[-1], ad[:-1]
        if o["k"] in GATE:
            z_, s_ = ad[-1], o["sign"]
            good = z_ and np.sign(z_["m"]) == s_ and abs(z_["m"]) >= 2 * z_["se"] and not any(p and np.sign(p["m"]) == -s_ and abs(p["m"]) > p["se"] for p in ad[:-1])
            if not good:
                o["sign"], o["why"] = 0, "単独では差があるが、ほかのサインで説明できる（上乗せがはっきりしない）"
        L.append(f"| {o['name']} | " + " | ".join(f(p) for p in ad) + " |" + ("" if o["sign"] else "  ← 採用しない"))
    L += ["", "## 採用したもの", ""] + [f"- {'良い' if o['sign'] > 0 else '悪い'}：{o['name']}（{o['rule']}）全期間 {o['all']['m']:+.1f}±{o['all']['se']:.1f}%{('・' + o['note']) if o['note'] else ''}"
                                         for o in out if o["sign"]] + [""]
    open(os.path.join(OUT, "signs_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"asof": str(dt.date.today()), "n": len(df), "rules": out},
              open(os.path.join(ROOT, "docs", "data", "sign_rules.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
