"""v150 検証：判定のメモに出す「良いサイン（緑）・悪いサイン（赤）」を、A1 の合図（日本株 2008–26）で総当たりに確かめる。

候補（しきい値は検証の前に決めた。サイトの表の値と同じ定義で計算できるものだけ）：
  合図の日の値（rank_trades.json）：RS・出来高倍・上げ%・ADR%・ATR倍・週足Stage・月足パラボリックの月数・★
  株価から：25日線乖離・20日騰落・52週高値からの位置・50日線と200日線・売買代金
比べ方：同じ月の合図の平均との差（yd、%、決済までの1回の損益）で、サインあり − なし。
  標準誤差は同じ月の合図をひとかたまりに。期間：2008–14／2015–19／2020–22／2023–26。
採用（候補が多いので厳しめ）：
  全期間（2008–26）で |差÷標準誤差| ≥ 2.5、かつ 30回以上ある期間の向きが全部同じ（3期間以上）、
  かつどの期間もはっきり逆（差が標準誤差より大きく逆）ではない、かつ合図の5〜60%に当てはまる（多すぎ・少なすぎは目印にならない）
  サインどうしは重なるので、上を通ったサインを同時に入れた回帰（月ごとのかたまりの標準誤差）で上乗せを測り、
  |上乗せ÷標準誤差| ≥ 2 で、どの期間もはっきり逆でないものだけを採用
  （v155 では「注目が先」だけに当てていた。2026-12-24 の監査を受けて全部のサインに当てた。基準の数字は変えていない）
別の期間での確かめ：同じ決まりを 2008–19 だけに当てて選び、2020–26 の差を並べる（表示の判定には使わない）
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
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
HOLD = ("2008–19", "2008", "2020"), ("2020–26", "2020", "2027")   # 別の期間での確かめ：前で選び、後で見る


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
    """あり − なし の平均の差と標準誤差。1本の回帰で測る。
    y は「同じ月の平均との差」なので、同じ月の中で「あり」が上がれば「なし」は必ず下がる。
    以前は2つを別々のものとして誤差を足していて、この連動の分だけ誤差が小さく出ていた（notes/audit-20261224.md）"""
    return adj_effect(y, pd.DataFrame({"m": m.astype(int)}), "m", month.loc[y.index])


def fmt(p):
    return "—" if not p else f"{p['m']:+.1f}±{p['se']:.1f}（{p['n']}）"


def clear(p, sa):
    """はっきり逆（差が標準誤差より大きく逆）でないか"""
    return not (p and np.sign(p["m"]) == -sa and abs(p["m"]) > p["se"])


def select(df, pers, allp, need):
    """候補を1つずつ測り、残ったものを同時に入れて上乗せを測る。need＝向きがそろっていなければならない期間の数"""
    y, month, yr = df["yd"].astype(float) * 100, df["mon"], df["date"].str[:4]
    span = lambda a, z: (yr >= a) & (yr < z)  # noqa: E731
    fns = {k: fn for k, _, _, fn in CANDS}
    out = []
    for key, name, rule, fn in CANDS:
        m = fn(df).fillna(False).astype(bool)
        valid = (df[NEED[key]].notna() if key in NEED else pd.Series(True, index=df.index)) & y.notna()
        whole = valid & span(*allp[1:])
        share = float(m[whole].mean())
        per = [cdiff(y[sub], m[sub], month) for sub in (valid & span(a, z) for _, a, z in pers)]
        al = cdiff(y[whole], m[whole], month)
        ok = [p for p in per if p]
        sign, why = 0, ""
        if al and al["se"] > 0:
            sa, strong, mid = np.sign(al["m"]), abs(al["m"]) / al["se"] >= 2.5, 0.05 <= share <= 0.60
            cons = len(ok) >= need and all(np.sign(p["m"]) == sa for p in ok)
            if strong and cons and mid and all(clear(p, sa) for p in ok):
                sign = int(sa)
            why = ("採用（良い）" if sign > 0 else "採用（悪い）") if sign else (
                "当てはまる合図が多すぎる・少なすぎる" if not mid and strong and cons else
                "全期間の差がはっきりしない" if not strong else "期間で向きが変わる")
        out.append({"k": key, "name": name, "rule": rule, "sign": sign, "why": why, "share": round(share, 3), "per": per, "all": al})
    base = [o["k"] for o in out if o["sign"]]
    if base:
        X = pd.DataFrame({k: fns[k](df).fillna(False).astype(int) for k in base})
        okx = df[["d25", "r20", "att"]].notna().all(axis=1) & y.notna()
        for o in out:
            if not o["sign"]:
                continue
            ad = [adj_effect(y[sub], X[sub], o["k"], month[sub]) for sub in (okx & span(a, z) for _, a, z in list(pers) + [allp])]
            o["adj"], o["adjp"] = ad[-1], ad[:-1]
            z_, s_ = ad[-1], o["sign"]
            if not (z_ and np.sign(z_["m"]) == s_ and abs(z_["m"]) >= 2 * z_["se"] and all(clear(p, s_) for p in ad[:-1])):
                o["sign"], o["why"] = 0, "単独では差があるが、ほかの候補と重なり、このサインだけの効果とは言い切れない"
    return out


def evaluate(df):
    """df（合図ごとの yd・ret・mon・date と候補の値）から、サイトが読む規則と md の行を作る"""
    out = select(df, PERS, ALLP, 3)
    y, month, yr = df["yd"].astype(float) * 100, df["mon"], df["date"].str[:4]
    fns = {k: fn for k, _, _, fn in CANDS}
    L = ["# 判定のメモの良いサイン・悪いサイン（A1 の合図、日本株、自動生成・毎月）", "",
         f"合図 {len(df):,} 回（2008–26）。値＝同じ月の合図の平均との差（％、決済までの1回の損益）の、サインあり − なし ± 標準誤差（同じ月をひとかたまり）（あり の回数）。",
         "採用＝全期間で |差÷標準誤差| ≥ 2.5、30回以上ある期間（3つ以上）の向きが全部同じ、どの期間もはっきり逆ではない、合図の5〜60%に当てはまる。",
         "さらに、ほかの候補を同時に入れても |上乗せ÷標準誤差| ≥ 2 で、どの期間もはっきり逆ではない（下の「上乗せ」）。",
         "注意：上場廃止の銘柄はほぼ入っていない（今の銘柄の一覧から作るため）。損益と勝率そのものは、実際より良く見える。", "",
         "| サイン | 当てはまる割合 | " + " | ".join(p[0] for p in PERS) + f" | {ALLP[0]} | 判定 |", "|---|---|" + "---|" * (len(PERS) + 2)]
    for o in out:
        per, al = o["per"], o["all"]
        o["recent"], o["note"] = 0, ""
        if not o["sign"] and "adj" not in o and per[2] and per[3] and np.sign(per[2]["m"]) == np.sign(per[3]["m"]) and all(abs(p["m"]) >= 2 * p["se"] for p in per[2:]):
            o["recent"] = int(np.sign(per[3]["m"]))
            o["why"] += "・2020年以降だけ" + ("良い" if o["recent"] > 0 else "悪い")
        if o["sign"] and per[3] and per[0] and abs(per[3]["m"]) < 0.5 * abs(per[0]["m"]):
            o["note"] = "直近（2023–26）は弱まっている"
        elif o["sign"] and per[3] and abs(per[3]["m"]) >= 2 * abs(al["m"]):
            o["note"] = "直近（2023–26）ほど強い"
        L.append(f"| {o['name']} | {o['share'] * 100:.0f}% | " + " | ".join(fmt(p) for p in per) + f" | {fmt(al)} | {o['why']}{'・' + o['note'] if o['note'] else ''} |")
    L += ["", "## 上乗せ（単独の条件を通ったサインを同時に入れた回帰。ほかの候補と重なる分を差し引いた差）", "",
          "重なる候補どうしは互いの差を打ち消し合うので、落ちたサインに効果が無いとは限らない。", "",
          "| サイン | " + " | ".join(p[0] for p in PERS) + f" | {ALLP[0]} |", "|---|" + "---|" * (len(PERS) + 1)]
    L += [f"| {o['name']} | " + " | ".join(fmt(p) for p in o["adjp"] + [o["adj"]]) + " |" + ("" if o["sign"] else "  ← 採用しない") for o in out if "adj" in o]

    # 全期間と 2020年以降を並べる（勝率と平均損益は、差し引く前の1回の損益）
    L += ["", "## 勝率と平均損益（単独の条件を通ったサイン。費用0.2%を引いた1回の損益）", "",
          "| サイン | 期間 | 差 | 勝率 あり／なし | 平均損益 あり／なし |", "|---|---|---|---|---|"]
    for o in out:
        if "adj" not in o:
            continue
        m = fns[o["k"]](df).fillna(False).astype(bool)
        valid = (df[NEED[o["k"]]].notna() if o["k"] in NEED else pd.Series(True, index=df.index)) & y.notna()
        for pn, a, z in (ALLP, HOLD[1]):
            s1, s0 = (df["ret"][valid & (yr >= a) & (yr < z) & q] for q in (m, ~m))
            sub = valid & (yr >= a) & (yr < z)
            L.append(f"| {o['name']} | {pn} | {fmt(cdiff(y[sub], m[sub], month))} | {(s1 > 0).mean() * 100:.1f}%／{(s0 > 0).mean() * 100:.1f}% | {s1.mean() * 100:+.2f}%／{s0.mean() * 100:+.2f}% |")

    # 別の期間での確かめ
    pre, post = HOLD
    early = select(df, PERS[:2], pre, 2)
    L += ["", f"## 別の期間での確かめ（{pre[0]} だけで選び、{post[0]} で見る。表示の判定には使わない）", "",
          "単独の条件を通ったものを全部並べる。合図の日で分けているので、2019年末の合図の一部は決済が2020年に入る。", "",
          f"| {pre[0]} で単独の条件を通ったサイン | 上乗せの条件も | 向き | {pre[0]} | {post[0]} | 結果 |", "|---|---|---|---|---|---|"]
    for o in early:
        if "adj" not in o:
            continue
        way = int(np.sign(o["all"]["m"]))
        m = fns[o["k"]](df).fillna(False).astype(bool)
        valid = (df[NEED[o["k"]]].notna() if o["k"] in NEED else pd.Series(True, index=df.index)) & y.notna()
        sub = valid & (yr >= post[1]) & (yr < post[2])
        p = cdiff(y[sub], m[sub], month)
        res = "—" if not p else "逆" if np.sign(p["m"]) != way else "同じ向きで、はっきりした差" if abs(p["m"]) >= 2 * p["se"] else "同じ向きだが、はっきりしない"
        L.append(f"| {o['name']} | {'通った' if o['sign'] else '通らない'} | {'良い' if way > 0 else '悪い'} | {fmt(o['all'])} | {fmt(p)} | {res} |")
    if not any("adj" in o for o in early):
        L.append("| （なし） | | | | | |")

    L += ["", "## 採用したもの", ""] + [f"- {'良い' if o['sign'] > 0 else '悪い'}：{o['name']}（{o['rule']}）全期間 {o['all']['m']:+.1f}±{o['all']['se']:.1f}%{('・' + o['note']) if o['note'] else ''}"
                                         for o in out if o["sign"]] + [""]
    return out, L


def main():
    import research_rank2 as R2          # 株価を取る道具が要るので、ここで読む（上の計算だけなら pandas と numpy で動く。tests/calc が使う）
    from research_margin4 import dl_all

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
    out, L = evaluate(df)
    open(os.path.join(OUT, "signs_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"asof": str(dt.date.today()), "n": len(df), "rules": out},
              open(os.path.join(ROOT, "docs", "data", "sign_rules.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("\n".join(L))


if __name__ == "__main__":
    main()
