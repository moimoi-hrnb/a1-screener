"""v141 検証：信用残（JPX の実際の数字＝株探と同じ、J-Quants で過去10年分）の良い状態・悪い状態。
データ：build/jq/margin/{日付}.json（Actions のキャッシュ。生データは書き出さない。出すのは集計した数字だけ）
(1) 全銘柄：その週（日）の信用残の状態ごとに、その後20・60営業日の「同じ日の全銘柄の中央値との差」。
    公表は申込日の2営業日後（週末残高は翌週火曜）なので、申込日の3営業日後の終値から測る（先読みしない）
    日ごとにまとめた t 値（同じ日の銘柄は一緒に動くので、日を1点として数える）と、期間別（2016–19／2020–22／2023–26）
(2) A1 の合図：合図の日より前に公表済みの最新の信用残で分けた成績（同じ月の合図の平均との差）
(3) 運用（10・20銘柄、25%をランダムに外して30通り）：「売残が重い」合図を見送る／後回し
出力：research/margin3_eval.md"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_cloud as RC  # noqa: E402
import research_rank2 as R2  # noqa: E402

ROOT = R2.ROOT
OUT = R2.OUT
DIR = os.path.join(ROOT, "build", "jq", "margin")
RUNS = int(os.environ.get("RUNS", "30"))
PERS = [("2016–26", "2016", "2027"), ("2016–19", "2016", "2020"), ("2020–22", "2020", "2023"), ("2023–26", "2023", "2027")]


def load():
    S, B = {}, {}
    for f in sorted(os.listdir(DIR)):
        if os.path.getsize(os.path.join(DIR, f)) <= 5:
            continue
        d = pd.Timestamp(f[:10])
        js = json.load(open(os.path.join(DIR, f)))
        S[d] = {c: v[0] for c, v in js.items()}
        B[d] = {c: v[1] for c, v in js.items()}
    # v146：J-Quants の後（解約後）は、JPX の公開データの週ごとの控え（data/margin_weekly_jp.json、margin_fetch が毎日ためる）を足す
    try:
        wk = json.load(open(os.path.join(ROOT, "data", "margin_weekly_jp.json"), encoding="utf-8"))
    except (OSError, ValueError):
        wk = {}
    lastj = max(S) if S else pd.Timestamp("1900-01-01")
    chk = []
    for k, rec in wk.items():
        d = pd.Timestamp(k)
        rec = {c[:4]: v for c, v in rec.items() if len(c) == 5 and c.endswith("0")} or rec
        if d in S:   # 重なる日は数字が同じか確かめる（J-Quants と JPX は同じ元データ）
            both = [(S[d][c], v[0]) for c, v in rec.items() if c in S[d] and S[d][c]]
            if both:
                chk.append(float(np.median([b_ / a_ for a_, b_ in both])))
        elif d > lastj:
            S[d] = {c: v[0] for c, v in rec.items()}
            B[d] = {c: v[1] for c, v in rec.items()}
    print("jpx weekly added", sum(1 for k in wk if pd.Timestamp(k) > lastj), "overlap ratio", chk[:5], flush=True)
    S, B = pd.DataFrame(S).T.sort_index(), pd.DataFrame(B).T.sort_index()
    # 2026-09-25 からは毎日。週ごとの比較をそろえるため、毎日の分は金曜（なければその週の最後）だけ使う
    wk = S.index.to_period("W-FRI")
    keep = ~pd.Series(wk, index=S.index).duplicated(keep="last").to_numpy()
    return S[keep], B[keep]


def load_adj():
    """信用残を今の株数に直したもの（Yahoo の分割後の出来高と比べるときはこちら。src/splits.py）"""
    import splits
    S, B = load()
    sp = splits.read()
    if not sp:
        raise SystemExit("docs/data/jp_splits.json がない（python src/splits.py --full）")
    F = splits.factor(S.index, S.columns, sp)
    print("splits", len(sp), "adjusted cells", float((F != 1).to_numpy().mean()), flush=True)
    return S.astype(float) * F, B.astype(float) * F


def main():
    S, B = load_adj()
    print("weeks", len(S), S.index[0].date(), S.index[-1].date(), "codes", S.shape[1], flush=True)
    codes = [c for c in S.columns]
    prices = RC.dl([f"{c}.T" for c in codes])
    C = pd.DataFrame({t[:-2]: p["close"] for t, p in prices.items() if p is not None and len(p)}).sort_index()
    V = pd.DataFrame({t[:-2]: p["volume"] for t, p in prices.items() if p is not None and len(p)}).sort_index()
    C = C[C.index >= "2015-06-01"].astype("float32")
    V = V.reindex(C.index).astype("float32")
    # 調整前の出来高（株数の比をそろえる）：RC.dl は調整後の可能性があるので、比はおよそ（分割の多い銘柄で少しずれる）
    AV = V.rolling(20, min_periods=15).mean()
    MA50 = C.rolling(50, min_periods=40).mean()
    idx = C.index
    cols = [c for c in codes if c in C.columns]
    S, B = S[cols], B[cols]
    recs = []
    wkeys = list(S.index)
    for k, d in enumerate(wkeys):
        i0 = idx.searchsorted(d, side="right") - 1
        pos = i0 + 3
        if i0 < 20 or pos >= len(idx):
            continue
        base = C.iloc[pos]
        f20 = C.iloc[pos + 20] / base - 1 if pos + 20 < len(idx) else None
        f60 = C.iloc[pos + 60] / base - 1 if pos + 60 < len(idx) else None
        dd = C.iloc[pos + 1:pos + 61].min() / base - 1 if pos + 60 < len(idx) else None
        s, b = S.iloc[k], B.iloc[k]
        b1 = B.iloc[k - 1] if k >= 1 else None
        b4 = B.iloc[k - 4] if k >= 4 else None
        av = AV.iloc[i0]
        up = C.iloc[i0] > MA50.iloc[i0]
        r20 = C.iloc[i0] / C.iloc[i0 - 20] - 1
        df = pd.DataFrame({"s": s, "b": b, "av": av, "up": up, "r20": r20,
                           "b1": None if b1 is None else b1, "b4": None if b4 is None else b4})
        df["x20"] = None if f20 is None else f20
        df["x60"] = None if f60 is None else f60
        df["dd"] = None if dd is None else dd
        df = df.dropna(subset=["s", "b", "av"])
        df = df[(df["av"] > 0) & df.index.isin(C.columns)]
        df["d"] = d
        recs.append(df.reset_index(names="c"))
    A = pd.concat(recs, ignore_index=True)
    for h in ("x20", "x60"):
        A[h] = A[h].astype(float)
        # v144：価格データの異常値（分割の調整漏れ等で数百倍）が平均を壊していたため、生の騰落率を −90%〜+300% に抑え、
        # さらに日ごとに上下1%で切りそろえる（ウィンソライズ）。t は日を1点として計算
        A.loc[~np.isfinite(A[h]), h] = np.nan
        A[h] = A[h].clip(-0.9, 3.0)
        A[h] = A[h] - A.groupby("d")[h].transform("median")
        lo = A.groupby("d")[h].transform(lambda x: x.quantile(0.01))
        hi = A.groupby("d")[h].transform(lambda x: x.quantile(0.99))
        A[h] = A[h].clip(lo, hi)
    A["ratio"] = np.where(A["s"] > 0, A["b"] / A["s"].clip(lower=1), np.inf)
    A["bd"] = A["b"] / A["av"]
    A["sd"] = A["s"] / A["av"]
    A["bw1"] = A["b"] / A["b1"].astype(float) - 1
    A["bw4"] = A["b"] / A["b4"].astype(float) - 1
    A["y"] = A["d"].dt.year.astype(str)
    A = A[A["b"] + A["s"] > 0]
    print("points", len(A), flush=True)
    L = ["# 信用残（JPX の実際の数字・J-Quants で過去10年）の良い状態・悪い状態（自動生成）", "",
         f"データ：申込日 {S.index[0].date()}〜{S.index[-1].date()} の週末残高（{len(S)}週）、{A['c'].nunique():,}銘柄、{len(A):,}点。申込日の3営業日後の終値から測る（公表後）。",
         "値＝その後の騰落率 − 同じ日の全銘柄の中央値（％）。t＝日ごとにまとめた t 値（日を1点）。勝ち＝その区分の平均が、同じ日のほかの銘柄の平均を上回った日の割合。", ""]

    def cond_rows(title, conds):
        out = [f"## {title}", "", "| 区分 | 見る先 | " + " | ".join(p[0] for p in PERS) + " |", "|---|---|" + "---|" * len(PERS)]
        for nm, m in conds:
            for h in ("x20", "x60"):
                cells = []
                for _, a, z in PERS:
                    sub = A[(A["y"] >= a) & (A["y"] < z)].assign(cnd=m).dropna(subset=[h])
                    g = sub.groupby("d")
                    dif = []
                    for _, y in g:
                        x1, x0 = y[y["cnd"]][h], y[~y["cnd"]][h]
                        if len(x1) >= 10 and len(x0) >= 10:
                            dif.append((x1.mean() - x0.mean()) * 100)
                    if len(dif) < 5:
                        cells.append("—")
                        continue
                    dif = np.array(dif)
                    t = dif.mean() / (dif.std(ddof=1) / np.sqrt(len(dif)))
                    cells.append(f"{dif.mean():+.2f}（t {t:+.1f}・勝ち{(dif > 0).mean():.0%}・{len(dif)}週・{int(sub['cnd'].sum()):,}点）")
                out.append(f"| {nm} | {h[1:]}日後 | " + " | ".join(cells) + " |")
        return out + [""]

    r = A["ratio"]
    L += cond_rows("(1a) 信用倍率（買残÷売残）：その区分 − ほかの銘柄", [
        ("1倍未満（売り長）", r < 1), ("1〜3倍", (r >= 1) & (r < 3)), ("3〜10倍", (r >= 3) & (r < 10)),
        ("10倍以上", (r >= 10) & np.isfinite(r)), ("売残0", ~np.isfinite(r))])
    L += cond_rows("(1b) 売残の重さ（売残÷20日平均出来高）", [
        ("0.3日分未満", A["sd"] < 0.3), ("0.3〜1日分", (A["sd"] >= 0.3) & (A["sd"] < 1)), ("1〜3日分（重い）", (A["sd"] >= 1) & (A["sd"] < 3)), ("3日分以上（とても重い）", A["sd"] >= 3)])
    L += cond_rows("(1c) 買残の重さ（買残÷20日平均出来高）", [
        ("1日分未満（軽い）", A["bd"] < 1), ("1〜5日分", (A["bd"] >= 1) & (A["bd"] < 5)), ("5〜10日分", (A["bd"] >= 5) & (A["bd"] < 10)), ("10日分以上（重い）", A["bd"] >= 10)])
    L += cond_rows("(1d) 買残の増減", [
        ("1週で+20%以上増", A["bw1"] >= 0.2), ("1週で−20%以上減", A["bw1"] <= -0.2), ("4週で+50%以上増", A["bw4"] >= 0.5), ("4週で−30%以上減", A["bw4"] <= -0.3)])
    L += cond_rows("(1e) 組み合わせ", [
        ("売り長 × 50日線の上（踏み上げ候補）", (r < 1) & (A["up"] == True)),  # noqa: E712
        ("買残が重い（5日分以上）× 50日線の下（しこり）", (A["bd"] >= 5) & (A["up"] == False)),  # noqa: E712
        ("20日で+15%以上 × 買残4週で+50%以上", (A["r20"] >= 0.15) & (A["bw4"] >= 0.5)),
        ("売残が重い（1日分以上）× 50日線の上", (A["sd"] >= 1) & (A["up"] == True))])  # noqa: E712

    # (2) A1 の合図
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    df = df[df["date"] >= "2016-01-15"].reset_index(drop=True)
    wk = S.index
    sdv, bdv, rv = np.full(len(df), np.nan), np.full(len(df), np.nan), np.full(len(df), np.nan)
    for i, (dte, tic) in enumerate(zip(df["date"], df["tic"])):
        c = tic[:-2]
        if c not in S.columns:
            continue
        t = pd.Timestamp(dte)
        j = wk.searchsorted(t - pd.Timedelta(days=5), side="right") - 1   # 合図の日より前に公表済み（申込日の5日以上あと）
        if j < 0:
            continue
        s, b = S.iat[j, S.columns.get_loc(c)], B.iat[j, B.columns.get_loc(c)]
        p = idx.searchsorted(t, side="right") - 1
        av = AV.iat[p, AV.columns.get_loc(c)] if c in AV.columns and p >= 0 else np.nan
        if s == s and b == b and av == av and av > 0:
            sdv[i], bdv[i] = s / av, b / av
            rv[i] = b / s if s > 0 else np.inf
    df["sd"], df["bd"], df["ratio"] = sdv, bdv, rv
    lr = np.log1p(df["ret"].clip(-0.99, None))
    L += ["## (2) A1 の合図（日本株）：合図の前に公表済みの信用残で分けた成績", "",
          "値＝同じ月の合図の平均との差（％）±標準誤差／対数平均（％）／回数", "",
          "| 区分 | " + " | ".join(p[0] for p in PERS) + " |", "|---|" + "---|" * len(PERS)]
    for nm, m in (("売残が重い（1日分以上）", df["sd"] >= 1), ("売残が軽い（1日分未満）", df["sd"] < 1),
                  ("売り長（1倍未満）", df["ratio"] < 1), ("1〜10倍", (df["ratio"] >= 1) & (df["ratio"] < 10)), ("10倍以上", df["ratio"] >= 10),
                  ("買残が重い（5日分以上）", df["bd"] >= 5), ("信用残なし（貸借でない等）", df["sd"].isna())):
        cells = []
        for _, a, z in PERS:
            mm = m & (df["date"].str[:4] >= a) & (df["date"].str[:4] < z)
            n = int(mm.sum())
            if n < 30:
                cells.append(f"—（{n}回）")
                continue
            yd = df.loc[mm, "yd"] * 100
            cells.append(f"{yd.mean():+.2f}±{yd.std() / np.sqrt(n):.2f}／{lr[mm].mean() * 100:+.1f}／{n}")
        L.append(f"| {nm} | " + " | ".join(cells) + " |")
    L.append("")

    # (3) 運用
    heavy = np.nan_to_num(df["sd"].to_numpy(), nan=0) >= 1
    adr = np.nan_to_num(-np.abs(df["adr"].astype(float).to_numpy() - 2.5), nan=-99)
    allk = np.ones(len(df), bool)
    variants = {"今のサイト（ADR% 2.5に近い順）": (adr, allk), "売残が重い合図を見送る": (adr, ~heavy), "売残が重い合図を後回し": (adr - 100 * heavy, allk)}
    dl0 = RC.dl
    pr = RC.dl(sorted(set(df["tic"])))
    RC.dl = lambda tickers, adjusted=False: {t: pr[t] for t in tickers if t in pr}
    P = R2.portfolio_setup(df)
    RC.dl = dl0
    base_k = "今のサイト（ADR% 2.5に近い順）"
    PER2 = [p for p in R2.PER]
    for slots in (10, 20):
        rng = np.random.default_rng(43)
        acc = {k: [] for k in variants}
        for rr in range(RUNS):
            drop = rng.random(len(df)) >= 0.25
            for k, (key, kp) in variants.items():
                acc[k].append(R2.metrics(P["cal"], R2.sim(P, drop & kp, np.asarray(key, float), slots)))
        L += [f"## (3) 運用 {slots}銘柄（2016–26 の合図だけ。年率％／最大の落ち込み％、{RUNS}通り）", "", "| 方式 | " + " | ".join(p[0] for p in PER2) + " | 今との差（年ごとに勝った数） |", "|---|" + "---|" * (len(PER2) + 1)]
        ys = [Y for Y in range(2016, 2027)]
        for k in variants:
            cells = []
            for pn, *_ in PER2:
                c_ = np.array([m[pn][0] for m in acc[k]]); d_ = np.array([m[pn][1] for m in acc[k]])
                cells.append(f"{c_.mean():.1f}／{d_.mean():.0f}")
            wins = sum(1 for Y in ys if np.mean([m[Y][0] for m in acc[k]]) > np.mean([m[Y][0] for m in acc[base_k]]))
            L.append(f"| {k} | " + " | ".join(cells) + f" | {wins}/{len(ys)} |")
        L += ["", "| 方式 | " + " | ".join(str(Y) for Y in ys) + " |", "|---|" + "---|" * len(ys)]
        for k in variants:
            L.append(f"| {k} | " + " | ".join(f"{np.mean([m[Y][0] for m in acc[k]]):+.0f}" for Y in ys) + " |")
        L.append("")
    open(os.path.join(OUT, "margin3_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
