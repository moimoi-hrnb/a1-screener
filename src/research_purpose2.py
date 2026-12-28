"""目的別「おすすめ」の条件さがし 2回目。サイトの表にある項目だけを使う。research_purpose.py のデータ（build）を使い回す。

1回目との違い
- 株価そのものは使わない（分割後の値段なので、あとで大きく上がって分割した銘柄ほど安く見える。後知恵になる）。
- 月の表（中期・長期）は、その時点の時価総額（今の時価総額×株価の比）が 日本株300億円以上・米国株100億ドル以上の銘柄だけ。
  米国株の一覧は「今も20億ドル以上」なので、当時すでに大きかった銘柄に限らないと「小さい株が大きくなった」ものばかり拾う。
- 日本株の信用残は2017年から（申込日の5日後に使えるとする。1日平均の出来高は 売買代金の20日平均÷株価）。
- スキャルピングは直近60日の5分足で、5分ごとの値幅・売買代金・呼値（1ティック）との比を見る。
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_purpose as P  # noqa: E402

FE = ["judge", "up", "vol", "wStage", "stage", "mCloud", "mup", "star", "mpA", "mpB", "rs", "adr", "atrx", "tv", "hi20", "d25", "u50", "u200", "tmpl", "h52", "r20", "tvr", "ht", "vcs10", "hp", "lp", "hu", "lu", "secR3", "mkt", "cr"]
P.FE = [f for f in FE if f != "mkt"]
P.CAT |= {"cr"}


def enrich(D, m, tics):
    u = pd.read_csv(os.path.join(P.ROOT, "data", f"universe_{m}.csv"), dtype=str)
    u["t"] = u["code"] + ".T" if m == "jp" else u["code"].str.replace(".", "-", regex=False)
    mc = pd.to_numeric(u.set_index("t")["mcap"], errors="coerce").reindex(tics).to_numpy() / (1e8 if m == "jp" else 1e9)
    return mc


def credit(D, tics):
    from research_margin3 import load
    S, B = load()
    ci = S.columns.get_indexer([t[:-2] for t in tics])[D["tic"].to_numpy().astype(int)]
    ri = S.index.searchsorted(D["date"] - pd.Timedelta(days=5), side="right") - 1
    ok = (ci >= 0) & (ri >= 0) & (D["date"] >= "2017-01-20").to_numpy()
    s = np.where(ok, S.to_numpy(float)[ri, ci], np.nan)
    b = np.where(ok, B.to_numpy(float)[ri, ci], np.nan)
    av = (D["tv"] * 1e8 / D["close"]).to_numpy()
    sd, bd = s / av, b / av
    # research_margin6 の verdict と同じ：3 避ける・1 追い風・2 売り残多め・0 ふつう
    v = np.select([(sd >= 1) | (bd >= 5), (sd > 0) & (sd < .1) & (bd < 1), (sd >= .3) | (sd == 0)], [3., 1., 2.], 0.)
    return np.where(np.isnan(sd) | ~(s + b > 0), np.nan, v)


def rules(m):
    g = lambda e: (lambda d: d.eval(e).to_numpy())  # noqa: E731
    jp = m == "jp"
    hot = "(d25 >= 12 or tvr >= 3.5 or up >= 3 or vol >= 2.2)"
    day = {"過熱": hot, "過熱でない": "not " + hot, "高値から40%以上下": "h52 < 0.6", "同・ATR倍−3未満": "h52 < 0.6 and atrx < -3", "ATR倍−3未満": "atrx < -3", "ATR倍−3未満・過熱でない": "atrx < -3 and not " + hot,
           "高値から30%以上下・ATR倍−2未満": "h52 < 0.7 and atrx < -2", "高値から30%以上下・ADR3以上": "h52 < 0.7 and adr >= 3", "高値から40%以上下・ADR3以上": "h52 < 0.6 and adr >= 3", "高値から40%以上下・ADR3以上・過熱でない": "h52 < 0.6 and adr >= 3 and not " + hot,
           "ADR4以上": "adr >= 4", "ADR4以上・過熱でない": "adr >= 4 and not " + hot, "高値の近く・上昇の並び・過熱でない": "h52 >= 0.95 and tmpl == 1 and not " + hot, "静かな出来高": "vol < 0.55", "静かな出来高・上昇の並び": "vol < 0.55 and tmpl == 1",
           "A1の合図": "judge == 4", "スタンバイ": "judge == 1"}
    lo = "adr < 3" if jp else "adr < 3"
    mon = {"月足上向き": "mup == 1", "月足上向き・週足2": "mup == 1 and wStage == 2", "高値の近く": "h52 >= 0.95", "低ADR": lo, "ADR5以上": "adr >= 5",
           "低ADR・月足上向き・週足2": f"{lo} and mup == 1 and wStage == 2", "低ADR・高値の近く": f"{lo} and h52 >= 0.95", "低ADR・高値の近く・週足2": f"{lo} and h52 >= 0.95 and wStage == 2",
           "低ADR・高値の近く・週足2・月足上向き": f"{lo} and h52 >= 0.95 and wStage == 2 and mup == 1", "同・強い業種": f"{lo} and h52 >= 0.95 and wStage == 2 and mup == 1 and secR3 >= 0.6",
           "低ADR・月足雲の上・200日線の上・安値帯の上": f"{lo} and mCloud == 2 and u200 == 1 and lp == 2", "低ADR・AVWAP両方の上": f"{lo} and hp == 2 and lp == 2", "低ADR・AVWAP両方の上・両方上向き": f"{lo} and hp == 2 and lp == 2 and hu == 1 and lu == 1",
           "低ADR・★": f"{lo} and star == 1", "低ADR・月足パラ13か月以上": f"{lo} and mpA >= 13", "低ADR・スタンバイか合図": f"{lo} and judge >= 1", "スタンバイか合図": "judge >= 1", "低ADR・高値の近く・過熱でない": f"{lo} and h52 >= 0.95 and d25 < 8",
           "低ADR・押し目（上昇の並び・ATR倍1未満）": f"{lo} and tmpl == 1 and atrx < 1 and mup == 1", "ATR倍7以上": "atrx >= 7", "月足上向き・高値の近く・業種上位40%": "mup == 1 and h52 >= 0.95 and secR3 >= 0.6"}
    if jp:
        mon |= {"信用 追い風": "cr == 1", "信用 避ける": "cr == 3", "低ADR・高値の近く・信用避けるを除く": f"{lo} and h52 >= 0.95 and cr != 3", "低ADR・高値の近く・信用追い風": f"{lo} and h52 >= 0.95 and cr == 1"}
        day |= {"信用 追い風": "cr == 1", "信用 避ける": "cr == 3", "高値から40%以上下・信用避けるを除く": "h52 < 0.6 and cr != 3", "高値から40%以上下・信用 避ける": "h52 < 0.6 and cr == 3"}
    return {k: g(v) for k, v in day.items()}, {k: g(v) for k, v in mon.items()}


def fixed(d, y, lag, R, L, title, extra=()):
    d = d[d[y].notna()].copy()
    a, b = np.nanpercentile(d[y], [.1, 99.7])
    d[y] = d[y].clip(a, b)
    d["x"] = d[y] - d.groupby("date")[y].transform("mean")
    L += [f"### 決めた条件：{title}", "", "平均・勝率（差±標準誤差）", "", "| 条件 | " + " | ".join(p[0] for p in P.PER) + " | 1日の数 |", "|---|" + "---|" * 5]
    nd = d["date"].nunique()
    for k, f in {"すべて": lambda q: np.ones(len(q), bool), **R}.items():
        q, r = d[f(d)], []
        for _, a, b in P.PER:
            z = q[q["y"].between(a, b)]
            s = P.stat(z, "x", lag)
            r.append("—" if s is None else f"{z[y].mean():+.2f}・{(z[y] > 0).mean() * 100:.0f}%（{s[0]:+.2f}±{s[1]:.2f}）")
        L.append(f"| {k} | " + " | ".join(r) + f" | {len(q) / nd:.1f} |")
    L.append("")


def five(m, L):
    """直近60日の5分足。前日までの日足の項目（日の表は3日ごとなので、その翌日だけ使う）と結ぶ"""
    import yfinance as yf
    r = P.build(m)
    D, tics = r["D"], r["tics"]
    D = D[D["date"] >= D["date"].max() - pd.Timedelta(days=80)]
    fn = os.path.join(P.CACHE, f"{m}_5m.pkl")
    if os.path.exists(fn):
        A = pickle.load(open(fn, "rb"))
    else:
        big = D.groupby("tic")["tv"].median()
        ids = big[big >= (5 if m == "jp" else 50)].index
        names = [tics[int(i)] for i in ids]
        out = []
        for i in range(0, len(names), 60):
            try:
                raw = yf.download(names[i:i + 60], period="60d", interval="5m", auto_adjust=False, group_by="ticker", threads=True, progress=False)
            except Exception as e:  # noqa: BLE001
                print("5m", e, file=sys.stderr)
                continue
            for t in names[i:i + 60]:
                try:
                    q = raw[t].dropna(subset=["Close"])
                except KeyError:
                    continue
                if len(q) < 500:
                    continue
                q = q.tz_convert("Asia/Tokyo" if m == "jp" else "America/New_York")
                q = q[q["Volume"] > 0]
                day = q.index.tz_localize(None).normalize()
                px = np.unique(np.round(q[["Open", "High", "Low", "Close"]].to_numpy().ravel(), 3))
                df = np.diff(px)
                df = df[df > .0009]
                tick = float(np.percentile(df, 2)) if len(df) else np.nan
                z = pd.DataFrame({"d": day, "rg": ((q["High"] - q["Low"]) / q["Close"] * 100).to_numpy(), "tv": (q["Close"] * q["Volume"]).to_numpy() / (1e8 if m == "jp" else 1e6), "c": q["Close"].to_numpy()})
                g = z.groupby("d").agg(rg5=("rg", "median"), tv5=("tv", "median"), n5=("rg", "size"), c5=("c", "last")).reset_index()
                g["tick"] = tick / g["c5"] * 100
                g["tic"] = float(tics.index(t))
                out.append(g)
        A = pd.concat(out, ignore_index=True)
        pickle.dump(A, open(fn, "wb"))
    cal = np.sort(A["d"].unique())
    k = np.searchsorted(cal, D["date"].to_numpy(), side="right")
    D = D[k < len(cal)].copy()
    D["d"] = cal[k[k < len(cal)]]
    X = D.merge(A, on=["tic", "d"])
    X = X[X["n5"] >= (45 if m == "jp" else 60)]
    X["rt"] = X["rg5"] / X["tick"].clip(lower=.001)
    L += [f"### スキャルピング：直近60日の5分足（{X['tic'].nunique()}銘柄、{X['d'].nunique()}日）", "", "数字は中央値。5分の値幅、5分の売買代金（日本株は億円・米国株は100万ドル）、1ティックの幅、値幅が何ティック分か", "",
          "| 条件（前日の引けで分かる） | 5分の値幅 | 5分の売買代金 | 1ティック | 値幅÷ティック | 値幅−往復2ティック | 翌日の値幅 | 1日の数 |", "|---|---|---|---|---|---|---|---|"]
    t1, t2, t3 = (30, 100, 300) if m == "jp" else (200, 500, 1000)
    C = {"すべて": "adr > 0"}
    for t in (t1, t2, t3):
        C[f"売買代金{t}以上"] = f"tv >= {t}"
        for a in (3, 4, 5, 6):
            C[f"売買代金{t}以上・ADR{a}以上"] = f"tv >= {t} and adr >= {a}"
    C |= {f"売買代金{t1}以上・ADR4以上・出来高1.5倍以上": f"tv >= {t1} and adr >= 4 and vol >= 1.5", f"当日の売買代金{t2}以上・ADR4以上": f"tv1 >= {t2} and adr >= 4", f"当日の売買代金{t2}以上・ADR5以上": f"tv1 >= {t2} and adr >= 5",
          f"売買代金{t1}以上・過熱（強）": f"tv >= {t1} and ht == 2", f"売買代金{t1}以上・代金の急増3倍以上": f"tv >= {t1} and tvr >= 3"}
    for k_, e in C.items():
        q = X.query(e)
        if len(q) < 30:
            continue
        L.append(f"| {k_} | {q['rg5'].median():.3f}% | {q['tv5'].median():.2f} | {q['tick'].median():.3f}% | {q['rt'].median():.1f} | {(q['rg5'] - 2 * q['tick']).median():+.3f}% | {q['rng'].median():.1f}% | {len(q) / X['d'].nunique():.1f} |")
    q = X[X["tv"] >= t1]
    L += ["", f"売買代金{t1}以上の中での順位相関：5分の値幅と " + "、".join(f"{f} {q['rg5'].corr(q[f], method='spearman'):+.2f}" for f in ("adr", "tv", "tvr", "vol", "atrx", "d25", "r20", "h52", "up")),
          "", "値幅−往復2ティックと " + "、".join(f"{f} {(q['rg5'] - 2 * q['tick']).corr(q[f], method='spearman'):+.2f}" for f in ("adr", "tv", "tvr", "vol", "atrx", "d25", "r20", "h52", "up")), ""]


def main():
    L = ["# 目的別おすすめ：条件さがし 2回目（自動生成）", "", __doc__ or "", ""]
    for m in ("jp", "us"):
        r = P.build(m)
        D, M, tics = r["D"], r["M"], r["tics"]
        mc = enrich(D, m, tics)
        last = pd.concat([D[["tic", "date", "close"]], M[["tic", "date", "close"]]]).sort_values("date").groupby("tic")["close"].last()
        for q in (D, M):
            i = q["tic"].to_numpy().astype(int)
            q["mc"] = mc[i] * q["close"].to_numpy() / last.reindex(range(len(tics))).to_numpy()[i]
            q["cr"] = np.nan
            if m == "jp":
                try:
                    q["cr"] = credit(q, tics)
                except Exception as e:  # noqa: BLE001
                    print("credit", e, file=sys.stderr)
        L += [f"## {'日本株' if m == 'jp' else '米国株'}", ""]
        D = D[(D["oc"].abs() < 50) & (D["ngap"].abs() < 50)]
        M = M[M["mc"] >= (300 if m == "jp" else 10)]
        print(m, len(D), len(M), D["cr"].notna().mean(), flush=True)
        try:
            five(m, L)
        except Exception as e:  # noqa: BLE001
            L += [f"5分足は失敗：{e}", ""]
        Rd, Rm = rules(m)
        for y, t in (("oc", "寄りで買って引けで売る"), ("bo", "前日の高値を超えたら買って引けで売る"), ("dip", "寄りから ADR の半分下がったら買って引けで売る")):
            fixed(D, y, 0, Rd, L, t)
        for y, t, lag in (("f120", "120営業日", 6), ("f250", "250営業日", 12)):
            fixed(M, y, lag, Rm, L, t)
        fixed(M[M["dd250"].notna()], "dd250", 12, Rm, L, "250営業日の間の、買値からのいちばん大きな下げ")
        for y, t in (("bo", "前日の高値を超えたら買って引けで売る"), ("oc", "寄りで買って引けで売る")):
            P.explore(D, y, 0, L, t, 5)
        for y, t, lag in (("f120", "120営業日", 6), ("f250", "250営業日", 12)):
            P.explore(M, y, lag, L, t, 8)
        with open(os.path.join(P.OUT, "purpose_explore2.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
