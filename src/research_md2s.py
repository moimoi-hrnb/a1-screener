"""v140 検証（提案B・C）
(B) 「合図の前5日に移動平均乖離率（21日）が +2σ を超えた」合図を、見送る／後回しにすると運用成績は良くなるか（日本株、10・20銘柄）
    今のサイトの並び（★が先・ADR% 2.5に近い順。research_sector と同じ運用の作り方）に、
      ・+2σ超えの合図を見送る
      ・+2σ超えの合図を後回し（同じ日に空きがあれば買う）
      ・逆に −2σ割れの合図を先に
    を足して、2008–19（作る期間）・2020–26（確かめる期間）、25%をランダムに外して30通り
(C) 業種の強さ（上位40%か）の効き目が、どのくらいの期間で入れ替わるか（検証の頻度を決めるため）
    半年ごとの「上位40% − それ以外」（同じ月の合図の平均との差、％）の並び、符号が変わった回数、同じ符号が続いた長さ、
    直前1年の向きで次の半年の向きを当てられた割合（＝1年分のデータで判断すると、次の半年に当たる確率）
出力：research/md2s_summary.md"""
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
RUNS = int(os.environ.get("RUNS", "30"))


def main():
    res = json.load(open(os.path.join(OUT, "rank_trades.json")))
    df = R2.RK.prep(res["jp"])
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    sec = {f"{c}.T": s for c, s in zip(uni["code"], uni["sector"].fillna(""))}
    tick = sorted(set(sec) | set(df["tic"]))
    prices = RC.dl(tick)
    C = pd.DataFrame({t: p["close"] for t, p in prices.items()}).sort_index()
    C = C[C.index >= pd.Timestamp("1999-06-01")].astype("float32")
    pos = C.index.get_indexer(pd.to_datetime(df["date"]))
    ci = C.columns.get_indexer(df["tic"])
    ok = (pos >= 0) & (ci >= 0)

    def pick(X):
        a = np.full(len(df), np.nan)
        a[ok] = X.to_numpy()[pos[ok], ci[ok]]
        return a
    d = (C / C.rolling(21, min_periods=21).mean() - 1) * 100
    mu = d.rolling(42, min_periods=42).mean()
    sd = d.rolling(42, min_periods=42).std()
    up5 = (d > mu + 2 * sd).astype("float32").rolling(5, min_periods=1).max()
    dn0 = (d < mu - 2 * sd).astype("float32")
    U5 = np.nan_to_num(pick(up5), nan=0) > 0
    D0 = np.nan_to_num(pick(dn0), nan=0) > 0
    cols = [c for c in C.columns if sec.get(c)]
    g = pd.Series({c: sec[c] for c in cols})
    med = (C[cols] / C[cols].shift(63) - 1).T.groupby(g).median().T
    cnt = C[cols].notna().T.groupby(g).sum().T
    RS = med.where(cnt >= 5).rank(axis=1, pct=True)
    gi = RS.columns.get_indexer([sec.get(t, "") for t in df["tic"]])
    v = np.full(len(df), np.nan)
    okg = (pos >= 0) & (gi >= 0)
    v[okg] = RS.to_numpy()[pos[okg], gi[okg]]
    df["sec"] = v
    print("U5 share", U5.mean(), "D0 share", D0.mean(), flush=True)

    L = ["# 提案B・C の検証（自動生成）", ""]
    # ---- (B) 運用
    adr = np.nan_to_num(-np.abs(df["adr"].astype(float).to_numpy() - 2.5), nan=-99)
    allk = np.ones(len(df), bool)
    variants = {
        "今のサイト（ADR% 2.5に近い順）": (adr, allk),
        "+2σ超え（前5日）の合図を見送る": (adr, ~U5),
        "+2σ超え（前5日）の合図を後回し": (adr - 100 * U5, allk),
        "−2σ割れの合図を先に": (adr + 100 * D0, allk),
        "ランダム": (np.random.default_rng(5).random(len(df)), allk),
    }
    RC_dl = RC.dl
    RC.dl = lambda tickers, adjusted=False: {t: prices[t] for t in tickers if t in prices}
    P = R2.portfolio_setup(df)
    RC.dl = RC_dl
    PER = R2.PER
    base_k = "今のサイト（ADR% 2.5に近い順）"
    L += [f"合図 {len(df)} 回。前5日に+2σ超え {U5.mean() * 100:.0f}%、合図の日に−2σ割れ {D0.mean() * 100:.1f}%。", ""]
    for slots in (10, 20):
        rng = np.random.default_rng(41)
        acc = {k: [] for k in variants}
        for r in range(RUNS):
            drop = rng.random(len(df)) >= 0.25
            for k, (key, kp) in variants.items():
                acc[k].append(R2.metrics(P["cal"], R2.sim(P, drop & kp, np.asarray(key, float), slots)))
            print("slots", slots, "run", r, flush=True)
        base = acc[base_k]
        L += [f"## (B) 運用 {slots}銘柄（年率％±標準誤差／最大の落ち込み％、{RUNS}通り）", "",
              "| 方式 | " + " | ".join(p[0] for p in PER) + " | 今との差 作る期間 | 今との差 確かめる期間 | 今に勝った年 |", "|---|" + "---|" * (len(PER) + 3)]
        for k in variants:
            cells = []
            for pn, *_ in PER:
                c = np.array([m[pn][0] for m in acc[k]]); dd = np.array([m[pn][1] for m in acc[k]])
                cells.append(f"{c.mean():.1f}±{c.std(ddof=1) / np.sqrt(RUNS):.1f}／{dd.mean():.0f}")
            dif = []
            for pn in ("2008–19（作る期間）", "2020–26（確かめる期間）"):
                x = np.array([acc[k][i][pn][0] - base[i][pn][0] for i in range(RUNS)])
                dif.append(f"{x.mean():+.2f}±{x.std(ddof=1) / np.sqrt(RUNS):.2f}")
            wins = sum(1 for Y in range(2008, 2027) if np.mean([m[Y][0] for m in acc[k]]) > np.mean([m[Y][0] for m in base]))
            L.append(f"| {k} | " + " | ".join(cells) + " | " + " | ".join(dif) + f" | {wins}/19 |")
        L += ["", f"単年の損益％（{slots}銘柄）", "| 方式 | " + " | ".join(str(Y) for Y in range(2008, 2027)) + " |", "|---|" + "---|" * 19]
        for k in variants:
            L.append(f"| {k} | " + " | ".join(f"{np.mean([m[Y][0] for m in acc[k]]):+.0f}" for Y in range(2008, 2027)) + " |")
        L.append("")
    # ---- (C) 業種の効き目の入れ替わり
    df["half"] = df["date"].str[:4] + np.where(df["date"].str[5:7].astype(int) <= 6, "前", "後")
    hs = []
    for h, y in df.dropna(subset=["sec"]).groupby("half"):
        a, b = y[y["sec"] > 0.6]["yd"], y[y["sec"] <= 0.6]["yd"]
        if len(a) >= 30 and len(b) >= 30:
            hs.append((h, (a.mean() - b.mean()) * 100, len(y)))
    H = pd.DataFrame(hs, columns=["half", "diff", "n"])
    sg = np.sign(H["diff"].to_numpy())
    flips = int((sg[1:] != sg[:-1]).sum())
    runs_, cur = [], 1
    for i in range(1, len(sg)):
        if sg[i] == sg[i - 1]:
            cur += 1
        else:
            runs_.append(cur)
            cur = 1
    runs_.append(cur)
    hit1 = [np.sign(H["diff"].iloc[i - 2:i].mean()) == sg[i] for i in range(2, len(H))]
    hit2 = [np.sign(H["diff"].iloc[i - 4:i].mean()) == sg[i] for i in range(4, len(H))]
    hit05 = [sg[i - 1] == sg[i] for i in range(1, len(H))]
    L += ["## (C) 業種の強さ（上位40%）の効き目は、どのくらいで入れ替わるか", "",
          "半年ごとの「上位40%の合図 − それ以外の合図」（同じ月の合図の平均との差の平均、％）", "",
          "| 半年 | 差（％） | 合図の数 |", "|---|---|---|"] + [f"| {h} | {d_:+.2f} | {n} |" for h, d_, n in hs] + [
          "", f"- 半年 {len(H)} 回のうち、向き（プラス・マイナス）が変わったのは {flips} 回。同じ向きが続いた長さ（半年の数）：{runs_}",
          f"- 直前の半年の向きが次の半年も同じだった割合：{np.mean(hit05):.0%}（{len(hit05)}回）",
          f"- 直前1年（半年2つ）の向きが次の半年に当たった割合：{np.mean(hit1):.0%}（{len(hit1)}回）",
          f"- 直前2年（半年4つ）の向きが次の半年に当たった割合：{np.mean(hit2):.0%}（{len(hit2)}回）", ""]
    open(os.path.join(OUT, "md2s_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
