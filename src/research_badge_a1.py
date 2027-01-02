"""TradingView の左の札は、A1 の買いの合図の日に、見送る・優先する根拠になるか。

計算の前に固定：
- 合図と損益：research/rank_trades.json の日本株・米国株、2008年〜。翌朝の寄りで買い、A1 の売買手順で決済するまで（費用込み）。いまも上場している銘柄だけ
- 札：合図の日の引けまでで決まる、日足の状態。決め方は札の根拠にした検証と同じ（research_badge4・rsi_state・dev_state・trend_state・vcs_state・volbal5 の feats をそのまま使う）
- 紫の数：RSI 70以上・乖離 +2σ超え・ATR 過熱・売買代金の買われすぎ のうち、いくつ出ているか
- 値：同じ月の合図どうしで、その札の合図 − そうでない合図（％、損益は −50〜+100% で頭打ち）。誤差は同じ月をひとかたまり
- 合格：2008–26年で |t|≥3、前半（2008–16）と後半（2017–26）でどちらも |t|≥2、2008–14・2015–19・2020–26・2023–26 の向きが全部同じ。マイナスなら「見送る」、プラスなら「優先」
- −8%以下の損になった割合も出す（参考。合格には使わない）
出力：research/badge_a1_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_badge4 as B4  # noqa: E402
import research_dev_state as DV  # noqa: E402
import research_rsi_state as RS  # noqa: E402
import research_trend_state as TS  # noqa: E402
import research_vcs_state as VS  # noqa: E402
import research_volbal5 as V5  # noqa: E402
from research_hot_a1 import PER, ROOT, ols  # noqa: E402


def states(d, jp):
    """その銘柄の、札の状態（日ごと）"""
    F = [m.feats(d, jp) for m in (B4, DV, RS, TS, VS, V5)]
    if F[0] is None:
        return None
    b, v, r, t, c, h = F
    o = pd.DataFrame(index=b.index)
    o["RSI 過熱（80以上）"], o["RSI 買われすぎ（70〜79）"] = r["RSI 80以上"], r["RSI 70〜80"]
    o["乖離 過熱"] = v["＋2σ超え"]
    o["ATR 過熱"], o["ATR 過熱（ゾーンの外側より上）"] = b["ATR 過熱"], b["ATR 過熱（ゾーンの外側より上）"]
    o["売買代金 買われすぎ"] = h["紫 30以上・3億円以上"]
    n = o["RSI 過熱（80以上）"].astype(int) + o["RSI 買われすぎ（70〜79）"] + o["乖離 過熱"] + o["ATR 過熱"] + o["売買代金 買われすぎ"]
    for k in (0, 1, 2, 3, 4):
        o[f"紫の数 {k}"] = n == k
    o["紫の数 2以上"], o["紫の数 3以上"] = n >= 2, n >= 3
    for k in ("AVWAP 帯の上", "AVWAP 帯の上：今日入った", "AVWAP 接近", "AVWAP 帯の間", "AVWAP 帯の下", "GMMA 上昇", "GMMA 調整中", "GMMA 反発中", "GMMA 下降", "波 上昇", "波 調整中", "波 反発中", "波 下降"):
        o[k] = b[k]
    for k in ("上昇トレンド", "調整中", "200日線割れ", "戻り", "下降トレンド"):
        o[f"200日線 {k}"] = t[k]
    o["VCS 縮み（上昇トレンド中の80以上）"], o["VCS 縮み注意（外の80以上）"], o["VCS 抜けてから5日以内"] = c["上昇トレンド・VCS 80以上"], c["上昇でない・VCS 80以上"], c["抜けた：当日〜5日後"]
    g = o["AVWAP 帯の上"] & o["GMMA 上昇"] & o["波 上昇"] & o["200日線 上昇トレンド"]
    o["緑がそろう（AVWAP・GMMA・波・200日線）"], o["緑がそろい、紫が1つ以下"], o["緑がそろい、紫が2つ以上"] = g, g & (n <= 1), g & (n >= 2)
    return o.astype(bool)


def attach(sg, px, jp):
    out = []
    for t, s in sg.groupby("tic"):
        d = px.get(t)
        if d is None:
            continue
        try:
            f = states(d, jp)
        except Exception as e:  # noqa: BLE001
            print("fail", t, e)
            continue
        if f is None:
            continue
        f.index = f.index.strftime("%Y-%m-%d")
        out.append(s.join(f, on="date", how="inner"))
    return pd.concat(out, ignore_index=True)


def report(d, name, site):
    K = list(d.columns[d.columns.get_loc("RSI 過熱（80以上）"):])
    for k in K:
        d[k] = d[k].astype(bool)
    yr, r, mon = d["date"].str[:4].astype(int).to_numpy(), (d["ret"] * 100).to_numpy(), d["date"].str[:7]
    rw, gm = pd.Series(r).clip(-50, 100), pd.factorize(mon)[0]
    star = d["star"].fillna(False).astype(bool).to_numpy()
    G = {"合図ぜんぶ": np.ones(len(d), bool), "★本命": star}
    if site:
        G = {"サイトの候補（1,000億円以上か★）": (d["mcap"] >= 1000).to_numpy() | star, "★本命": star}
    L, ok = [f"## {name}（合図 {len(d):,}回、{d['date'].min()}〜{d['date'].max()}）", ""], []
    for gn, g in G.items():
        L += [f"### {gn}", "", "| 札 | 回数 | " + " | ".join(p[0] for p in PER) + " | 平均 全体→札 | −8%以下 ほか→札 | 同 2023年から | 判定 |", "|---|---|" + "---|" * (len(PER) + 4)]
        for k in K:
            m, z = d[k].to_numpy(), []
            for _, a, b in PER:
                q = g & (yr >= a) & (yr <= b)
                if (q & m).sum() < 25 or (q & ~m).sum() < 25:
                    z.append(None)
                    continue
                y = (rw[q] - rw[q].groupby(mon[q]).transform("mean")).to_numpy()
                z.append(ols(m[q][:, None], y, gm[q]))
            v = "—"
            if all(z):
                s = np.sign(z[0][0])
                if abs(z[0][1]) >= 3 and all(x[1] * s >= 2 for x in z[1:3]) and all(x[0] * s > 0 for x in z[3:]):
                    v = "**優先**" if s > 0 else "**見送る**"
                    ok.append(f"- {v}：{name}・{gn}・{k}　{z[0][0]:+.1f}%（t{z[0][1]:+.1f}）、2023–26 {z[6][0]:+.1f}%（t{z[6][1]:+.1f}）、{int((g & m).sum())}回")
            w = lambda q: f"{(r[q] <= -8).mean() * 100:.0f}%" if q.sum() >= 25 else "—"  # noqa: E731
            e = yr >= 2023
            av = f"{r[g].mean():+.1f}→{r[g & m].mean():+.1f}" if (g & m).sum() >= 25 else "—"
            L.append(f"| {k} | {int((g & m).sum()):,} | " + " | ".join(f"{x[0]:+.1f}（t{x[1]:+.1f}）" if x else "—" for x in z) + f" | {av} | {w(g & ~m)}→{w(g & m)} | {w(g & ~m & e)}→{w(g & m & e)} | {v} |")
        L.append("")
    return L, ok


def main():
    import run as RUN
    T = json.load(open(os.path.join(ROOT, "research", "rank_trades.json"), encoding="utf-8"))
    L, O = [], []
    for m, n in (("jp", "日本株"), ("us", "米国株")):
        sg = pd.DataFrame(T[m])
        sg = sg[sg["date"] >= "2008-01-01"].drop_duplicates(["tic", "date"])
        d = attach(sg, RUN.download(sorted(sg["tic"].unique()), period="max"), m == "jp")
        a, b = report(d, n, m == "jp")
        L += a
        O += b
    H = ["# 左の札は、A1 の合図の日に見送る・優先する根拠になるか（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), "", "## 合格したもの", ""] + (O or ["- なし"]) + [""]
    open(os.path.join(ROOT, "research", "badge_a1_eval.md"), "w", encoding="utf-8").write("\n".join(H + L) + "\n")
    print("\n".join(H + L))


if __name__ == "__main__":
    main()
