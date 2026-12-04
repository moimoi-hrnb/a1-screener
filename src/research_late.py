"""乗り遅れ（3）と指値で待つ（2）の「合図から何日まで待つか」の検証。
買う候補（4）の合図のあと、合図の日の終値（基準）を使って次のように入る：
  ・k日目の終値が基準以下 → k+1日目の寄りで買う（サイトの 3 と同じ）
  ・k日目の終値が基準より上 → k+1日目に基準の値段で指値（安値が基準以下なら約定。寄りが基準より下なら寄りの値）（サイトの 2 と同じ）
最初に入れた日で1回だけ数える。新しい合図（4）が出たら、その合図の窓は終わり。
売りは検証・サイトと同じ：日本株 +25%か60営業日、米国株 Stage 3・4（日足）か180営業日、損切り −25%、費用 0.2%。
比べるもの：合図の翌朝に寄りで買う（4）の成績と、k日目に入った成績。窓を W日にしたときの合計。
出力：research/late_summary.md、research/late_trades.json"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A  # noqa: E402
import research_cloud as RC  # noqa: E402
import tvhist  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
START = pd.Timestamp("2000-01-01")
KMAX = 10


def exit_from(i, e, is_jp, o, h, lo, c, stg, n):
    """i 日目に e で買ったときの売り（i 日目から見る）。まだ持っているなら None。"""
    hold = 60 if is_jp else 180
    stop, tp = e * 0.75, e * 1.25
    last = i - 1 + hold
    if last > n - 1:
        last_ok = False
    else:
        last_ok = True
    for k in range(i, min(n - 1, last) + 1):
        if lo[k] <= stop:
            return (min(o[k], stop) if k > i else stop), k
        if is_jp and h[k] >= tp:
            return (max(o[k], tp) if k > i else tp), k
        if (not is_jp) and stg[k] in (3, 4) and k + 1 < n:
            return o[k + 1], k + 1
    if not last_ok:
        return None, None
    return c[last], last


def run_stock(df, is_jp, idx, vixc, spy, gv):
    out = A.compute(df, is_jp, idx, vixc, spy, gv, None)
    j = out["judge"].to_numpy()
    stg = out["stage"].to_numpy()
    mok = out["mkt"].to_numpy().astype(bool)
    cld = out["mCloud"].to_numpy() != 0
    o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    dates = df.index
    n = len(df)
    rows = []
    sig = np.where((j == 4) & (np.r_[0, j[:-1]] != 4))[0]
    for t in sig:
        if dates[t] < START or t + 1 >= n:
            continue
        base = c[t]
        # 4：合図の翌朝の寄り
        e = o[t + 1]
        if e > 0:
            px, xk = exit_from(t + 1, e, is_jp, o, h, lo, c, stg, n)
            if px is not None:
                rows.append({"d": str(dates[t].date()), "k": 0, "how": "open", "ret": float(px / e - 1 - 0.002)})
        # 3・2：合図の 1〜KMAX 日後（4 がまだ続いている日は入らない＝その日はサイトでも 4 のまま）
        for k in range(1, KMAX + 1):
            i = t + k
            if i + 1 >= n:
                break
            if j[i] == 4 and np.r_[0, j[:-1]][i] != 4:
                break  # 新しい合図
            if j[i] == 4:
                continue  # 4 が続いている間は 3・2 にならない
            if not (mok[i] and stg[i] == 2 and cld[i]):
                continue
            if c[i] <= base:
                e = o[i + 1]
                how = "close"
            elif lo[i + 1] <= base:
                e = min(o[i + 1], base)
                how = "limit"
            else:
                continue
            if not (e > 0):
                break
            px, xk = exit_from(i + 1, e, is_jp, o, h, lo, c, stg, n)
            if px is not None:
                rows.append({"d": str(dates[t].date()), "k": k, "how": how, "ret": float(px / e - 1 - 0.002)})
            break  # 最初に入れた日だけ
    return rows


def main():
    res = {}
    vixc = RC.dl(["^VIX"])["^VIX"]["close"]
    for mkt in ("jp", "us"):
        is_jp = mkt == "jp"
        uni = pd.read_csv(os.path.join(ROOT, "data", f"universe_{mkt}.csv"), dtype=str)
        if is_jp:
            uni["mcap"] = pd.to_numeric(uni.get("mcap"), errors="coerce")
            uni = uni[uni["idx"].fillna("").str.contains("TOPIX") & (uni["mcap"] >= 1.0e11)]
            try:
                idx = tvhist.history("TSE:TOPIX", 9000)
            except Exception as e:  # noqa: BLE001
                print("topix fail", e, file=sys.stderr)
                idx = RC.dl(["1306.T"])["1306.T"]
            iw = RC.dl(["IWF", "IWD"], adjusted=True)
            gv = A.gv_states((iw["IWF"]["close"] / iw["IWD"]["close"]).dropna())
            spy = None
            tick = [f"{c}.T" for c in uni["code"]]
        else:
            uni = uni[uni["idx"].fillna("") != ""]
            idx = RC.dl(["^GSPC"])["^GSPC"]
            spy = RC.dl(["SPY"])["SPY"]["close"]
            gv = None
            tick = [str(c).replace(".", "-") for c in uni["code"]]
        print(mkt, "universe", len(tick), flush=True)
        prices = RC.dl(tick)
        allrows = []
        for t, df in prices.items():
            try:
                allrows += run_stock(df, is_jp, idx, vixc, spy, gv)
            except Exception as e:  # noqa: BLE001
                print("fail", t, e, file=sys.stderr)
        print(mkt, "rows", len(allrows), flush=True)
        res[mkt] = allrows
    with open(os.path.join(OUT, "late_trades.json"), "w") as f:
        json.dump(res, f)
    summarize(res)


def st(r):
    r = np.asarray(r, float) * 100
    if len(r) == 0:
        return "—"
    ci = 1.96 * r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else float("nan")
    return f"{r.mean():+.2f}%±{ci:.1f}（{len(r)}回・勝{(r > 0).mean() * 100:.0f}%・中央{np.median(r):+.1f}%）"


def summarize(res):
    PER = [("全期間", "2000-01-01", "2100-01-01"), ("2000–14", "2000-01-01", "2015-01-01"),
           ("2015–19", "2015-01-01", "2020-01-01"), ("2020–26", "2020-01-01", "2100-01-01")]
    L = ["# 乗り遅れ・指値で待つ：合図から何日まで待つか（自動生成）", "",
         "k＝合図から何営業日目に入ったか（0＝合図の翌朝の寄り＝判定4）。close＝k日目の終値が基準以下で翌朝寄り（判定3）、"
         "limit＝k日目の終値が基準より上で翌日に基準の値段の指値が約定（判定2）。1つの合図で最初に入れた1回だけ。±は平均の95%の幅。", ""]
    for mkt, rows in res.items():
        df = pd.DataFrame(rows)
        L.append(f"## {'日本株' if mkt == 'jp' else '米国株'}")
        L.append("")
        L.append("### 入った日ごと（1回の損益）")
        L.append("")
        L.append("| k | " + " | ".join(p[0] for p in PER) + " |")
        L.append("|---|" + "---|" * len(PER))
        for k in range(0, KMAX + 1):
            cells = []
            for _, a, b in PER:
                x = df[(df["k"] == k) & (df["d"] >= a) & (df["d"] < b)]["ret"]
                cells.append(st(x))
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        L.append("")
        for how in ("close", "limit"):
            L.append(f"### {how}（{'判定3：終値が基準以下で翌朝寄り' if how == 'close' else '判定2：基準の値段の指値が約定'}）")
            L.append("")
            L.append("| k | " + " | ".join(p[0] for p in PER) + " |")
            L.append("|---|" + "---|" * len(PER))
            for k in range(1, KMAX + 1):
                cells = []
                for _, a, b in PER:
                    x = df[(df["k"] == k) & (df["how"] == how) & (df["d"] >= a) & (df["d"] < b)]["ret"]
                    cells.append(st(x))
                L.append(f"| {k} | " + " | ".join(cells) + " |")
            L.append("")
        L.append("### まとめ：k日目の範囲ごと")
        L.append("")
        L.append("| 範囲 | " + " | ".join(p[0] for p in PER) + " |")
        L.append("|---|" + "---|" * len(PER))
        for a_, b_, nm in [(1, 2, "1〜2日"), (3, 4, "3〜4日"), (5, 6, "5〜6日"), (7, 10, "7〜10日"), (1, 4, "1〜4日（今）"), (5, 10, "5〜10日")]:
            cells = []
            for _, a, b in PER:
                x = df[(df["k"] >= a_) & (df["k"] <= b_) & (df["d"] >= a) & (df["d"] < b)]["ret"]
                cells.append(st(x))
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
        L.append("")
    with open(os.path.join(OUT, "late_summary.md"), "w") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
