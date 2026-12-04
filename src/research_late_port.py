"""乗り遅れ・指値で待つ日数を「10銘柄の運用」で比べる（日本株・米国株それぞれ、2000〜2026）。
窓 W＝0（買う候補4だけ）、4（今）、6、10。合図の翌朝に買えなかった合図だけが、W日までの乗り遅れ・指値で入れる。
同じ日の候補は 4 を先に（上げ%の大きい順）、次に乗り遅れ・指値（合図が新しい順）。1枠＝資産÷10。
合図の25%をランダムに抜いた運用を20通り回した平均（±は標準誤差）。年率％／最大の落ち込み％。
出力：research/late_port.md"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A  # noqa: E402
import research_cloud as RC  # noqa: E402
import research_late as RL  # noqa: E402
import tvhist  # noqa: E402

ROOT = RL.ROOT
OUT = RL.OUT
KMAX = 10
SLOTS = 10
RUNS = 20


def trades_of(tic, df, is_jp, idx, vixc, spy, gv):
    out = A.compute(df, is_jp, idx, vixc, spy, gv, None)
    j = out["judge"].to_numpy()
    stg = out["stage"].to_numpy()
    mok = out["mkt"].to_numpy().astype(bool)
    cld = out["mCloud"].to_numpy() != 0
    o, h, lo, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    dates = df.index
    n = len(df)
    rows = []
    jp_ = np.r_[0, j[:-1]]
    sig = np.where((j == 4) & (jp_ != 4))[0]
    for s_i, t in enumerate(sig):
        if dates[t] < RL.START or t + 1 >= n:
            continue
        sid = f"{tic}:{t}"
        base = c[t]
        up = float(c[t] / c[t - 1] - 1) if t > 0 else 0.0
        e = o[t + 1]
        if e > 0:
            px, xk = RL.exit_from(t + 1, e, is_jp, o, h, lo, c, stg, n)
            if px is not None:
                rows.append((sid, tic, 0, dates[t + 1], dates[xk], float(e), float(px / e - 1 - 0.002), up))
        for k in range(1, KMAX + 1):
            i = t + k
            if i + 1 >= n:
                break
            if j[i] == 4 and jp_[i] != 4:
                break
            if j[i] == 4:
                continue
            if not (mok[i] and stg[i] == 2 and cld[i]):
                continue
            if c[i] <= base:
                e2 = o[i + 1]
            elif lo[i + 1] <= base:
                e2 = min(o[i + 1], base)
            else:
                continue
            if not (e2 > 0):
                break
            px, xk = RL.exit_from(i + 1, e2, is_jp, o, h, lo, c, stg, n)
            if px is not None:
                rows.append((sid, tic, k, dates[i + 1], dates[xk], float(e2), float(px / e2 - 1 - 0.002), up))
            break
    return rows


def simulate(T, cal, cl, keep, W):
    pos = {d: i for i, d in enumerate(cal)}
    by_day = {}
    for ti, r in enumerate(T):
        if not keep[ti] or r[2] > W:
            continue
        ei = pos.get(r[3])
        if ei is None:
            continue
        by_day.setdefault(ei, []).append(ti)
    cash, held, bought = 1.0, [], set()
    curve = np.empty(len(cal))
    for di in range(len(cal)):
        nh = []
        for ti, sz, xi in held:
            if xi <= di:
                cash += sz * (1 + T[ti][6])
            else:
                nh.append((ti, sz, xi))
        held = nh
        val = cash
        for ti, sz, xi in held:
            cc = cl[T[ti][1]][di]
            val += sz * (cc / T[ti][5]) if cc == cc else sz
        cand = by_day.get(di, [])
        if cand:
            cand = sorted(cand, key=lambda ti: (T[ti][2] != 0, T[ti][2], -T[ti][7]))
            ht = {T[ti][1] for ti, _, _ in held}
            for ti in cand:
                if len(held) >= SLOTS:
                    break
                r = T[ti]
                if r[0] in bought or r[1] in ht:
                    continue
                sz = min(val / SLOTS, cash)
                if sz <= 0:
                    break
                xi = pos.get(r[4], len(cal) - 1)
                cash -= sz
                held.append((ti, sz, xi))
                ht.add(r[1])
                bought.add(r[0])
        curve[di] = val
    return curve


PER = [("全期間", "2000-01-01", "2100-01-01"), ("2000–14", "2000-01-01", "2015-01-01"),
       ("2015–19", "2015-01-01", "2020-01-01"), ("2020–26", "2020-01-01", "2100-01-01")]


def metrics(cal, curve):
    out = {}
    for name, a, b in PER:
        m = (cal >= a) & (cal < b)
        cv = curve[m]
        yrs = (cal[m][-1] - cal[m][0]).days / 365.25
        out[name] = (((cv[-1] / cv[0]) ** (1 / yrs) - 1) * 100, float((cv / np.maximum.accumulate(cv) - 1).min()) * 100)
    return out


def main():
    vixc = RC.dl(["^VIX"])["^VIX"]["close"]
    L = ["# 乗り遅れ・指値で待つ日数を10銘柄の運用で比べる（自動生成）", "",
         "窓 W＝0 は買う候補（4）だけ。W＝4 が今。合図の翌朝に買えなかった合図だけが W日までの乗り遅れ・指値で入れる。"
         "同じ日は 4 を先に。1枠＝資産÷10。合図の25%をランダムに抜いて20通りの平均（±は標準誤差）。年率％／最大の落ち込み％。", ""]
    for mkt in ("jp", "us"):
        is_jp = mkt == "jp"
        uni = pd.read_csv(os.path.join(ROOT, "data", f"universe_{mkt}.csv"), dtype=str)
        if is_jp:
            uni["mcap"] = pd.to_numeric(uni.get("mcap"), errors="coerce")
            uni = uni[uni["idx"].fillna("").str.contains("TOPIX") & (uni["mcap"] >= 1.0e11)]
            try:
                idx = tvhist.history("TSE:TOPIX", 9000)
            except Exception:  # noqa: BLE001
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
        prices = RC.dl(tick)
        T = []
        for t, df in prices.items():
            try:
                T += trades_of(t, df, is_jp, idx, vixc, spy, gv)
            except Exception as e:  # noqa: BLE001
                print("fail", t, e, file=sys.stderr)
        print(mkt, "trades", len(T), flush=True)
        cal = pd.DatetimeIndex(sorted(set(d for df in prices.values() for d in df.index if d >= RL.START)))
        cl = {k: df["close"].reindex(cal, method="ffill").to_numpy(float) for k, df in prices.items()}
        sids = sorted({r[0] for r in T})
        sidx = {s: i for i, s in enumerate(sids)}
        rng = np.random.default_rng(11)
        Ws = [0, 4, 6, 10]
        acc = {w: [] for w in Ws}
        for run in range(RUNS):
            ks = rng.random(len(sids)) >= 0.25
            keep = np.array([ks[sidx[r[0]]] for r in T])
            for w in Ws:
                acc[w].append(metrics(cal, simulate(T, cal, cl, keep, w)))
            print(mkt, "run", run, flush=True)
        L.append(f"## {'日本株' if is_jp else '米国株'}（合図からの売買 {len(T)} 件）")
        L.append("")
        L.append("| 窓 | " + " | ".join(p[0] for p in PER) + " |")
        L.append("|---|" + "---|" * len(PER))
        for w in Ws:
            cells = []
            for pn, *_ in PER:
                cg = np.array([m[pn][0] for m in acc[w]])
                dd = np.array([m[pn][1] for m in acc[w]])
                cells.append(f"{cg.mean():.1f}±{cg.std(ddof=1) / np.sqrt(RUNS):.1f}／{dd.mean():.0f}")
            nm = {0: "0日（4だけ）", 4: "4日（今）", 6: "6日", 10: "10日"}[w]
            L.append(f"| {nm} | " + " | ".join(cells) + " |")
        L.append("")
        L.append("今（4日）との差（同じ抜き方どうし、年率の差±標準誤差／落ち込みの差、＋は浅くなった）：")
        for w in (0, 6, 10):
            parts = []
            for pn, *_ in PER:
                d1 = np.array([acc[w][i][pn][0] - acc[4][i][pn][0] for i in range(RUNS)])
                d2 = np.array([acc[w][i][pn][1] - acc[4][i][pn][1] for i in range(RUNS)])
                parts.append(f"{pn} {d1.mean():+.2f}±{d1.std(ddof=1) / np.sqrt(RUNS):.2f}／{d2.mean():+.1f}")
            L.append(f"- {w}日：" + "、".join(parts))
        L.append("")
        with open(os.path.join(OUT, "late_port.md"), "w") as f:
            f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
