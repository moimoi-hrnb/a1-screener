"""目的別「おすすめ」（スキャルピング・デイトレ・スイング・中期・長期）の条件さがしと確かめ。

GitHub Actions（research_purpose.yml）から実行。出すのは集計した数字だけ（research/purpose_explore.md）。
- 対象はサイトと同じ銘柄（今も上場している銘柄だけ。消えた銘柄が入らないので、成績は実際より良く出やすい）。
- 日の表：3営業日ごと。日本株は売買代金（20日平均）3億円以上、米国株は2000万ドル以上。引けで条件を見て、翌日の値動きを測る。
    oc＝寄りで買って引けで売る／bo＝前日の高値を超えたら買って引けで売る／dip＝寄りから ADR の半分下がったら買って引けで売る
    rng＝翌日の値幅（高値−安値）÷始値／tvn＝翌日の売買代金（日本株は億円、米国株は100万ドル）
- 月の表：毎月の最終営業日。日本株1億円以上、米国株500万ドル以上。翌日の寄りで買って 60・120・250営業日後の引け（配当は入れない）。
- 条件は 2014年までで選び、2015–19・2020–26・2023–26 で確かめる。差＝同じ日の全銘柄の平均との差。±は標準誤差
  （日の表は日ごと、月の表は保有期間の重なりを除くため、保有月数ぶんのずれを入れた Newey–West）。費用は引いていない。
"""
from __future__ import annotations

import os
import pickle
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A  # noqa: E402
import research_cloud as RC  # noqa: E402
from research_avwap import avwap_feats  # noqa: E402
from research_ext import vcs_series  # noqa: E402
from research_rank import monthly_feats  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")
CACHE = os.path.join(ROOT, "build", "purpose")
START = pd.Timestamp("2001-01-01")
G: dict = {}


def feats(df, is_jp, ctx):
    a = A.compute(df, is_jp, ctx["idx"], ctx["vix"], ctx["spy"], ctx["gv"], None)
    o, h, lo, c, v = (df[k].astype(float) for k in ("open", "high", "low", "close", "volume"))
    f = a[["judge", "up", "vol", "stage", "wStage", "mCloud", "rs", "adr", "atrx", "tv", "since", "gap", "gv", "mkt", "b16", "close"]].copy()
    f = f.rename(columns={"gap": "hi20"})
    f["d25"] = (c / c.rolling(25).mean() - 1) * 100
    f["u50"], f["u200"] = (c > c.rolling(50).mean()).astype(float), (c > c.rolling(200).mean()).astype(float)
    f["tmpl"] = ((c > c.rolling(50).mean()) & (c.rolling(50).mean() > c.rolling(200).mean())).astype(float)
    f["h52"] = c / c.rolling(252, min_periods=120).max()
    for n in (5, 20, 63, 126):
        f[f"r{n}"] = (c / c.shift(n) - 1) * 100
    f["r12_1"] = (c.shift(21) / c.shift(252) - 1) * 100
    tv = c * v
    f["tvr"] = tv.rolling(5).mean() / tv.rolling(60, min_periods=40).median().shift(5).replace(0, np.nan)
    f["tv1"] = tv / (1e8 if is_jp else 1e6)
    st = np.where((f["tvr"] >= 3) & (f["r20"] >= 30), 2, np.where((f["tvr"] >= 2) & (f["r20"] >= 15), 1, np.where((f["r20"] >= 30) & (f["tvr"] < 1.5), -1, 0)))
    s_ = pd.Series(st, index=df.index)
    mx, mn = s_.rolling(10, min_periods=1).max(), s_.rolling(10, min_periods=1).min()
    f["ht"] = np.where(mx > 0, mx, mn)
    f["vcs10"] = pd.Series(vcs_series(df), index=df.index).rolling(10, min_periods=1).max()
    f["clv"] = ((c - lo) / (h - lo).where(h > lo)).fillna(.5)   # 引けの位置（1＝高値引け）
    f["rng0"] = (h / lo - 1) * 100
    Hu, Hd, Lu, Ld = avwap_feats(df)
    sH, sL = avwap_feats.slopes
    x = c.to_numpy()
    for k, u, d in (("hp", Hu, Hd), ("lp", Lu, Ld)):
        f[k] = np.where(np.isnan(u), np.nan, np.where(x > u, 2, np.where(x < d, 0, 1)))
    f["hu"], f["lu"] = sH, sL
    mper, mpA, mpB, _, _ = monthly_feats(df)
    pm = df.index.to_period("M")
    last = np.r_[pm[1:] != pm[:-1], False]
    k = mper.searchsorted(pm) - np.where(last, 0, 1)
    ok = (k >= 0) & (k < len(mper))
    kk = np.clip(k, 0, len(mper) - 1)
    f["mpA"], f["mpB"] = np.where(ok, mpA[kk], np.nan), np.where(ok, mpB[kk], np.nan)
    f["mup"] = ((f["mpA"] > 0) | (f["mpB"] > 0)).astype(float)
    f["star"] = f["mpA"].between(1, 3).astype(float)
    # 翌日
    O, H, L, C1, V1 = (s.shift(-1) for s in (o, h, lo, c, v))
    f["ngap"], f["oc"] = (O / c - 1) * 100, (C1 / O - 1) * 100
    f["rng"], f["hiO"], f["loO"] = (H - L) / O * 100, (H / O - 1) * 100, (L / O - 1) * 100
    lv = np.maximum(O, h)
    f["bo"] = ((C1 / lv - 1) * 100).where(H > h)
    dl = O * (1 - f["adr"] / 200)
    f["dip"] = ((C1 / dl - 1) * 100).where(L <= dl)
    f["tvn"] = C1 * V1 / (1e8 if is_jp else 1e6)
    for n in (20, 60, 120, 250):
        f[f"f{n}"] = (c.shift(-n) / O - 1) * 100
    f["dd250"] = (lo[::-1].rolling(250).min()[::-1].shift(-1) / O - 1) * 100
    return f


def work(t):
    df, ctx = G["px"][t], G["ctx"]
    try:
        f = feats(df, ctx["jp"], ctx)
    except Exception as e:  # noqa: BLE001
        print("fail", t, e, file=sys.stderr)
        return None
    f = f[(f.index >= START)]
    pos = ctx["idx"].index.get_indexer(f.index)
    m1, m2 = (3, 1) if ctx["jp"] else (20, 5)
    D = f[(pos >= 0) & (pos % 3 == 0) & (f["tv"] >= m1).to_numpy() & f["oc"].notna().to_numpy()]
    M = f[f.index.isin(ctx["me"]) & (f["tv"] >= m2).to_numpy() & f["oc"].notna().to_numpy()]
    r = []
    for q in (D, M):
        q = q.astype("float32").copy()
        q.insert(0, "tic", G["tid"][t])
        q.insert(0, "date", q.index)
        r.append(q.reset_index(drop=True))
    r3 = (df["close"] / df["close"].shift(63) - 1).astype("float32")
    return r[0], r[1], t, r3[r3.index >= START]


def build(m):
    fn = os.path.join(CACHE, f"{m}.pkl")
    if os.path.exists(fn):
        return pickle.load(open(fn, "rb"))
    os.makedirs(CACHE, exist_ok=True)
    jp = m == "jp"
    vix = RC.dl(["^VIX"])["^VIX"]["close"]
    uni = pd.read_csv(os.path.join(ROOT, "data", f"universe_{m}.csv"), dtype=str)
    if jp:
        idx = RC.dl(["1306.T"])["1306.T"]
        n2 = RC.dl(["^N225"])["^N225"]
        if idx.index[0] > pd.Timestamp("2000-06-01"):   # 1306 は2001年から。前は日経225の値動きでつなぐ
            a = n2[n2.index < idx.index[0]]
            k = float(idx["close"].iloc[0] / a["close"].iloc[-1])
            a = a.assign(**{q: a[q] * k for q in ("open", "high", "low", "close")})
            idx = pd.concat([a, idx])
        iw = RC.dl(["IWF", "IWD"], adjusted=True)
        gv, spy = A.gv_states((iw["IWF"]["close"] / iw["IWD"]["close"]).dropna()), None
        tk = {f"{c}.T": s for c, s in zip(uni["code"], uni["sector"])}
    else:
        idx, spy, gv = RC.dl(["^GSPC"])["^GSPC"], RC.dl(["SPY"])["SPY"]["close"], None
        tk = {str(c).replace(".", "-"): s for c, s in zip(uni["code"], uni["sector"])}
    px = RC.dl(list(tk))
    print(m, "downloaded", len(px), flush=True)
    pm = idx.index.to_period("M")
    me = set(idx.index[np.r_[pm[1:] != pm[:-1], False]])
    tics = sorted(px)
    G.update(px=px, tid={t: i for i, t in enumerate(tics)}, ctx={"jp": jp, "idx": idx, "vix": vix, "spy": spy, "gv": gv, "me": me})
    D, M, R3 = [], [], {}
    with Pool(os.cpu_count()) as p:
        for i, r in enumerate(p.imap_unordered(work, tics, chunksize=8)):
            if r is None:
                continue
            D.append(r[0])
            M.append(r[1])
            R3[r[2]] = r[3]
            if i % 500 == 0:
                print(m, i, flush=True)
    # 業種の強さ：業種ごとの3か月の騰落率の中央値の順位（0〜1）
    R = pd.DataFrame(R3)
    sec = pd.Series({t: tk.get(t) for t in R.columns}).dropna()
    g = sec[sec.isin(sec.value_counts()[lambda x: x >= 5].index)]
    S = pd.DataFrame({s: R[g.index[g == s]].median(axis=1) for s in g.unique()}).rank(axis=1, pct=True)
    out = []
    for q in (pd.concat(D, ignore_index=True), pd.concat(M, ignore_index=True)):
        s = np.array([tk.get(t) for t in tics], dtype=object)[q["tic"].to_numpy().astype(int)]
        ci = S.columns.get_indexer(pd.Series(s).fillna(""))
        ri = S.index.get_indexer(q["date"])
        q["secR3"] = np.where((ci >= 0) & (ri >= 0), S.to_numpy()[ri, ci], np.nan).astype("float32")
        q["y"] = q["date"].dt.year.astype("int16")
        out.append(q)
    r = {"D": out[0], "M": out[1], "tics": tics}
    pickle.dump(r, open(fn, "wb"), protocol=5)
    print(m, "rows", len(out[0]), len(out[1]), flush=True)
    return r


FE = ["judge", "up", "vol", "wStage", "stage", "mCloud", "mup", "star", "mpA", "rs", "adr", "atrx", "tv", "hi20", "d25", "u50", "u200", "tmpl", "h52", "r5", "r20", "r63", "r126", "r12_1",
      "tvr", "ht", "vcs10", "clv", "rng0", "hp", "lp", "hu", "lu", "secR3", "close"]
CAT = {"judge", "wStage", "stage", "mCloud", "mup", "star", "u50", "u200", "tmpl", "ht", "hp", "lp", "hu", "lu"}
PER = [("〜2014", 2001, 2014), ("2015–19", 2015, 2019), ("2020–26", 2020, 2026), ("2023–26", 2023, 2026)]


def stat(d, col, lag=0):
    """日ごとの平均の平均と標準誤差（lag>0 は Newey–West）"""
    g = d.groupby("date")[col].agg(["sum", "size"])
    if g["size"].sum() < 200:
        return None
    m = g["sum"].sum() / g["size"].sum()
    e = (g["sum"] - m * g["size"]).to_numpy()
    s = (e ** 2).sum() + 2 * sum((1 - k / (lag + 1)) * (e[k:] * e[:-k]).sum() for k in range(1, lag + 1) if k < len(e))
    return m, max(s, 0) ** .5 / g["size"].sum(), int(g["size"].sum())


def conds(tr):
    o = []
    for f in FE:
        x = tr[f]
        if f in CAT:
            for v in sorted(x.dropna().unique()):
                o.append((f, "==", float(v)))
                if x.nunique() > 2:
                    o.append((f, "!=", float(v)))
        else:
            q = np.nanpercentile(x, [10, 20, 40, 60, 80, 90, 95])
            o += [(f, "<", float(v)) for v in q[:4]] + [(f, ">=", float(v)) for v in q[1:]]
    return o


def ap(d, c):
    f, op, v = c
    x = d[f]
    return (x == v) if op == "==" else (x != v) & x.notna() if op == "!=" else x < v if op == "<" else x >= v


def explore(d, y, lag, L, title, minday, scale=1.0):
    d = d[d[y].notna()].copy()
    lo_, hi_ = (np.nanpercentile(d[y], [.05, 99.95]))
    d[y] = d[y].clip(lo_, hi_)
    d["x"] = d[y] - d.groupby("date")[y].transform("mean")
    tr = d[d["y"] <= 2014]
    nd = tr["date"].nunique()
    L += [f"### {title}", "", f"全銘柄の平均： " + "　".join(f"{n} {d[d['y'].between(a, b)][y].mean():+.3f}" for n, a, b in PER), "",
          "1つの条件だけ（2014年までで差の大きい順。良い8・悪い6）", "", "| 条件 | " + " | ".join(p[0] for p in PER) + " | 1日の数 |", "|---|" + "---|" * 5]
    cs = conds(tr)

    def line(name, q):
        r = []
        for _, a, b in PER:
            s = stat(q[q["y"].between(a, b)], "x", lag)
            r.append("—" if s is None else f"{s[0]:+.3f}±{s[1]:.3f}")
        L.append(f"| {name} | " + " | ".join(r) + f" | {len(q) / max(1, d['date'].nunique()):.1f} |")
    sc = []
    for c in cs:
        q = tr[ap(tr, c)]
        s = stat(q, "x", lag)
        if s and s[2] >= nd * minday:
            sc.append((s[0], s[0] / (s[1] + 1e-9), c))
    sc.sort(key=lambda z: -z[0])
    fm = lambda c: f"{c[0]} {c[1]} {c[2]:.4g}"  # noqa: E731
    for z in sc[:8] + sc[-6:]:
        line(fm(z[2]), d[ap(d, z[2])])
    L += ["", "条件を1つずつ足す（2014年までの「差−標準誤差」がいちばん大きくなるものを順に。5つまで）", "", "| 足した条件 | " + " | ".join(p[0] for p in PER) + " | 1日の数 |", "|---|" + "---|" * 5]
    cur, pick, best = tr, [], -9e9
    for _ in range(5):
        b = None
        for c in cs:
            if any(c[0] == p[0] and c[1] == p[1] for p in pick):
                continue
            q = cur[ap(cur, c)]
            if len(q) < nd * minday:
                continue
            s = stat(q, "x", lag)
            if s and (b is None or s[0] - s[1] > b[0]):
                b = (s[0] - s[1], c)
        if b is None or b[0] <= best:
            break
        best = b[0]
        pick.append(b[1])
        cur = cur[ap(cur, b[1])]
        q = d
        for c in pick:
            q = q[ap(q, c)]
        line("＋" + fm(b[1]), q)
    L.append("")


def main():
    L = ["# 目的別おすすめ：条件さがし（自動生成）", "", (__doc__ or "").split("\n", 2)[2], ""]
    for m in ("jp", "us"):
        P = build(m)
        D, M = P["D"], P["M"]
        L += [f"## {'日本株' if m == 'jp' else '米国株'}", "", f"日の表 {len(D):,}行、月の表 {len(M):,}行、{len(P['tics'])}銘柄", ""]
        D = D[(D["oc"].abs() < 50) & (D["ngap"].abs() < 50)]
        for y, t in (("oc", "デイトレ：寄りで買って引けで売る（%）"), ("bo", "デイトレ：前日の高値を超えたら買って引けで売る（%）"), ("dip", "デイトレ：寄りから ADR の半分下がったら買って引けで売る（%）"), ("rng", "スキャルピング：翌日の値幅（%）")):
            explore(D, y, 0, L, t, 5)
            print(m, y, flush=True)
        for y, t, lag in (("f60", "60営業日", 3), ("f120", "中期：120営業日（約6か月）", 6), ("f250", "長期：250営業日（約1年）", 12)):
            explore(M, y, lag, L, t + "後まで持つ（%）", 10)
            print(m, y, flush=True)
        with open(os.path.join(OUT, "purpose_explore.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
