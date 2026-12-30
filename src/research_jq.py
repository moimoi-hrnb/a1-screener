"""取り込みずみの J-Quants（2016年12月〜2026年12月、上場廃止を含む）で行う3つの検証。形と区切りは計算の前に固定。

共通：東証の普通株（ETF・REIT・PRO Market を除く）。その日に上場していた銘柄をすべて含む。株価は分割を直したもの（配当は入れない）。
上場廃止は、最後に付いた値段で売ったことにする。差＝同じ日の対象銘柄（20日平均の売買代金1億円以上）すべての平均との差（％）。t は日ごとに合計し、保有期間の重なりを Newey–West で直す。

① A1 の買う候補（判定4の最初の日、翌日の寄りで買い、+25%の利確・−25%の損切り・60営業日、費用0.2%）を、銘柄の選び方で比べる
   ア＝その日に上場していた全銘柄　イ＝アのうち今も上場している銘柄だけ　ウ＝その日の時価総額1,000億円以上　エ＝今の時価総額1,000億円以上（これまでの検証に近い選び方）
   VCS の「縮み→上抜け」（サイトで「検証で有利」と出している条件）も、アとイで確かめ直す
② 決算と業績予想の修正。開示が引け前なら当日、引け後なら翌営業日を「反応日」とし、反応日の次の営業日の寄りで買う（反応そのものは取りに行かない）
   営業利益の予想の修正（今期・通期。前の予想との差÷時価総額）、四半期の営業利益の前年同期との差÷時価総額、本決算での来期の予想、反応日の値動き
③ 空売り残高報告（0.5%以上の報告を銘柄ごとに合計）。5営業日おきに、水準と20営業日の増減で分ける。公表の翌営業日の寄りで買う
合格：全期間 |t|≥2.5 かつ 前半（2018–21）・後半（2022–26）とも同じ向きで |t|≥1.5
出力：research/jq_a1_eval.md・jq_fins_eval.md・jq_short_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A  # noqa: E402
import vcsb as VB  # noqa: E402
from research_ext import vcs_series  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = os.path.join(ROOT, "build", "jqall")
PER = [("全期間", 2018, 2026), ("2018–21", 2018, 2021), ("2022–26", 2022, 2026), ("2024–26", 2024, 2026)]
HZ = (5, 20, 60)
G = {}


def read(ep, cols, **kw):
    fr = []
    for f in sorted(glob.glob(os.path.join(Q, ep.strip("/"), "**", "*.csv.gz"), recursive=True)):
        fr.append(pd.read_csv(f, usecols=lambda c: c in cols, dtype={"Code": str, "S33": str, **kw}, low_memory=False))
    return pd.concat(fr, ignore_index=True).drop_duplicates()


def panel():
    m = read("/equities/master", ["Date", "Code", "MktNm", "S33"])
    y0 = m[m["S33"] != "9999"]
    print("市場名", y0.groupby("MktNm")["Date"].agg(["min", "max", "count"]).to_string(), flush=True)
    m = m[(m["S33"] != "9999") & m["MktNm"].fillna("").str.contains("プライム|スタンダード|グロース|一部|二部|市場第|マザーズ|JASDAQ") & ~m["MktNm"].fillna("").str.contains("PRO")]
    p = read("/equities/bars/daily", ["Date", "Code", "O", "H", "L", "C", "Vo", "Va", "AdjFactor"])
    p = p[p["Code"].isin(set(m["Code"]))].drop_duplicates(["Date", "Code"])
    W = {k: p.pivot(index="Date", columns="Code", values=k).astype("float64") for k in ("O", "H", "L", "C", "Vo", "Va", "AdjFactor")}
    for k in W:
        W[k].index = pd.to_datetime(W[k].index)
    F = W["AdjFactor"].fillna(1.0)
    adj = F.iloc[::-1].cumprod().iloc[::-1].shift(-1).fillna(1.0)
    for k in "OHLC":
        W[k] = W[k] * adj
    W["Vo"] = W["Vo"] / adj
    ix = W["C"].index
    m["Date"] = pd.to_datetime(m["Date"])
    li = m.assign(x=1.0).drop_duplicates(["Date", "Code"]).pivot(index="Date", columns="Code", values="x").reindex(index=ix, columns=W["C"].columns).notna()
    v = read("/equities/valuation", ["Date", "Code", "MktCap"]).drop_duplicates(["Date", "Code"])
    v["Date"] = pd.to_datetime(v["Date"])
    mc = v.pivot(index="Date", columns="Code", values="MktCap").reindex(index=ix, columns=W["C"].columns).ffill(limit=10)
    med = float(np.nanmedian(mc.iloc[-1]))
    mc = mc * (1e6 if med < 1e7 else 1.0)   # 百万円なら円に
    G.update(W=W, ix=ix, li=li, mc=mc, codes=list(W["C"].columns))
    # 上場廃止のあとは最後の値段のまま
    cl = W["C"].ffill()
    e = W["O"].shift(-1)
    G["el"] = (W["Va"].fillna(0).rolling(20).mean() >= 1e8) & li & e.notna()
    G["x"] = {}
    G["f"] = {}
    for k in HZ:
        f = (cl.shift(-k) / e - 1) * 100
        f[(f > 400)] = np.nan
        f = f.where(G["el"])
        a, b = np.nanpercentile(f.to_numpy(), [.1, 99.9])
        f = f.clip(a, b)
        G["f"][k] = f
        G["x"][k] = f.sub(f.mean(axis=1), axis=0)
    print("年末の対象（上場・売買代金1億円以上）", {int(y): (int(li[ix.year == y].iloc[-1].sum()), int(G["el"][ix.year == y].iloc[-3].sum())) for y in sorted(set(ix.year)) if y > 2016}, flush=True)
    print("codes", len(G["codes"]), "days", len(ix), "listed now", int(li.iloc[-1].sum()), "median mcap(億円)", round(float(np.nanmedian(mc.iloc[-1])) / 1e8), flush=True)


def nw(d, x, k):
    """d：日の番号、x：差 → 平均と t"""
    mu = x.mean()
    e = np.bincount(d - d.min(), weights=x - mu, minlength=int(d.max() - d.min() + 1))
    v = (e ** 2).sum() + 2 * sum((1 - j / (k + 1)) * (e[j:] * e[:-j]).sum() for j in range(1, min(k, len(e) - 1) + 1))
    return mu, mu / (max(v, 1e-12) ** .5 / len(x))


def cell(z, k, col="x"):
    z = z[z[f"{col}{k}"].notna()]
    if len(z) < 60:
        return f"—（{len(z)}）"
    mu, t = nw(z["d"].to_numpy(int), z[f"{col}{k}"].to_numpy(float), k)
    return f"{mu:+.2f}（t{t:+.1f}・勝{(z[f'f{k}'] > 0).mean() * 100:.0f}%・{len(z):,}）"


def ok(z, k=20):
    r = []
    for _, a, b in PER[:3]:
        q = z[z["y"].between(a, b) & z[f"x{k}"].notna()]
        if len(q) < 60:
            return ""
        r.append(nw(q["d"].to_numpy(int), q[f"x{k}"].to_numpy(float), k))
    s = np.sign(r[0][0])
    return "✓" if abs(r[0][1]) >= 2.5 and all(np.sign(m) == s and abs(t) >= 1.5 for m, t in r[1:]) else ""


def ev(di, ci):
    """（日の番号, 銘柄の番号）→ 翌日の寄りで買った成績の表"""
    di, ci = np.asarray(di, int), np.asarray(ci, int)
    z = pd.DataFrame({"d": di, "c": ci, "y": G["ix"].year.to_numpy()[di]})
    for k in HZ:
        z[f"x{k}"] = G["x"][k].to_numpy()[di, ci]
        z[f"f{k}"] = G["f"][k].to_numpy()[di, ci]
    return z[z["x5"].notna() & (z["y"] >= 2018)]


def table(L, title, rows, hz=HZ):
    for k in hz:
        L.extend([f"**{title}：{k}営業日後（差・％）**", "", "| 組 | " + " | ".join(p[0] for p in PER) + " | 合格 |", "|---|" + "---|" * (len(PER) + 1)])
        for n, z in rows:
            L.append(f"| {n} | " + " | ".join(cell(z[z["y"].between(a, b)], k) for _, a, b in PER) + f" | {ok(z, k)} |")
        L.append("")


# ───────────── ① ─────────────
def one(i):
    W, ix = G["W"], G["ix"]
    d = pd.DataFrame({n: W[k].iloc[:, i] for n, k in (("open", "O"), ("high", "H"), ("low", "L"), ("close", "C"), ("volume", "Vo"))})
    pos = np.where((d["volume"] > 0) & d["close"].notna() & d["open"].notna())[0]
    d = d.iloc[pos]
    if len(d) < 260:
        return [], []
    j = A.compute(d, True, G["idx"], G["vix"], None, G["gv"], None)["judge"].to_numpy()
    o, h, lo, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    n, out = len(d), []
    ended = pos[-1] < len(ix) - 6   # 上場廃止（最後の取引が終わりより前）
    for t in np.where((j == 4) & (np.r_[0, j[:-1]] != 4))[0]:
        if t + 1 >= n or ix[pos[t]].year < 2018:
            continue
        e = o[t + 1]
        px = None
        last = min(n - 1, t + 60)
        for k in range(t + 1, last + 1):
            if lo[k] <= e * .75:
                px = min(o[k], e * .75) if k > t + 1 else e * .75
                break
            if h[k] >= e * 1.25:
                px = max(o[k], e * 1.25) if k > t + 1 else e * 1.25
                break
        if px is None:
            if t + 60 > n - 1 and not ended:
                continue
            px = c[last]
        out.append((int(pos[t]), i, (px / e - 1 - .002) * 100))
    bo, up, tv = VB.parts(d)
    mx = pd.Series(vcs_series(d), index=d.index).shift(1).rolling(10).max()
    b = (bo & up & (tv >= 1e8)).to_numpy()
    return out, [(int(pos[t]), i, float(mx.iloc[t])) for t in np.where(b)[0] if mx.iloc[t] == mx.iloc[t]]


def study1():
    from research_cloud import dl
    G["idx"] = dl(["1306.T"])["1306.T"]
    G["vix"] = dl(["^VIX"])["^VIX"]["close"]
    iw = dl(["IWF", "IWD"], adjusted=True)
    G["gv"] = A.gv_states((iw["IWF"]["close"] / iw["IWD"]["close"]).dropna())
    with Pool(4) as p:
        R = p.map(one, range(len(G["codes"])), chunksize=20)
    S = pd.DataFrame([x for a, _ in R for x in a], columns=["d", "c", "ret"])
    B = pd.DataFrame([x for _, b in R for x in b], columns=["d", "c", "mx"])
    now = G["li"].iloc[-1].to_numpy()
    mc = G["mc"].to_numpy()
    mc1 = np.nan_to_num(mc[-1])
    S["y"] = G["ix"].year.to_numpy()[S["d"]]
    S["now"], S["pit"], S["cur"] = now[S["c"]], mc[S["d"], S["c"]] >= 1e11, (mc1 >= 1e11)[S["c"]]
    L = ["# ① 上場廃止の銘柄も含めた A1 の成績（自動生成）", "", __doc__.split("①")[0].strip(), "", f"銘柄 {len(G['codes']):,}（うち今は上場していない {int((~now).sum()):,}）。", "",
         "## A1 の買う候補の成績（サイトと同じ売り方。1回あたり・費用を引いたあと）", "", "| 銘柄の選び方 | " + " | ".join(p[0] for p in PER) + " |", "|---|" + "---|" * len(PER)]

    def st(q):
        r = q["ret"]
        return f"{r.mean():+.2f}%・勝{(r > 0).mean() * 100:.0f}%・真ん中{r.median():+.1f}%（{len(q):,}回）" if len(q) >= 30 else f"—（{len(q)}）"
    for n, q in (("ア その日に上場していた全銘柄", S), ("イ 今も上場している銘柄だけ", S[S["now"]]), ("（アだけにある：今は上場していない銘柄）", S[~S["now"]]),
                 ("ウ その日の時価総額1,000億円以上", S[S["pit"]]), ("エ 今の時価総額1,000億円以上", S[S["cur"]]), ("その日は1,000億円未満で、今は1,000億円以上（あと知恵で入る銘柄）", S[S["cur"] & ~S["pit"]])):
        L.append(f"| {n} | " + " | ".join(st(q[q["y"].between(a, b)]) for _, a, b in PER) + " |")
    L.append("")

    def pair(q):
        z = ev(q["d"], q["c"])
        return z
    L += ["## 同じ日の銘柄の平均との差（売り方によらない）", ""]
    table(L, "A1 の買う候補", [("ア 全銘柄", pair(S)), ("イ 今も上場だけ", pair(S[S["now"]])), ("ウ その日1,000億円以上", pair(S[S["pit"]])), ("エ 今1,000億円以上", pair(S[S["cur"]]))], (20, 60))
    hi, lw = B[B["mx"] >= 70], B[B["mx"] < 40]
    nb = lambda q: q[now[q["c"]]]  # noqa: E731
    L += ["## VCS の「縮み→上抜け」（上昇トレンドの中の10日高値の上抜け）", ""]
    table(L, "上抜け", [("縮み70以上のあと・全銘柄", ev(hi["d"], hi["c"])), ("縮み70以上のあと・今も上場だけ", ev(nb(hi)["d"], nb(hi)["c"])), ("縮みなし（40未満）・全銘柄", ev(lw["d"], lw["c"])), ("縮みなし・今も上場だけ", ev(nb(lw)["d"], nb(lw)["c"]))], (20, 60))
    out("jq_a1_eval.md", L)
    G["S"] = S


def out(f, L):
    open(os.path.join(ROOT, "research", f), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)




# ───────────── ② ─────────────
def study2():
    c = ["DiscDate", "DiscTime", "Code", "DocType", "CurPerType", "CurFYEn", "CurPerEn", "OP", "FOP", "NxFOP", "FNP", "DivAnn", "FDivAnn", "DiscNo"]
    f = read("/fins/summary", c, DiscTime=str, DiscNo=str)
    f = f.drop_duplicates("DiscNo").sort_values(["DiscDate", "DiscTime", "DiscNo"])
    for k in ("OP", "FOP", "NxFOP"):
        f[k] = pd.to_numeric(f[k], errors="coerce")
    ci = {x: i for i, x in enumerate(G["codes"])}
    f = f[f["Code"].isin(ci)]
    ix = G["ix"]
    dd = pd.to_datetime(f["DiscDate"])
    tm = f["DiscTime"].fillna("23:59:59").str.slice(0, 5)
    cut = np.where(dd >= "2024-11-05", "15:30", "15:00")
    after = tm.to_numpy() >= cut
    p0 = ix.searchsorted(dd, side="left")
    same = (p0 < len(ix)) & (ix[np.minimum(p0, len(ix) - 1)] == dd.to_numpy())
    f["r"] = p0 + (same & after)        # 反応日
    f["ci"] = f["Code"].map(ci)
    f = f[(f["r"] >= 1) & (f["r"] < len(ix) - 1)]
    print("disclosures", len(f), f["DocType"].fillna("").str.replace(r"_.*", "", regex=True).value_counts().head(12).to_dict(), flush=True)
    mc, C = G["mc"].to_numpy(), G["W"]["C"].ffill().to_numpy()
    rec = []
    for code, g in f.groupby("ci", sort=False):
        fc, opq = {}, {}   # 期末 → 最新の通期予想／（期末, 期間）→ 累計の営業利益
        for r in g.itertuples(index=False):
            m = mc[r.r - 1, code]
            if not m > 0:
                m = np.nan
            fy, per = r.CurFYEn, r.CurPerType
            e = {"r": r.r, "c": code, "rev": np.nan, "revp": np.nan, "yoy": np.nan, "gd": np.nan, "acc": np.nan, "fin": "FinancialStatements" in str(r.DocType)}
            if r.FOP == r.FOP:
                o0 = fc.get(fy)
                if o0 is not None:
                    e["rev"] = (r.FOP - o0) / m * 100
                    e["revp"] = (r.FOP - o0) / abs(o0) * 100 if o0 else np.nan
                fc[fy] = r.FOP
            if e["fin"] and r.OP == r.OP and isinstance(fy, str):
                opq[(fy, per)] = r.OP
                pf = str(int(fy[:4]) - 1) + fy[4:7]
                pv = {"1Q": None, "2Q": "1Q", "3Q": "2Q", "FY": "3Q"}.get(per, "x")
                L_ = {(k[0][:7], k[1]): v for k, v in opq.items()}
                if pv != "x":
                    a, b = L_.get((fy[:7], pv)) if pv else 0, L_.get((pf, pv)) if pv else 0
                    q0 = L_.get((pf, per))
                    if None not in (a, b, q0):
                        e["yoy"] = ((r.OP - a) - (q0 - b)) / m * 100
                if per == "FY" and r.NxFOP == r.NxFOP:
                    e["gd"] = (r.NxFOP - r.OP) / m * 100
                    fc[str(int(fy[:4]) + 1) + fy[4:]] = r.NxFOP
            rec.append(e)
    E = pd.DataFrame(rec)
    E = E.sort_values("r").groupby(["r", "c"], as_index=False).agg({"rev": "sum", "revp": "last", "yoy": "last", "gd": "last", "fin": "max"} | {}).assign()
    has = pd.DataFrame(rec).dropna(subset=["rev"]).drop_duplicates(["r", "c"])[["r", "c"]].assign(h=1)
    E = E.merge(has, "left", ["r", "c"])
    E["re"] = (C[E["r"], E["c"]] / C[E["r"] - 1, E["c"]] - 1) * 100
    mk = np.nanmean(np.where(G["el"].to_numpy(), C / np.vstack([C[:1], C[:-1]]) - 1, np.nan), axis=1) * 100
    E["re"] -= mk[E["r"]]
    z = ev(E["r"], E["c"])
    z = z.join(E[["rev", "revp", "yoy", "gd", "fin", "re", "h"]])
    L = ["# ② 決算・業績予想の修正のあとの値動き（自動生成）", "", __doc__.split("①")[0].strip(), "", "②" + __doc__.split("②")[1].split("③")[0].strip(), "",
         f"開示 {len(f):,} 件、対象になった銘柄日 {len(z):,}。修正と前年差は時価総額に対する％。", ""]
    u, d0 = z[(z["h"] == 1) & (z["rev"] >= .1)], z[(z["h"] == 1) & (z["rev"] <= -.1)]
    table(L, "通期の営業利益の予想の修正", [("上方修正（時価総額の0.1%以上）", u), ("　0.1〜0.5%", u[u["rev"] < .5]), ("　0.5〜1.5%", u[u["rev"].between(.5, 1.5)]), ("　1.5%以上", u[u["rev"] > 1.5]),
                                ("据え置き（決算の発表）", z[(z["h"] == 1) & (z["rev"].abs() < .1) & z["fin"]]), ("下方修正（0.1%以上）", d0), ("　1.5%以上の下方修正", d0[d0["rev"] < -1.5])])
    table(L, "上方修正 × 反応日の値動き（市場の平均との差）", [("反応 +10%以上", u[u["re"] >= 10]), ("反応 +3〜+10%", u[u["re"].between(3, 9.999)]), ("反応 −3〜+3%", u[u["re"].between(-2.999, 2.999)]), ("反応 −3%以下", u[u["re"] <= -3])])
    q = z[z["yoy"].notna()]
    table(L, "四半期の営業利益の前年同期との差", [("+1.5%以上", q[q["yoy"] >= 1.5]), ("+0.3〜+1.5%", q[q["yoy"].between(.3, 1.4999)]), ("−0.3〜+0.3%", q[q["yoy"].between(-.2999, .2999)]), ("−0.3〜−1.5%", q[q["yoy"].between(-1.4999, -.3)]), ("−1.5%以下", q[q["yoy"] <= -1.5])])
    table(L, "増益（+0.3%以上） × 反応日の値動き", [("反応 +10%以上", q[(q["yoy"] >= .3) & (q["re"] >= 10)]), ("反応 +3〜+10%", q[(q["yoy"] >= .3) & q["re"].between(3, 9.999)]), ("反応 −3%以下", q[(q["yoy"] >= .3) & (q["re"] <= -3)])])
    g = z[z["gd"].notna()]
    table(L, "本決算：来期の会社予想（今期の実績との差）", [("増益の予想（+0.5%以上）", g[g["gd"] >= .5]), ("ほぼ横ばい", g[g["gd"].between(-.4999, .4999)]), ("減益の予想（−0.5%以下）", g[g["gd"] <= -.5])])
    a = z[z["fin"]]
    table(L, "決算の発表すべて：反応日の値動きだけで分ける", [("+10%以上", a[a["re"] >= 10]), ("+3〜+10%", a[a["re"].between(3, 9.999)]), ("−3〜+3%", a[a["re"].between(-2.999, 2.999)]), ("−3〜−10%", a[a["re"].between(-9.999, -3)]), ("−10%以下", a[a["re"] <= -10])])
    # A1 の合図 × 直近60営業日の修正・増益
    S = G["S"]
    sg = ev(S["d"], S["c"])
    for nm, col, th in (("rv", "rev", .1), ("yy", "yoy", .3)):
        K = np.zeros(G["mc"].shape, "int8")
        src = E[(E["h"] == 1) & (E["rev"].abs() >= .1)] if col == "rev" else E[E["yoy"].notna()]
        for r, c_, v in src.sort_values("r")[["r", "c", col]].itertuples(index=False):
            K[int(r):int(r) + 61, int(c_)] = 1 if v >= th else (-1 if v <= -th else 0)
        sg[nm] = K[sg["d"], sg["c"]]
    table(L, "A1 の買う候補 × 直近60営業日の開示", [("すべて", sg), ("上方修正があった", sg[sg["rv"] == 1]), ("下方修正があった", sg[sg["rv"] == -1]), ("修正なし", sg[sg["rv"] == 0]),
                                          ("四半期が増益（+0.3%以上）", sg[sg["yy"] == 1]), ("四半期が減益（−0.3%以下）", sg[sg["yy"] == -1]), ("どちらでもない", sg[sg["yy"] == 0])], (20, 60))
    out("jq_fins_eval.md", L)


# ───────────── ③ ─────────────
def shorts():
    """空売り残高の合計（発行済み株式数に対する％）：日 × 銘柄。その日の夕方までに公表されたもの。→ (T, 報告の数)"""
    s = read("/markets/short-sale-report", ["DiscDate", "CalcDate", "Code", "SSName", "DICName", "FundName", "ShrtPosToSO"])
    ci = {x: i for i, x in enumerate(G["codes"])}
    s = s[s["Code"].isin(ci)]
    s["v"] = pd.to_numeric(s["ShrtPosToSO"], errors="coerce")
    s = s[s["v"].notna()]
    if s["v"].quantile(.99) < 1:
        s["v"] *= 100
    s["who"] = s[["SSName", "DICName", "FundName"]].fillna("").agg("|".join, axis=1)
    ix = G["ix"]
    s["d"] = ix.searchsorted(pd.to_datetime(s["DiscDate"]), side="left")
    s = s[s["d"] < len(ix)].sort_values(["d", "CalcDate"])
    T = np.zeros((len(ix) + 1, len(G["codes"])))
    for (c, _), g in s.groupby(["Code", "who"], sort=False):
        g = g.drop_duplicates("d", keep="last")
        d, v = g["d"].to_numpy(), np.where(g["v"].to_numpy() >= .5, g["v"].to_numpy(), 0.0)
        en = np.minimum(np.r_[d[1:], len(ix)], d + 250)   # 1年動きの無い古い報告は消す
        for a, b, x in zip(d, en, v):
            if x:
                T[a, ci[c]] += x
                T[b, ci[c]] -= x
    T = np.round(np.cumsum(T, axis=0)[:-1], 4)
    return T, len(s)


def study3():
    T, nrep = shorts()
    ch = T - np.vstack([np.full((20, T.shape[1]), np.nan), T[:-20]])
    C = G["W"]["C"].ffill()
    tr = (C / C.shift(20) - 1).to_numpy()
    up = (C > C.rolling(200, min_periods=150).mean()).to_numpy()
    dd, cc = np.where(G["el"].to_numpy())
    k = (dd % 5 == 0) & (dd >= 260)
    z = ev(dd[k], cc[k])
    z["s"], z["ch"], z["tr"], z["up"] = T[z["d"], z["c"]], ch[z["d"], z["c"]], tr[z["d"], z["c"]] * 100, up[z["d"], z["c"]]
    L = ["# ③ 空売り残高の水準・増減と、その後の成績（自動生成）", "", __doc__.split("①")[0].strip(), "", "③" + __doc__.split("③")[1].split("合格")[0].strip(), "",
         f"報告 {nrep:,} 件、調べた銘柄日 {len(z):,}。水準は発行済み株式数に対する％の合計。", ""]
    h = z[z["s"] > 0]
    table(L, "水準", [("報告なし", z[z["s"] == 0]), ("0.5〜2%", h[h["s"] < 2]), ("2〜4%", h[h["s"].between(2, 3.9999)]), ("4〜7%", h[h["s"].between(4, 6.9999)]), ("7%以上", h[h["s"] >= 7])])
    table(L, "20営業日の増減", [("1%以上 増えた", z[z["ch"] >= 1]), ("0.3〜1% 増えた", z[z["ch"].between(.3, .9999)]), ("ほぼ同じ（報告あり）", h[h["ch"].abs() < .3]), ("0.3〜1% 減った", z[z["ch"].between(-.9999, -.3)]), ("1%以上 減った", z[z["ch"] <= -1])])
    table(L, "増減 × 株価の向き（20営業日）", [("1%以上増えた × 株価は上げ", z[(z["ch"] >= 1) & (z["tr"] > 0)]), ("1%以上増えた × 株価は下げ", z[(z["ch"] >= 1) & (z["tr"] <= 0)]),
                                    ("1%以上減った × 株価は上げ（買い戻し）", z[(z["ch"] <= -1) & (z["tr"] > 0)]), ("1%以上減った × 株価は下げ", z[(z["ch"] <= -1) & (z["tr"] <= 0)])])
    table(L, "4%以上 × 200日線", [("4%以上 × 200日線の上", z[(z["s"] >= 4) & z["up"]]), ("4%以上 × 200日線の下", z[(z["s"] >= 4) & ~z["up"]])])
    S = G["S"]
    a = ev(S["d"], S["c"])
    a["s"], a["ch"] = T[a["d"], a["c"]], ch[a["d"], a["c"]]
    table(L, "A1 の買う候補 × 空売り残高", [("すべて", a), ("報告なし", a[a["s"] == 0]), ("0.5〜4%", a[(a["s"] > 0) & (a["s"] < 4)]), ("4%以上", a[a["s"] >= 4]), ("20日で0.5%以上増えた", a[a["ch"] >= .5]), ("20日で0.5%以上減った", a[a["ch"] <= -.5])], (20, 60))
    out("jq_short_eval.md", L)


if __name__ == "__main__":
    panel()
    study1()
    for g in (study2, study3):
        try:
            g()
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("FAILED", g.__name__, type(e).__name__, flush=True)
