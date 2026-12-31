"""A1 の買う候補を、AVWAP の高値ゾーンまで押したところで買う案の検証。形と区切りは計算の前に固定。

案：A1 の買う候補（判定4の最初の日）のうち、縮み（VCS）が80以上まで来ていたものに注目する。AVWAP の高値ゾーン（前回高値を起点にした帯）を終値で上に抜けた状態から、
調整で下げてきたところを、ゾーンの上限か下限に指値を置いて買う。安値の切り上げ（Liquidity Pools と同じ山谷の谷が HL）、月足パラボリックか月足MAクラウド（中心）の上向きがあればなお良い。

- 指値：前の日の終値がゾーンの上限より上のときだけ、前の日のゾーンの値に置く。合図の翌日から60営業日まで待ち、最初に届いた日に買う（寄りがそれより安ければ寄り）
  HU 高値ゾーンの上限／HD 高値ゾーンの下限／LU・LD 安値ゾーンの上限・下限（終値が安値ゾーンより上のとき）／NR 4本のうち、前の日の終値のすぐ下にあるもの
  CF 上限に触れ、終値がゾーンの下限を割らずに上限の上へ戻った翌日の寄りで買う（反発を確かめる）
- 比べ：IM 今の手順（合図の翌日の寄り）／P5・P10 合図の日の終値から−5%・−10%の指値／EM 21日EMAの指値／U3・D3 高値ゾーンの上限を3%上・3%下にずらした偽のゾーン
- 縮み：合図の20営業日前から買う前の日までの VCS の最大（合図の前後で80付近まで来たか）。谷：買う前の日までに確定した最後の谷。月足：確定した前の月まで
- 売り方：今の手順と同じ（日本 +25%の利確・−25%の損切り・60営業日。米国 Stage 3・4か180営業日・−25%）。費用0.2%
- 指数との差＝買った日の寄りから60営業日後までの、対象銘柄すべての平均との差（売り方によらない）。t は日ごとの合計で Newey–West
- データ：①J-Quants 2018–26（上場廃止を含む東証の全銘柄。その日の売買代金1億円以上）②Yahoo 2001–26（日本：TOPIX で時価総額1,000億円以上、米国：主要指数。今ある銘柄だけなので甘く出る）
- 決め方：②の2001–17年で良く見えたものを、①の2018–26年で確かめる。両方で今の手順より良く、10銘柄の運用でも前半・後半とも良くなったものだけを採用
出力：research/zone_eval.md
"""
from __future__ import annotations

import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import a1calc as A  # noqa: E402
import research_jq as J  # noqa: E402
import run as RUN  # noqa: E402
from research_avwap import avwap_feats  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WAIT, COST = 60, .002
G = {}
MT = ["IM", "HU", "HD", "LU", "LD", "NR", "CF", "P5", "P10", "EM", "U3", "D3"]
NM = {"IM": "今の手順（翌日の寄り）", "HU": "高値ゾーンの上限", "HD": "高値ゾーンの下限", "LU": "安値ゾーンの上限", "LD": "安値ゾーンの下限", "NR": "すぐ下のゾーンの端（4本のどれか）", "CF": "上限で反発を確かめて翌日",
      "P5": "比べ：終値から−5%", "P10": "比べ：終値から−10%", "EM": "比べ：21日EMA", "U3": "比べ：上限を3%上にずらす", "D3": "比べ：上限を3%下にずらす"}
CO = ["m", "t", "d", "c", "ep", "x", "ret", "retz", "xs", "vm", "hl", "mo", "up", "dist", "ax", "vr", "mc"]


def one(i):
    W, jp = G["W"], G["jp"]
    d = pd.DataFrame({n: W[k][:, i] for n, k in (("open", "O"), ("high", "H"), ("low", "L"), ("close", "C"), ("volume", "Vo"))}, index=G["ix"])
    pos = np.where((d["volume"] > 0) & d["close"].notna() & d["open"].notna())[0]
    d = d.iloc[pos]
    n = len(d)
    if n < 300:
        return []
    try:
        z = A.compute(d, jp, G["idx"], G["vix"], G["spy"], G["gv"], None)
    except Exception as e:  # noqa: BLE001
        print("fail", i, e, file=sys.stderr)
        return []
    j, stg, up = z["judge"].to_numpy(), z["stage"].to_numpy(), z["up"].to_numpy()
    ax, vr = z["atrx"].to_numpy(float), z["vol"].to_numpy(float)
    sig = [t for t in np.where((j == 4) & (np.r_[0, j[:-1]] != 4))[0] if t + 1 < n and G["ix"][pos[t]].year >= G["y0"] and G["el"][pos[t], i]]
    if not sig:
        return []
    o, h, lo, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    Hu, Hd, Lu, Ld = avwap_feats(d)
    vc = np.nan_to_num(np.asarray(RUN.vcs_series(d), float))
    em = d["close"].ewm(span=21, adjust=False).mean().to_numpy()
    hl = np.zeros(n)
    for a, k, _, m, _ in RUN.swing_points(d):
        if k == -1 and a + 5 < n:
            hl[a + 5:] = 1 if m == 3 else 0
    per = d.index.to_period("M")
    M = d.groupby(per).agg(high=("high", "max"), low=("low", "min"), close=("close", "last"))
    ps = np.asarray(A.ps_state(*(M[k].to_numpy(float) for k in ("high", "low", "close")))[0], float) if len(M) > 7 else np.zeros(len(M))
    cm = ((M["high"].rolling(6).mean() + M["low"].rolling(6).mean()) / 2).diff() > 0
    mo = pd.Series(((ps == 1) | cm.to_numpy()).astype(float), index=M.index).shift(1).reindex(per).fillna(0).to_numpy()
    ended = pos[-1] < len(G["ix"]) - 6
    hold = 60 if jp else 180
    out = []

    def leave(k0, e, same, z0=None):
        """k0 日に e で買った → (売った日, 損益)。same：その日のうちに買っていて、損切りだけその日も見る。z0：終値がこの値を割ったら翌日の寄りで売る"""
        last = min(n - 1, k0 + hold - 1 if not same else k0 + hold)
        for k in range(k0, last + 1):
            first = k == k0
            if lo[k] <= e * .75:
                return k, (e * .75 if first else min(o[k], e * .75))
            if first and same:
                continue
            if jp and h[k] >= e * 1.25:
                return k, (e * 1.25 if first else max(o[k], e * 1.25))
            if not jp and stg[k] in (3, 4) and k + 1 < n:
                return k + 1, o[k + 1]
            if z0 is not None and c[k] < z0 and k + 1 < n:
                return k + 1, o[k + 1]
        if last < (k0 + hold - 1 if not same else k0 + hold) and not ended:
            return None
        return last, c[last]

    def add(m, t, k, e, same):
        a = leave(k, e, same)
        if a is None or not e > 0:
            return
        b = leave(k, e, same, Hd[k - 1] * .97 if Hd[k - 1] == Hd[k - 1] else None) or a
        q = min(n - 1, k + 59)
        ub = G["U"][pos[k]]
        xs = (c[q] / e - 1) * 100 - ub if k + 59 < n or ended else np.nan
        out.append((m, int(pos[t]), int(pos[k]), i, float(e), int(pos[a[0]]), (a[1] / e - 1 - COST) * 100, (b[1] / e - 1 - COST) * 100, xs, float(vc[max(0, t - 20):k].max()), float(hl[k - 1]), float(mo[k]), float(up[t]), float(c[t] / Hu[t] - 1) * 100, float(ax[t]), float(vr[t]), float(G["mc"][pos[t], i]) if G.get("mc") is not None else np.nan))

    for t in sig:
        add("IM", t, t + 1, o[t + 1], False)
        end = min(n, t + 1 + WAIT)
        done = set()
        touch = None
        for k in range(t + 1, end):
            p = k - 1
            hu, hd, lu, ld, cp = Hu[p], Hd[p], Lu[p], Ld[p], c[p]
            L = {"P5": c[t] * .95, "P10": c[t] * .9, "EM": em[p] if cp > em[p] else np.nan}
            if cp > hu:
                L.update(HU=hu, HD=hd, D3=hu * .97, U3=hu * 1.03 if cp > hu * 1.03 else np.nan)
            if cp > lu:
                L.update(LU=lu, LD=ld)
            if cp > hu:
                s = [v for v in (hu, hd, lu, ld) if v < cp]
                L["NR"] = max(s)
            for m, v in L.items():
                if m not in done and v == v and lo[k] <= v:
                    done.add(m)
                    add(m, t, k, min(o[k], v), True)
            if "CF" not in done:
                if cp > hu and lo[k] <= Hu[k]:
                    touch = k
                if touch is not None and c[k] < Hd[k]:
                    touch = None
                if touch is not None and c[k] > Hu[k] and k + 1 < n:
                    done.add("CF")
                    add("CF", t, k + 1, o[k + 1], False)
    return out


def setup(W, ix, el, jp, y0, mc=None):
    """W：O・H・L・C・Vo の表。U：その日の寄りから60営業日後までの、対象銘柄の平均（％）"""
    from research_cloud import dl
    cl = W["C"].ffill()
    f = ((cl.shift(-59) / W["O"] - 1) * 100).where(el.shift(1, fill_value=False))
    f = f.where(f < 400)
    G.update(mc=mc, W={k: W[k].to_numpy(float) for k in ("O", "H", "L", "C", "Vo")}, ix=ix, el=el.to_numpy(), jp=jp, y0=y0, U=f.mean(axis=1).to_numpy(), cl=cl.to_numpy(float))
    G["vix"] = dl(["^VIX"])["^VIX"]["close"]
    if jp:
        G["idx"], G["spy"] = dl(["1306.T"])["1306.T"], None
        iw = dl(["IWF", "IWD"], adjusted=True)
        G["gv"] = A.gv_states((iw["IWF"]["close"] / iw["IWD"]["close"]).dropna())
    else:
        G["idx"], G["spy"], G["gv"] = dl(["^GSPC"])["^GSPC"], dl(["SPY"])["SPY"]["close"], None
    with Pool(4) as p:
        R = p.map(one, range(W["C"].shape[1]), chunksize=10)
    D = pd.DataFrame([x for r in R for x in r], columns=CO)
    D["y"] = ix.year.to_numpy()[D["t"]]
    return D


def yahoo(jp):
    from research_cloud import dl
    m = "jp" if jp else "us"
    u = pd.read_csv(os.path.join(ROOT, "data", f"universe_{m}.csv"), dtype=str)
    if jp:
        u = u[u["idx"].fillna("").str.contains("TOPIX") & (pd.to_numeric(u["mcap"], errors="coerce") >= 1e11)]
        px = dl([f"{c}.T" for c in u["code"]])
    else:
        u = u[u["idx"].fillna("") != ""]
        px = dl([str(c).replace(".", "-") for c in u["code"]])
    W = {k: pd.concat({t: d[n][~d.index.duplicated()] for t, d in px.items()}, axis=1).sort_index().loc["1999":] for k, n in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close"), ("Vo", "volume"))}
    ok = W["C"].notna().sum(axis=1) > 20
    W = {k: v[ok] for k, v in W.items()}
    el = (W["C"] * W["Vo"]).fillna(0).rolling(20).mean() >= (1e8 if jp else 1e7)
    return setup(W, W["C"].index, el, jp, 2001)


def full(D):
    return (D["vm"] >= 80) & (D["hl"] == 1) & (D["mo"] == 1)


def st(q, r="ret"):
    if len(q) < 30:
        return f"—（{len(q)}）"
    mu, t = J.nw(q["d"].to_numpy(int), q[r].to_numpy(float), 60)
    return f"{mu:+.2f}・勝{(q[r] > 0).mean() * 100:.0f}%（{len(q):,}）" if r != "xs" else f"{mu:+.2f}（t{t:+.1f}）"


def diff(a, b, r="ret"):
    """買い方 a と b（重ならない日の出来事の平均どうし）の差と t"""
    if len(a) < 60 or len(b) < 60:
        return "—"
    x, y = J.nw(a["d"].to_numpy(int), a[r].to_numpy(float), 60), J.nw(b["d"].to_numpy(int), b[r].to_numpy(float), 60)
    s = lambda v: v[0] / v[1] if v[1] else 9e9  # noqa: E731
    return f"{x[0] - y[0]:+.2f}（t{(x[0] - y[0]) / (s(x) ** 2 + s(y) ** 2) ** .5:+.1f}）"


def port(L, D, per, runs=40, slots=10):
    """10銘柄の運用。同じ日の候補は合図の日の上げ%の大きい順。合図の25%を抜いた40通りの平均（年率／最大の落ち込み）と、今の手順との差"""
    cl, ix = G["cl"], G["ix"]
    im = D["m"] == "IM"
    f8 = D["vm"] >= 80
    V = [("今の手順", im), ("縮み80以上だけを、今の手順で買う", im & f8), ("そろったものだけを、今の手順で買う", im & full(D))]
    for m in ("HU", "HD", "NR", "CF", "P5", "EM"):
        V.append((f"押し目だけ：{NM[m]}", D["m"] == m))
    V += [("押し目だけ：上限・縮み80以上", (D["m"] == "HU") & f8), ("押し目だけ：上限・そろったもの", (D["m"] == "HU") & full(D)), ("押し目だけ：すぐ下の端・縮み80以上", (D["m"] == "NR") & f8),
          ("今の手順＋押し目も買う（上限）", im | (D["m"] == "HU")), ("今の手順＋押し目も買う（上限・縮み80以上）", im | ((D["m"] == "HU") & f8)), ("今の手順＋押し目も買う（すぐ下の端・縮み80以上）", im | ((D["m"] == "NR") & f8))]
    sim(L, D, per, [(n, q, None) for n, q in V], "10銘柄の運用", runs, slots)


def sim(L, D, per, V, title, runs=40, slots=10):
    """V：(名前, 使う行, 並べ方)。並べ方 None＝上げ%の大きい順／"rand"＝でたらめ／"low"＝上げ%の小さい順／列（True を先に、その中は上げ%の大きい順）"""
    cl, ix = G["cl"], G["ix"]
    rng = np.random.default_rng(11)
    key = pd.factorize(D["t"].to_numpy(np.int64) * 100000 + D["c"].to_numpy(np.int64))[0]
    K = [rng.random(key.max() + 1) >= .25 for _ in range(runs)]
    A_ = {k: D[k].to_numpy() for k in ("d", "x", "c", "ep", "ret", "up", "t")}
    y = ix.year.to_numpy()
    a0 = int(np.argmax(y >= per[0][1]))
    res = {}
    yr = {}
    up0 = np.nan_to_num(A_["up"])
    for name, q, od in V:
        by = {}
        for r in np.where(q.to_numpy())[0]:
            by.setdefault(int(A_["d"][r]), []).append(int(r))
        M, use, Y = [], [], []
        rg = np.random.default_rng(5)
        for keep in K:
            w0 = rg.random(len(D)) if isinstance(od, str) and od == "rand" else up0 if isinstance(od, str) else -up0 if od is None else -up0 - 1e6 * np.asarray(od, float)
            for v in by.values():
                v.sort(key=lambda r: w0[r])
            cash, held, cv = 1.0, [], np.ones(len(ix))
            nh = 0
            for di in range(a0, len(ix)):
                if held:
                    cash += sum(s * (1 + A_["ret"][r] / 100) for r, s in held if A_["x"][r] <= di)
                    held = [(r, s) for r, s in held if A_["x"][r] > di]
                val = cash + sum(s * cl[di, A_["c"][r]] / A_["ep"][r] for r, s in held)
                if di in by:
                    hc = {A_["c"][r] for r, _ in held}
                    for r in by[di]:
                        if len(held) >= slots:
                            break
                        if not keep[key[r]] or A_["c"][r] in hc:
                            continue
                        s = min(val / slots, cash)
                        if s <= 0:
                            break
                        if A_["x"][r] <= di:
                            cash += s * A_["ret"][r] / 100
                            continue
                        cash -= s
                        held.append((r, s))
                        hc.add(A_["c"][r])
                nh += len(held)
                cv[di] = val
            w = []
            for _, a, b in per:
                e = cv[a0:][(y[a0:] >= a) & (y[a0:] <= b)]
                w.append(((e[-1] / e[0]) ** (245 / len(e)) * 100 - 100, (e / np.maximum.accumulate(e) - 1).min() * 100))
            M.append(w)
            Y.append([cv[y == a][-1] / cv[y < a][-1] * 100 - 100 if (y < a).any() else cv[y == a][-1] * 100 - 100 for a in range(per[0][1], 2027)])
            use.append(nh / (len(ix) - a0) / slots)
        res[name] = (np.array(M), np.mean(use) * 100)
        yr[name] = np.mean(Y, axis=0)
    b = res["今の手順"][0]
    L += [f"### {title}（年率％／最大の落ち込み％。かっこは今の手順との年率の差±標準誤差）", "", "| 買い方 | " + " | ".join(p[0] for p in per) + " | 資金が働く割合 | 今の手順に勝った年 |", "|---|" + "---|" * (len(per) + 2)]
    for name, (M, u) in res.items():
        c = []
        for k in range(len(per)):
            e = M[:, k, 0] - b[:, k, 0]
            c.append(f"{M[:, k, 0].mean():.1f}／{M[:, k, 1].mean():.0f}" + ("" if name == "今の手順" else f"（{e.mean():+.1f}±{e.std(ddof=1) / runs ** .5:.1f}）"))
        L.append(f"| {name} | " + " | ".join(c) + f" | {u:.0f}% | {(yr[name] > yr['今の手順']).sum()}／{len(yr[name])} |")
    L.append("")


def dif(q, f, r="xs"):
    """f が真の回と偽の回の、平均の差と t（日ごとの合計で Newey–West。同じ日どうしの似た動きも数える）"""
    k = q[r].notna()
    q, f = q[k], f[k].to_numpy(bool)
    if f.sum() < 60 or (~f).sum() < 60:
        return "—"
    v = q[r].to_numpy(float)
    a, b = v[f].mean(), v[~f].mean()
    e = np.where(f, (v - a) / f.sum(), -(v - b) / (~f).sum())
    d = q["d"].to_numpy(int)
    u = np.bincount(d - d.min(), weights=e)
    s2 = (u * u).sum() + 2 * sum((1 - h / 61) * (u[h:] * u[:-h]).sum() for h in range(1, min(61, len(u))))
    return f"{a - b:+.2f}（t{(a - b) / max(s2, 1e-12) ** .5:+.1f}）"


def follow(L, D, per):
    """追試：待たずに買うとき、縮み・安値切り上げ・月足で選ぶのは本物か（①の1回目の結果を見たあとに足した。境目・並べ方・年ごと・規模で崩れないかを見る）"""
    im = D[D["m"] == "IM"]
    P = lambda q, a, b: q[q["y"].between(a, b)]  # noqa: E731
    two = (im["hl"] == 1) & (im["mo"] == 1)
    base = [("縮み80以上", im["vm"] >= 80), ("安値切り上げ", im["hl"] == 1), ("月足が上向き", im["mo"] == 1), ("安値切り上げ＋月足", two)]
    base += [(f"縮み{v}以上＋安値切り上げ＋月足", two & (im["vm"] >= v)) for v in (60, 70, 75, 80, 85, 90)]
    big = im["mc"] >= 1e11
    calm = (im["ax"] < 10) & (im["up"] < 10) & (im["vr"] < 5)
    L += ["### 追試：待たずに買うときの選び方（満たす回 − 満たさない回。対象銘柄の平均との差で比べる、かっこ内は t）", "", "| 条件 | 件数 | " + " | ".join(p[0] for p in per) + " |", "|---|---|" + "---|" * len(per)]
    for n, f in base:
        L.append(f"| {n} | {int(f.sum()):,} | " + " | ".join(dif(P(im, a, b), P(f.to_frame("f").assign(y=im["y"]), a, b)["f"]) for _, a, b in per) + " |")
    for n, k in (("時価総額1,000億円以上の中で", big), ("時価総額1,000億円未満の中で", im["mc"] < 1e11), ("おすすめの除外（ATR倍10・当日10%・出来高5倍）のあとで", calm)):
        q = im[k]
        f = full(q)
        L.append(f"| {n}・3つともそろう | {int(f.sum()):,} | " + " | ".join(dif(P(q, a, b), f[q["y"].between(a, b)]) for _, a, b in per) + " |")
    f = full(im)
    L += ["", "年ごと（損益％、3つともそろう ／ それ以外。件数はそろった回）", "", "| 年 | そろう | それ以外 | 件数 |", "|---|---|---|---|"]
    for a in range(per[0][1], 2027):
        k = im["y"] == a
        if (k & f).sum():
            L.append(f"| {a} | {im['ret'][k & f].mean():+.1f} | {im['ret'][k & ~f].mean():+.1f} | {int((k & f).sum())} |")
    L.append("")
    i = D["m"] == "IM"
    g = full(D)
    c2 = (D["ax"] < 10) & (D["up"] < 10) & (D["vr"] < 5)
    sim(L, D, per, [("今の手順", i, None), ("でたらめの順", i, "rand"), ("上げ%の小さい順", i, "low"), ("縮み80以上を先に", i, D["vm"] >= 80), ("3つともそろうものを先に", i, g), ("おすすめの除外をして、でたらめの順", i & c2, "rand"),
                    ("おすすめの除外をして、3つともそろうものを先に", i & c2, g), ("3つともそろうものだけ", i & g, None), ("3つともそろうものだけ・でたらめの順", i & g, "rand"), ("同じ数だけでたらめに選ぶ", i & (np.random.default_rng(3).random(len(D)) < g[i].mean()), "rand")], "追試：10銘柄の運用。買う順番を替える")


def report(L, D, per):
    im = D[D["m"] == "IM"]
    ns = len(im)
    L += [f"合図 {ns:,}回。高値ゾーンが引けている割合 {im['dist'].notna().mean() * 100:.0f}%、合図の日に終値が上限より上 {(im['dist'] > 0).mean() * 100:.0f}%、上限からの離れの真ん中 {im['dist'].median():+.0f}%。", "",
          "### 1回あたりの損益（％）と、対象銘柄の平均との差（60営業日、かっこ内は t）", "", "| 買い方 | 届いた割合 | " + " | ".join(f"{p[0]} | 平均との差" for p in per) + " |", "|---|---|" + "---|---|" * len(per)]
    for m in MT:
        q = D[D["m"] == m]
        L.append(f"| {NM[m]} | {len(q) / ns * 100:.0f}% | " + " | ".join(st(z) + " | " + st(z[z["xs"].notna()], "xs") for z in (q[q["y"].between(a, b)] for _, a, b in per)) + " |")
    L += ["", "### 条件を足していく（損益％）", "", "| 買い方と条件 | " + " | ".join(p[0] for p in per) + " |", "|---|" + "---|" * len(per)]
    F = [("条件なし", lambda q: q["vm"] > -1), ("縮み80以上", lambda q: q["vm"] >= 80), ("縮み70以上", lambda q: q["vm"] >= 70), ("縮み60未満", lambda q: q["vm"] < 60), ("安値切り上げ", lambda q: q["hl"] == 1), ("月足が上向き", lambda q: q["mo"] == 1),
         ("縮み80以上＋安値切り上げ", lambda q: (q["vm"] >= 80) & (q["hl"] == 1)), ("縮み80以上＋月足が上向き", lambda q: (q["vm"] >= 80) & (q["mo"] == 1)), ("3つともそろう", full)]
    for m in ("IM", "HU", "HD", "NR", "CF"):
        for n, f in F:
            q = D[D["m"] == m]
            q = q[f(q)]
            L.append(f"| {NM[m]}・{n} | " + " | ".join(st(q[q["y"].between(a, b)]) for _, a, b in per) + " |")
    L += ["", "### 差（損益％、かっこ内は t）", "", "| 比べ | " + " | ".join(p[0] for p in per) + " |", "|---|" + "---|" * len(per)]
    s = lambda m, f=None: (lambda q: q if f is None else q[f(q)])(D[D["m"] == m])  # noqa: E731
    v8, v6 = (lambda q: q["vm"] >= 80), (lambda q: q["vm"] < 60)
    for n, a, b in [("上限の押し目 − 今の手順", s("HU"), s("IM")), ("上限の押し目 − 偽のゾーン（3%上）", s("HU"), s("U3")), ("上限の押し目 − 偽のゾーン（3%下）", s("HU"), s("D3")), ("上限の押し目 − 21日EMA", s("HU"), s("EM")),
                    ("上限の押し目：縮み80以上 − 60未満", s("HU", v8), s("HU", v6)), ("今の手順：縮み80以上 − 60未満", s("IM", v8), s("IM", v6)), ("3つそろう上限の押し目 − 今の手順", s("HU", full), s("IM")), ("反発を確かめる − 触れたら買う", s("CF"), s("HU"))]:
        L.append(f"| {n} | " + " | ".join(diff(a[a["y"].between(p, q)], b[b["y"].between(p, q)]) for _, p, q in per) + " |")
    L += ["", "### 売り方を「終値がゾーンの下限を3%割ったら翌日の寄りで売る」に替えた場合（損益％）", "", "| 買い方 | " + " | ".join(p[0] for p in per) + " |", "|---|" + "---|" * len(per)]
    for m in ("HU", "HD", "CF"):
        q = D[D["m"] == m]
        L.append(f"| {NM[m]} | " + " | ".join(st(q[q["y"].between(a, b)], "retz") for _, a, b in per) + " |")
    L.append("")
    port(L, D, per)
    follow(L, D, per)


def main():
    L = ["# A1 の買う候補を、AVWAP のゾーンまで押したところで買う案の検証（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    J.HZ = (60,)
    J.panel()
    W = J.G["W"]
    D = setup(W, J.G["ix"], (W["Va"].fillna(0).rolling(20).mean() >= 1e8) & J.G["li"], True, 2018, np.asarray(J.G["mc"], float))
    J.G.clear()
    L += [f"## ① 日本株・上場廃止を含む全銘柄（J-Quants、{W['C'].shape[1]:,}銘柄）", ""]
    report(L, D, [("全期間", 2018, 2026), ("2018–21", 2018, 2021), ("2022–26", 2022, 2026), ("2024–26", 2024, 2026)])
    del W, D
    P = [("全期間", 2001, 2026), ("2001–14", 2001, 2014), ("2001–17", 2001, 2017), ("2018–26", 2018, 2026), ("2023–26", 2023, 2026)]
    for jp in (True, False):
        D = yahoo(jp)
        L += [f"## ② {'日本株（TOPIX・時価総額1,000億円以上' if jp else '米国株（主要指数'}、Yahoo、{G['cl'].shape[1]:,}銘柄。今ある銘柄だけ）", ""]
        report(L, D, P)
    J.out("zone_eval.md", L)


if __name__ == "__main__":
    main()
