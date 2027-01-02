"""TradingView の4本（B3 ATR Zones・B11 Swing Structure・B18 GMMA・B19 Auto AVWAP Bands）に付ける札の成績。札の決め方は計算の前に固定（日足・初期値。どれも漏れも重なりも無い）：

- ATR（B3）：50日線からの距離を、その日の ATR(14) の何倍かで測る（50日線の下は、線をはさんで折り返して測る）。その銘柄の直近504日の上側・下側それぞれの上位10%の位置から外をゾーンとする（片側100日未満は7倍）。過熱＝終値が上のゾーンの中か上、売られすぎ＝下のゾーンの中か下、平常＝その間
- 波（B11）：山谷は左右5本（src/hl.py。同じ高さは後ろの足＝TradingView と同じ）。戻り高値を終値で超えたら上昇、押し安値を終値で割ったら下降（ダウ）。上昇＝ダウが上昇で、直近の高値も安値も切り上げか、終値が直近の山より上。調整中＝ダウは上昇のまま、そのほか。下降＝ダウが下降で、どちらも切り下げか、終値が直近の谷より下。反発中＝ダウは下降のまま、そのほか
- GMMA（B18）：短期 5〜30・長期 75〜200。上昇＝短期6本が長期6本の上で、長期が上昇順・上向き。下降＝その逆。調整中＝上昇のあと、まだ下降になっていない間。反発中＝下降のあと、まだ上昇になっていない間
- AVWAP（B19）：前回高値・前回安値を起点にした2本の帯（起点の決め方は src/avwap_auto.py）。帯の上＝終値が2本とも上限より上、帯の下＝2本とも下限より下、接近＝2本の距離が ATR(20) 以内で、終値がその間、帯の間＝そのほか
- それぞれ、今日入った日と、続いて20日以内・21日目以降も見る
- 対象・買い方・差・合格は research_volbal.py と同じ（2001–15年で |t|≥3、2016–26年で |t|≥3、向きが全部同じ）。日本株と米国株
出力：research/badge4_eval.md（集計した数字だけ）
"""
from __future__ import annotations

import bisect
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import avwap_auto as AV  # noqa: E402
import hl as HL  # noqa: E402
import research_volbal as R  # noqa: E402

_feats = R.feats


def tr_(h, l, c):
    p = c.shift(1)
    return pd.concat([h - l, (h - p).abs(), (l - p).abs()], axis=1).max(axis=1)


def atr_zone(h, l, c, n=504):
    """→ (距離の倍数（下は折り返し・マイナス）, 上のゾーンの内側・外側, 下のゾーンの内側・外側)"""
    m, t = c.rolling(50).mean(), tr_(h, l, c).ewm(alpha=1 / 14, adjust=False).mean()
    px = c.where(c >= m, m * m / c)
    e = (np.sign(c - m) * px * (px - m) / (m * t)).to_numpy()
    out = np.full((4, len(e)), np.nan)
    up, dn = [], []

    def q(a, p):
        x = p * (len(a) - 1)
        k = int(x)
        return a[k] + (x - k) * (a[k + 1] - a[k]) if k + 1 < len(a) else a[k]

    def b(a):
        if len(a) >= 100:
            x, y = q(a, .9), q(a, .99)
            if y > x:
                return x, y
        return 7.0, 13.0
    for i, v in enumerate(e):
        if i == 0 or changed:
            lv = (*b(up), *b(dn))
        out[:, i] = lv
        changed = False
        if v > 0:
            bisect.insort(up, v)
            changed = True
        elif v < 0:
            bisect.insort(dn, -v)
            changed = True
        if i >= n:
            o = e[i - n]
            if o > 0:
                up.pop(bisect.bisect_left(up, o))
                changed = True
            elif o < 0:
                dn.pop(bisect.bisect_left(dn, -o))
                changed = True
    return e, out


def dow(d):
    """→ (ダウの向き 1/-1/0, 直近の高値が切り上げ 1/切り下げ -1/0, 直近の安値 同じ, 押し安値, 戻り高値, 直近の山, 直近の谷)。B11 の f_core と hh_up・hl_up と同じ"""
    c = d["close"].to_numpy(float)
    n = len(c)
    ev = {}
    for p in HL.swing_points(d, late=True):
        ev.setdefault(p[0] + HL.R, []).append(p)
    T, A, B, O, M, H, K = (np.zeros(n) for _ in range(7))
    lh = ll = ph = sh = sl = np.nan
    zz = t = a = b = 0
    ah = al = False
    for i in range(n):
        for _, z, v, m, _ in ev.get(i, ()):
            if z == 1:
                if zz != 1:
                    ph = lh
                if v > ph and ll == ll:
                    if sl != ll:
                        al = True
                    sl = ll
                if zz != 1 or v > lh:
                    lh = v
                a, zz = (1 if m == 1 else -1 if m == 2 else 0), 1
            else:
                if v < ll and lh == lh:
                    if sh != lh:
                        ah = True
                    sh = lh
                if zz != -1 or v < ll:
                    ll = v
                b, zz = (1 if m == 3 else -1 if m == 4 else 0), -1
        u, w = ah and c[i] > sh, al and c[i] < sl
        if u:
            ah = False
        if w:
            al = False
        if u or w:
            t = 1 if u and not w else -1 if w and not u else (1 if c[i] >= d["open"].iloc[i] else -1)
        T[i], A[i], B[i], O[i], M[i], H[i], K[i] = t, a, b, sl, sh, lh, ll
    return T, A, B, O, M, H, K


def gmma(c):
    """→ (そのときの判定 1/0/-1, 確定トレンド, 長期が上昇順で上向き, 長期が下降順で下向き)"""
    E = lambda n: c.ewm(span=n, adjust=False).mean().to_numpy()  # noqa: E731
    S, Lg = np.array([E(n) for n in (5, 10, 15, 20, 25, 30)]), np.array([E(n) for n in (75, 100, 125, 150, 175, 200)])
    a = Lg.mean(0)
    da = np.diff(a, prepend=np.nan)
    lb, ls = (np.diff(Lg, axis=0) < 0).all(0) & (da > 0), (np.diff(Lg, axis=0) > 0).all(0) & (da < 0)
    st = np.where((S.min(0) > Lg.max(0)) & lb, 1, np.where((S.max(0) < Lg.min(0)) & ls, -1, 0))
    st[:200] = 0
    tr = pd.Series(st, dtype=float).replace(0, np.nan).ffill().fillna(0).to_numpy()
    return st, tr, lb, ls


def bands(d):
    """→ 2本の帯 (高値側の上限・下限, 安値側の上限・下限), 新しい方の起点からの本数。その日に分かっていた起点だけを使う"""
    x = pd.DataFrame({"date": d.index, "high": d["high"].to_numpy(float), "low": d["low"].to_numpy(float)})
    r = AV.run(x)
    v = d["volume"].to_numpy(float)
    V = np.concatenate([[0], np.cumsum(v)])
    i = np.arange(len(v))
    o = []
    for a in (r.hiBar, r.loBar):
        for k in ("high", "low"):
            P = np.concatenate([[0], np.cumsum(x[k].to_numpy() * v)])
            with np.errstate(invalid="ignore", divide="ignore"):
                o.append(np.where(a >= 0, (P[i + 1] - P[np.maximum(a, 0)]) / (V[i + 1] - V[np.maximum(a, 0)]), np.nan))
    return o, i - np.maximum(r.hiBar, r.loBar)


def feats(d, is_jp):
    f = _feats(d, is_jp)
    if f is None:
        return None
    f = f[[k for k in f.columns if k in ("el", "p20", "p60") or k.startswith("s_") or k in [f"f{h}" for h in R.HZ]]].copy()
    d = d[d["volume"] > 0]
    d = d[~d.index.duplicated()]
    h, l, c = (d[k].astype(float) for k in ("high", "low", "close"))
    i = np.arange(len(d), dtype=float)
    Q = []
    e, z = atr_zone(h, l, c)
    Q += [("ATR 過熱", e >= z[0]), ("ATR 売られすぎ", -e >= z[2]), ("ATR 平常", (e < z[0]) & (-e < z[2])), ("ATR 過熱（ゾーンの外側より上）", e >= z[1]), ("ATR 売られすぎ（ゾーンの外側より下）", -e >= z[3])]
    t, a, b, _, _, lh, ll = dow(d)
    x = c.to_numpy()
    up, dn = ((a >= 0) & (b >= 0)) | (x > lh), ((a <= 0) & (b <= 0)) | (x < ll)
    Q += [("波 上昇", (t == 1) & up), ("波 調整中", (t == 1) & ~up), ("波 反発中", (t == -1) & ~dn), ("波 下降", (t == -1) & dn)]
    s, g, lb, ls = gmma(c)
    Q += [("GMMA 上昇", s == 1), ("GMMA 調整中", (g == 1) & (s != 1)), ("GMMA 反発中", (g == -1) & (s != -1)), ("GMMA 下降", s == -1),
          ("GMMA 調整中（長期まで崩れた）", (g == 1) & (s != 1) & ~lb), ("GMMA 反発中（長期まで崩れた）", (g == -1) & (s != -1) & ~ls)]
    (u1, d1, u2, d2), k = bands(d)
    at = tr_(h, l, c).rolling(20).mean().to_numpy()
    ok = ~np.isnan(u1 + u2)
    ab, be = ok & (x > u1) & (x > u2), ok & (x < d1) & (x < d2)
    cv = ok & ~ab & ~be & (k >= 20) & (d1 > u2) & (d1 - u2 <= at) & (x >= d2) & (x <= u1)
    Q += [("AVWAP 帯の上", ab), ("AVWAP 接近", cv), ("AVWAP 帯の間", ok & ~ab & ~be & ~cv), ("AVWAP 帯の下", be)]
    for n, q in Q:
        f[n] = q
        j = i - pd.Series(np.where(~q, i, np.nan)).ffill().fillna(-1).to_numpy()
        f[f"{n}：今日入った"], f[f"{n}：20日以内"], f[f"{n}：21日目以降"] = q & (j == 1), q & (j <= 20), q & (j > 20)
    return f


def main():
    import run as RUN
    R.feats, R.RANK = feats, {}
    L = ["# ATR・波・GMMA・AVWAP の札の成績（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""]
    for m in ("jp", "us"):
        uni = pd.read_csv(os.path.join(R.ROOT, "data", f"universe_{m}.csv"), dtype=str)
        tk = [f"{c}.T" for c in uni["code"]] if m == "jp" else [str(c).replace(".", "-") for c in uni["code"]]
        px = RUN.download(tk, period="max")
        D = R.frame(px, m == "jp")
        px = None
        r, _ = R.report(D, "日本株" if m == "jp" else "米国株")
        L += r
        D = None
        open(os.path.join(R.ROOT, "research", "badge4_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
