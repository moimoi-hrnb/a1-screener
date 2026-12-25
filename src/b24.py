"""TradingView の自作インジケータ「B24_Simple Volume Plus [Light]」v11 と同じ決め方で、サイトのチャートの出来高の段に出すものを作る。

式・しきい値・順番は Pine と同じにする（片方だけ変えない）。根拠の数字は B24 のコードの先頭にある説明と同じ。
サイトに無いもの：場中の引けの見込み（サイトは引け後の数字）、S高の翌日の実績（分割の調整をしていない値段が要る）。

返すもの（最後の n 本。画面は docs/index.html の volSVG が描く）
  v・t   出来高で見るとき・売買代金で見るとき（売買代金が無いものは t なし）
     k   棒の色を1本1文字で：p 直前10本のどの下げより多い上げ／s その逆／u 平均より多い上げ／d 平均より多い下げ／y 極端に少ない／n ふだん
     a   50本平均の線の高さを1本1文字で：(文字の番号−35)÷80×(表示中のいちばん高い棒)。空白＝なし
     m   最大の印 [[何本目, "E"か"Y"], …]
     r   最後の足が平均の何倍か
  w      急増の印 [[何本目, 4＝▼▼ 3＝▼ 1＝●], …]
  h      細り（背景）の区間 [[始まり, 終わり], …]
  s      最後の足の状態：4＝▼▼ 3＝▼ 2＝極端に少ない 7＝高値で張り付き 6＝安値で張り付き 1＝細り 0＝注意なし。注意を出さない足（日本株の日足以外）は無し
  q      細りの説明用：[20日平均÷120日平均, 60日の範囲の位置]（細りのときだけ）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PP, AVG, DRY, SURGE = 10, 50, 0.20, 3.0


def _avg(s: pd.Series) -> pd.Series:
    """50本平均。上場から日が浅い間は、上場日を除いてある分だけの平均"""
    i = np.arange(len(s))
    young = (s.cumsum() - s.iloc[0]) / np.maximum(i, 1)
    return s.rolling(AVG).mean().where(i >= AVG, young.where(i >= 10))


def _bars(x: pd.Series, up, dn, dry_n, ylen: int, n: int):
    """見ている棒（出来高か売買代金）で決めるもの：色・平均・最大の印"""
    av = _avg(x)
    r = x / av.where(av > 0)
    md = x.where(dn, 0.0).rolling(PP).max().shift(1)
    mu = x.where(up, 0.0).rolling(PP).max().shift(1)
    many = r > 1
    k = np.select([up & (md > 0) & (x > md), dn & (mu > 0) & (x > mu), many & up, many & dn, dry_n], list("psudy"), "n")
    has = np.arange(len(x)) >= ylen
    e = has & (x > x.cummax().shift(1)).to_numpy()
    y = has & ~e & (x > x.rolling(ylen).max().shift(1)).to_numpy()
    tg = np.where(e, "E", np.where(y, "Y", ""))
    top = float(x.iloc[-n:].max())
    lv = (av.iloc[-n:] / top * 80).round() if top > 0 else av.iloc[-n:] * np.nan
    a = "".join(" " if not v == v else chr(35 + int(min(90, max(0, v)))) for v in lv).replace("\\", "]")
    last = float(r.iloc[-1])
    return k, a, tg, (round(last, 2) if last == last else None)


def vol_plus(df: pd.DataFrame, tf: str = "d", jp_stock: bool = False, money: bool = True, n: int = 250, closed: bool = True) -> dict:
    """df＝open/high/low/close/volume（古い順）。tf＝d/w/m。jp_stock＝日本株の個別株（日足だけ注意を出す）。
    money＝売買代金も作る（個別株だけ。指数・業種の指数は値段×出来高に意味が無い）。closed＝最後の足が締まっているか"""
    h, lo, c = (df[k].astype(float) for k in ("high", "low", "close"))
    v = df["volume"].astype(float).fillna(0.0)
    L, p, i = len(df), c.shift(1), np.arange(len(df))
    up, dn = c > p, c < p
    av = _avg(v)
    rv = v / av.where(av > 0)
    dry = (v > 0) & (rv <= DRY)
    if not closed:
        dry.iloc[-1] = False   # 締まるまでは「少ない」と決めない
    stuck = np.where(dry & (c >= p * 1.05) & (c >= h), 1, np.where(dry & (c <= p * 0.95) & (c <= lo), -1, 0))
    dry_n = dry & (stuck == 0)
    full = (tf == "d" and jp_stock) & (i >= AVG)
    surge = up & (rv >= SURGE)
    w_up = full & surge & (h > lo) & ~(c >= h - 0.35 * (h - lo))
    warn = w_up | (full & dn & (rv >= SURGE))
    jump = full & surge & ~w_up & (c >= p * 1.10)
    th = v.rolling(20).mean() / v.rolling(120).mean()
    hi, bt = h.rolling(60).max(), lo.rolling(60).min()
    pos = (c - bt) / (hi - bt).where(hi > bt)
    thin = ((tf == "d" and jp_stock) & (i >= 120) & (th <= 0.7) & (pos < 0.75)).to_numpy()
    mk = np.where(jump, 4, np.where(warn, 3, np.where(surge, 1, 0)))
    b0 = max(0, L - n)
    out: dict = {}
    ylen = {"d": 252, "w": 52, "m": 12}[tf]
    series = {"v": v}
    if money:
        series["t"] = (h + lo + c) / 3 * v
    for key, x in series.items():
        k, a, tg, r = _bars(x, up, dn, dry_n, ylen, n)
        ms, prev = [], None   # 近い日（5本以内）が続くときは、新しいほうだけ残す（▼などが付いた日は消さない）
        for j in np.nonzero(tg != "")[0]:
            if prev is not None and j - prev <= 5:
                ms.pop()
            ms.append([int(j), str(tg[j])])
            prev = j if mk[j] == 0 else None
        out[key] = {"k": "".join(k[b0:]), "a": a, "m": [[j - b0, z] for j, z in ms if j >= b0], "r": r}
    out["w"] = [[int(j) - b0, int(mk[j])] for j in np.nonzero(mk)[0] if j >= b0]
    if full[-1]:
        out["s"] = int(4 if jump.iloc[-1] else 3 if warn.iloc[-1] else 2 if dry_n.iloc[-1] else 7 if stuck[-1] > 0 else 6 if stuck[-1] < 0 else 1 if thin[-1] else 0)
    if thin[b0:].any():
        t = np.r_[False, thin[b0:], False].astype(int)
        s, e = np.nonzero(np.diff(t) == 1)[0], np.nonzero(np.diff(t) == -1)[0] - 1
        out["h"] = [[int(x), int(z)] for x, z in zip(s, e)]
        if thin[-1]:
            out["q"] = [round(float(th.iloc[-1]), 2), round(float(pos.iloc[-1]), 2)]
    return out


def vol20(df) -> int | None:
    """20日平均の出来高（検証 research_margin5・6 と同じ：直近20日のうち15日以上あれば平均）"""
    v = df["volume"].astype(float).iloc[-20:].dropna()
    return int(round(v.mean())) if len(v) >= 15 and v.mean() > 0 else None
