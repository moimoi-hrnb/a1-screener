"""日本株の株式分割・併合の一覧（docs/data/jp_splits.json）。

信用残は申込日の株数のまま、Yahoo の過去の出来高・株価は分割後の値に直されている。両方を比べるときは、信用残を今の株数に直す（分割の比率をかける）。
直さないと、あとで分割した銘柄（たいてい上がった銘柄）の信用残が実際より軽く見える（research/purpose_split.md）。
使う所：信用の検証（research_margin3〜6 の load_adj）と、サイトのチャート・判定（docs/index.html の spF）。
  python src/splits.py         直近1か月の分割を足す（毎日）
  python src/splits.py --full  2016年6月から取り直す（毎月・初回）
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FN = os.path.join(ROOT, "docs", "data", "jp_splits.json")


def read() -> dict:
    try:
        return json.load(open(FN, encoding="utf-8"))["s"]
    except (OSError, ValueError, KeyError):
        return {}


def merge(old: dict, new: dict, got: set | None = None) -> dict:
    """old に new を足す。got（全期間を取り直せた銘柄）は new で置きかえる。同じ日は新しい方"""
    out = {c: dict(map(tuple, v)) for c, v in old.items() if got is None or c not in got}
    for c, v in new.items():
        out.setdefault(c, {}).update(dict(map(tuple, v)))
    return {c: sorted([d, r] for d, r in v.items()) for c, v in sorted(out.items()) if v}


def fetch(codes: list[str], full: bool):
    import yfinance as yf
    new, got = {}, set()
    for _ in range(3 if full else 2):
        todo = [c for c in codes if c not in got]
        for i in range(0, len(todo), 80):
            ch = todo[i:i + 80]
            kw = {"start": "2016-06-01"} if full else {"period": "1mo"}
            try:
                raw = yf.download([f"{c}.T" for c in ch], interval="1d", auto_adjust=False, actions=True, group_by="ticker", threads=True, progress=False, **kw)
            except Exception as e:  # noqa: BLE001
                print("splits", e, file=sys.stderr)
                continue
            for c in ch:
                try:
                    q = raw[f"{c}.T"]
                    if not q["Close"].notna().any():
                        continue
                    s = q["Stock Splits"].dropna()
                except KeyError:
                    continue
                got.add(c)
                s = s[(s > 0) & (s != 1)]
                if len(s):
                    new[c] = [[str(pd.Timestamp(d).date()), round(float(r), 6)] for d, r in s.items()]
            time.sleep(1)
    return new, got


def factor(index, codes, sp: dict | None = None) -> pd.DataFrame:
    """申込日 × 銘柄 の倍率。その日の株数を、今の株数に直すためにかける（その日より後の分割の比率の積）"""
    sp = read() if sp is None else sp
    idx = pd.DatetimeIndex(index)
    F = pd.DataFrame(1.0, index=idx, columns=list(codes))
    for c in F.columns:
        for d, r in sp.get(str(c), []):
            F.loc[idx < pd.Timestamp(d), c] *= r
    return F


def main() -> None:
    codes = list(pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)["code"])
    old = read()
    full = "--full" in sys.argv or not old
    new, got = fetch(codes, full)
    if len(got) < len(codes) * 0.5:
        print("splits：取れた銘柄が少ないので書き換えない", len(got), len(codes))
        return
    s = merge(old, new, got if full else None)
    if s != old:
        json.dump({"s": s}, open(FN, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("splits", "full" if full else "1mo", "got", len(got), "new", len(new), "codes with split", len(s), "events", int(np.sum([len(v) for v in s.values()])))


if __name__ == "__main__":
    main()
