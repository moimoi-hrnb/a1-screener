"""日本株の全銘柄の5分足を毎週ためる（検証用。サイトの表示には使わない）。
Yahoo の5分足は約60日で取れなくなるので、終わった週ごとに1ファイル（m5_年-W週.parquet）を build/bars5m に作る。
使い方：python src/research_bars5m.py <すでにある週の一覧>。無い週だけを書く（取りこぼした週は次の回に埋まる）。
注意：寄付と引けの一括約定は抜けることが多い（寄付値・終値は日足を使う）。株価は取った時点の分割調整なので、週をまたぐときは src/splits.py で直す。"""
from __future__ import annotations

import datetime as dt
import os
import sys
import time

import pandas as pd
import yfinance as yf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "build", "bars5m")
MIN_CODES = 3000   # 1日にこれより少ない銘柄しか取れていない週は書かない（次の回に取り直す）


def week(d) -> str:
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def get(codes, kw):
    out, left = [], list(codes)
    for r in range(3):
        miss = []
        for i in range(0, len(left), 40):
            ch = [c + ".T" for c in left[i:i + 40]]
            try:
                raw = yf.download(ch, interval="5m", **kw, auto_adjust=False, actions=False,
                                  group_by="ticker", threads=True, progress=False)
            except Exception as e:  # noqa: BLE001
                print("retry", e, file=sys.stderr)
                raw = None
                time.sleep(20)
            have = set() if raw is None or raw.empty else set(raw.columns.get_level_values(0))
            for t in ch:
                d = raw[t].dropna(subset=["Close"]) if t in have else None
                if d is None or d.empty:
                    miss.append(t[:-2])
                    continue
                d = d[["Open", "High", "Low", "Close", "Volume"]].astype("float32")
                d.index = d.index.tz_convert("Asia/Tokyo").tz_localize(None)
                d.index.name = "t"
                d = d.reset_index()
                d.insert(0, "code", t[:-2])
                out.append(d)
            time.sleep(1)
        print("round", r, "codes", len(left), "missing", len(miss), flush=True)
        left = miss
        if not left:
            break
        time.sleep(45)
    return pd.concat(out).drop_duplicates(["code", "t"]) if out else None


def main():
    have = set(sys.argv[1].split()) if len(sys.argv) > 1 else set()
    today = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=9)).date()
    this = today - dt.timedelta(days=today.weekday())          # 今週の月曜
    first = this if today.weekday() < 5 else this + dt.timedelta(days=7)   # 土日は今週も終わった週に入れる
    weeks = [first - dt.timedelta(days=7 * k) for k in range(13, 0, -1)]   # 終わった週の月曜
    need = [m for m in weeks if week(m) not in have]
    print("have", sorted(have), "need", [week(m) for m in need])
    if not need:
        return
    codes = pd.read_csv(os.path.join(ROOT, "data", "jpx_list.csv"), dtype=str)["code"].dropna().unique().tolist()
    # 開始日を指定できるのは直近60暦日まで。それより前は period=60d（60営業日）で取る
    old = (today - need[0]).days > 50
    d = get(sorted(codes), {"period": "60d"} if old else {"start": str(need[0])})
    if d is None:
        sys.exit("取れなかった")
    os.makedirs(OUT, exist_ok=True)
    day = d["t"].dt.date
    for m in need:
        if old and m < day.min():
            print(week(m), "取れる期間の外（週の途中からしか無いので書かない）")
            continue
        x = d[(day >= m) & (day < m + dt.timedelta(days=7))]
        if x.empty:
            print(week(m), "データなし（休場または取得できる期間の外）")
            continue
        n = x.groupby(x["t"].dt.date)["code"].nunique()
        if n.min() < MIN_CODES:
            print(week(m), "銘柄が足りないので書かない", n.to_dict())
            continue
        x = x.sort_values(["code", "t"]).assign(code=lambda q: q["code"].astype("category"))
        x.to_parquet(os.path.join(OUT, f"m5_{week(m)}.parquet"), index=False, compression="zstd")
        print(week(m), len(x), "本", {str(k): int(v) for k, v in n.items()})


if __name__ == "__main__":
    main()
