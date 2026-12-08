"""データがそろう時刻の計測（v88）。

引けのあと決まった時刻ごとに、計算に使う元データを取り、その日の足があるか・値が最終値と同じかを記録する。
最終値＝次の寄り付きの前（日本株 7:45・8:45 JST、米国株 22:15・23:15 JST）の値。

取るもの（run.py と同じ取り方）
  ・Yahoo の日足：銘柄（決まった 600 銘柄の見本）と指数・VIX など
  ・TradingView のスクリーナーの今日の値（Yahoo に今日の足がないときの補い）
  ・TradingView の指数の日足（TOPIX・日経225。米国は恐怖指数の元データ）

GitHub の定期実行は遅れるので使わない。1回の実行は最大約5時間半、次の計測時刻まで待ってから測り、
時間が足りなくなったら自分で次の実行を起動して続ける（workflow_dispatch。GITHUB_TOKEN で起動できる唯一の方法）。
記録：research/ready/{mkt}/{取引日}/{引けからの分}.json.gz
"""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run as R  # noqa: E402

ROOT = R.ROOT
OUT = os.path.join(ROOT, "research", "ready")
SEG_LIMIT = 5 * 3600 + 30 * 60          # 1回の実行で使う時間（ジョブの上限は6時間）
OFFS = [5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 75, 90, 105, 120, 150, 180, 240, 300, 420]  # 引けからの分
N_SAMPLE = 600
IDX_YAHOO = {"jp": ["^N225", "^TOPX", "1306.T", "^VIX"], "us": ["^GSPC", "SPY", "^VIX", "IWF", "IWD"]}
IDX_TV = {"jp": ["TSE:TOPIX", "TVC:NI225"], "us": list(__import__("fg").SYMS.values())}


def plan(mkt: str, days: list[str]) -> list[tuple[pd.Timestamp, str, str]]:
    """（計測時刻 UTC, 取引日, ラベル）。ラベル＝引けからの分（m+5 など）か、次の寄りの前の最終値（ref1・ref2）。"""
    cal = R.calendar(mkt)
    sch = cal.schedule(start_date=min(days), end_date=(pd.Timestamp(max(days)) + pd.Timedelta(days=10)).date())
    out = []
    for d in days:
        row = sch[sch.index.normalize() == pd.Timestamp(d)]
        if not len(row):
            continue
        close = row["market_close"].iloc[0]
        nxt = sch[sch.index.normalize() > pd.Timestamp(d)]["market_open"].iloc[0]
        for m in OFFS:
            out.append((close + pd.Timedelta(minutes=m), d, f"m{m:03d}"))
        before = 75 if mkt == "jp" else 75
        out.append((nxt - pd.Timedelta(minutes=before), d, "ref1"))
        out.append((nxt - pd.Timedelta(minutes=15), d, "ref2"))
    return sorted(out)


def sample(mkt: str) -> pd.DataFrame:
    fn = os.path.join(OUT, mkt, "sample.csv")
    if os.path.exists(fn):
        return pd.read_csv(fn, dtype=str)
    uni = R.universe(mkt)
    s = uni.sample(n=min(N_SAMPLE, len(uni)), random_state=7)[["code", "tv"]].astype(str)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    s.to_csv(fn, index=False)
    return s


def bar_of(df: pd.DataFrame | None, d: str):
    if df is None or not len(df):
        return None, None
    df = df.dropna(how="all")
    last = str(df.index[-1].date()) if len(df) else None
    row = df[df.index.normalize() == pd.Timestamp(d)]
    if not len(row):
        return last, None
    r = row.iloc[-1]
    v = [r.get("Open"), r.get("High"), r.get("Low"), r.get("Close"), r.get("Volume")]
    v = [None if (x is None or (isinstance(x, float) and np.isnan(x))) else float(x) for x in v]
    return last, v


def yahoo(tickers: list[str], d: str) -> dict:
    out = {}
    for i in range(0, len(tickers), 200):
        chunk = tickers[i:i + 200]
        for _ in range(3):
            try:
                raw = yf.download(chunk, period="5d", interval="1d", auto_adjust=False, actions=False,
                                  group_by="ticker", threads=True, progress=False)
                break
            except Exception as e:  # noqa: BLE001
                print("yahoo retry", e, file=sys.stderr)
                time.sleep(5)
        else:
            continue
        for t in chunk:
            try:
                df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                df = None
            out[t] = bar_of(df, d)
    return out


def tv_hist(syms: list[str], d: str) -> dict:
    import tvhist
    out = {}
    for s in syms:
        try:
            df = tvhist.history(s, 5).rename(columns=str.title)
            out[s] = bar_of(df, d)
        except Exception as e:  # noqa: BLE001
            out[s] = (None, None)
            print("tvhist failed", s, e, file=sys.stderr)
    return out


def snap(mkt: str, d: str, label: str, s: pd.DataFrame) -> None:
    t0 = time.time()
    ys = [R.yahoo_ticker(mkt, c) for c in s["code"]] + IDX_YAHOO[mkt]
    rec = {"mkt": mkt, "day": d, "label": label, "ts": pd.Timestamp.now(tz="UTC").isoformat(),
           "yahoo": yahoo(ys, d),
           "tv_scan": {k: list(v) for k, v in R.scanner_bars("japan" if mkt == "jp" else "america", list(s["tv"])).items()},
           "tv_hist": tv_hist(IDX_TV[mkt], d)}
    rec["sec"] = round(time.time() - t0, 1)
    fn = os.path.join(OUT, mkt, d, f"{label}.json.gz")
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    with gzip.open(fn, "wt", encoding="utf-8") as f:
        json.dump(rec, f)
    have = sum(1 for k, v in rec["yahoo"].items() if v[1] is not None)
    print(f"{mkt} {d} {label} at {rec['ts']}: yahoo {have}/{len(ys)} tv_scan {len(rec['tv_scan'])} ({rec['sec']}s)", flush=True)
    commit(f"research: データのそろい方 {mkt} {d} {label}")


def commit(msg: str) -> None:
    # 計測の記録だけを送る。計測中にできた一時ファイル（data/ のキャッシュなど）は捨てて、ほかの更新とぶつからないようにする
    subprocess.run(["git", "rebase", "--abort"], cwd=ROOT, capture_output=True)
    subprocess.run(["git", "add", OUT], cwd=ROOT, check=False)
    subprocess.run(["git", "commit", "-q", "-m", msg], cwd=ROOT, check=False)
    subprocess.run(["git", "reset", "-q", "--hard"], cwd=ROOT, check=False)
    subprocess.run(["git", "clean", "-fdq", "data"], cwd=ROOT, check=False)
    for _ in range(3):
        if subprocess.run(["git", "pull", "-q", "--rebase", "-X", "theirs"], cwd=ROOT).returncode == 0 and \
                subprocess.run(["git", "push", "-q"], cwd=ROOT).returncode == 0:
            return
        time.sleep(5)


def dispatch(mkt: str, days: str) -> None:
    r = subprocess.run(["gh", "workflow", "run", "ready_probe.yml", "-f", f"mkt={mkt}", "-f", f"days={days}"],
                       cwd=ROOT, capture_output=True, text=True)
    print("dispatch next:", r.returncode, r.stdout.strip(), r.stderr.strip(), flush=True)


def main(mkt: str, days_s: str) -> None:
    days = [x.strip() for x in days_s.split(",") if x.strip()]
    start = time.time()
    s = sample(mkt)
    todo = [p for p in plan(mkt, days)
            if not os.path.exists(os.path.join(OUT, mkt, p[1], f"{p[2]}.json.gz"))]
    while todo:
        now = pd.Timestamp.now(tz="UTC")
        todo = [p for p in todo if p[0] >= now - pd.Timedelta(minutes=8)]   # 過ぎてしまった時刻は飛ばす
        if not todo:
            break
        t, d, label = todo[0]
        left = SEG_LIMIT - (time.time() - start)
        wait = (t - now).total_seconds()
        if wait > left:
            # この実行では間に合わない：次の実行が間に合うところまで待ってから、次を起動して終わる
            pause = max(0.0, min(left, wait - (SEG_LIMIT - 600)))
            print(f"next {label} {d} at {t}; sleep {pause/60:.0f} min then hand over", flush=True)
            time.sleep(pause)
            dispatch(mkt, days_s)
            return
        if wait > 0:
            time.sleep(wait)
        try:
            snap(mkt, d, label, s)
        except Exception as e:  # noqa: BLE001
            print("snap failed", label, e, file=sys.stderr)
        todo = todo[1:]
    print("plan finished", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
