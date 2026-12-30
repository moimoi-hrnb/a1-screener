"""v146：時計（GitHub の定時実行の代わり）。

GitHub の定時実行（schedule）は混むと何時間も遅れたり飛ばされたりする（2026-12-15：米国株の更新 7:37 JST の回が 12:28 に、
場中の値段の10分おき・毎時の回は一度も動かなかった）。手動の起動（workflow_dispatch）はすぐ動くので、
このスクリプトが1回の実行（最長5時間45分）の中で時刻まで待って各ワークフローを起動し、最後に自分をもう一度起動してつなぐ。
もとの schedule は予備として残す（同じものが2回動いても、update は need_update で必要な市場だけ計算し、ほかも上書きで同じ結果）。

使い方：python src/clock.py [--since 秒（UNIX 時刻）] [--dry]
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

UTC = dt.timezone.utc
NY = ZoneInfo("America/New_York")
REPO = os.environ.get("GITHUB_REPOSITORY", "moimoi-hrnb/a1-screener")
REF = os.environ.get("CLOCK_REF", "main")
RUN_MIN = 345          # 1回の実行の長さ（GitHub の上限は6時間）
LOOKBACK = 180         # つなぎ目で取りこぼさないよう、--since が無いときは3分前から


def events_for(day: dt.date):
    """その UTC の日に起動するもの：[(時刻, ワークフロー, 入力)]"""
    wd = day.weekday()   # 月=0
    ev = []

    def at(h, m, wf, inp=None, days=range(7)):
        if wd in days:
            ev.append((dt.datetime(day.year, day.month, day.day, h, m, tzinfo=UTC), wf, inp or {}))

    MF, SUTH = range(0, 5), (6, 0, 1, 2, 3)
    # 場中の値段（日本株 9:00〜15:30 JST）：2回に分けて（1回の上限が約5時間45分のため）
    at(23, 55, "live.yml", {"mkt": "jp"}, SUTH)
    at(3, 0, "live.yml", {"mkt": "jp"}, MF)
    # 米国株（9:30〜16:00 ニューヨーク時間。夏時間に合わせる）
    for hh, mm in ((9, 25), (12, 55)):
        t = dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=NY).astimezone(UTC)
        if t.date() == day and t.weekday() in MF:
            ev.append((t, "live.yml", {"mkt": "us"}))
    # 米国株の時間外（プレ 4:00〜9:30、アフター 16:00〜20:00 ニューヨーク時間。v186）
    for hh, mm in ((4, 5), (16, 5)):
        t = dt.datetime(day.year, day.month, day.day, hh, mm, tzinfo=NY).astimezone(UTC)
        if t.date() == day and t.astimezone(NY).weekday() in MF:
            ev.append((t, "live_ext.yml", {}))
    # 毎日の更新（update.yml の schedule と同じ時刻。auto＝必要な市場だけ）
    for h, m in ((7, 7), (8, 53), (10, 37), (13, 41), (22, 37), (23, 7), (23, 53), (4, 7)):
        at(h, m, "update.yml", {"market": "auto"})
    at(7, 12, "themes.yml", None, MF)
    at(22, 4, "themes.yml", None, MF)
    at(8, 17, "margin.yml", None, MF)
    at(23, 43, "margin.yml", None, SUTH)
    at(9, 23, "edinet.yml")
    at(12, 31, "finra_si.yml")   # 米国株の空売り残高（FINRA、月2回の決済日の約1週間後に出る）
    # 毎月・毎週の検証（schedule は飛ばされやすいので時計からも起動）
    if day.day == 1:   # 毎月2日の JST 朝（UTC では1日）
        at(17, 11, "research_rank.yml")
        at(20, 41, "research_grade.yml")
        at(20, 41, "research_md2s.yml")
        at(21, 11, "research_lead2.yml")
        at(21, 41, "research_margin3.yml")
        at(22, 11, "research_margin4.yml")
        at(22, 41, "research_signs.yml")
        at(23, 41, "research_map.yml")
    at(2, 7, "research_lvh.yml", None, (6,))   # 日曜 11:07 JST
    at(23, 47, "research_bars5m.yml", None, (4,))   # 土曜 8:47 JST：全銘柄の5分足をためる
    return ev


def upcoming(t0: dt.datetime, t1: dt.datetime):
    out = []
    d = t0.date() - dt.timedelta(days=1)
    while d <= t1.date():
        out += [e for e in events_for(d) if t0 < e[0] <= t1]
        d += dt.timedelta(days=1)
    return sorted(out, key=lambda e: e[0])


def dispatch(wf, inp, dry=False):
    cmd = ["gh", "api", "-X", "POST", f"repos/{REPO}/actions/workflows/{wf}/dispatches", "-f", f"ref={REF}"]
    for k, v in inp.items():
        cmd += ["-f", f"inputs[{k}]={v}"]
    print(dt.datetime.now(UTC).strftime("%F %T"), "dispatch", wf, inp, flush=True)
    if dry:
        return True
    for i in range(4):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            return True
        print("  failed:", r.stderr.strip()[:200], flush=True)
        time.sleep(15 * (i + 1))
    return False


def main():
    dry = "--dry" in sys.argv
    now = dt.datetime.now(UTC)
    since = now - dt.timedelta(seconds=LOOKBACK)
    if "--since" in sys.argv:
        try:
            since = max(dt.datetime.fromtimestamp(int(sys.argv[sys.argv.index("--since") + 1]), UTC), now - dt.timedelta(minutes=30))
        except (ValueError, IndexError):
            pass
    end = now + dt.timedelta(minutes=RUN_MIN)
    todo = upcoming(since, end)
    print("clock", now.strftime("%F %T"), "until", end.strftime("%F %T"), "events", len(todo), flush=True)
    for t, wf, inp in todo:
        wait = (t - dt.datetime.now(UTC)).total_seconds()
        if wait > 0 and not dry:
            time.sleep(wait)
        dispatch(wf, inp, dry)
    if not dry:
        wait = (end - dt.datetime.now(UTC)).total_seconds()
        if wait > 0:
            time.sleep(wait)
    # 次の時計を起動して終わる（終わりの時刻を渡し、つなぎ目の分を次の回が受け持つ）
    dispatch("clock.yml", {"since": str(int(end.timestamp()))}, dry)


if __name__ == "__main__":
    main()
