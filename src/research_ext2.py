"""検証の確かめ：research_ext.py で効いて見えた「見送り」を、10銘柄・20銘柄、抜き方（乱数）を変えて確かめる。
research/ext_trades.json（合図ごとの成績と特徴）を使う。結果は research/ext2_port.md。"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_avwap as RA  # noqa: E402
from research_cloud import dl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research")

VARIANTS = [
    ("今のまま", None, None),
    ("見送り：VCS 直近10日が40未満", lambda r: (r["vcs10"] or 0) < 40, None),
    ("見送り：VCS 直近10日が30未満", lambda r: (r["vcs10"] or 0) < 30, None),
    ("見送り：VCS 直近10日が50未満", lambda r: (r["vcs10"] or 0) < 50, None),
    ("見送り：VCS 合図の日が60以上", lambda r: (r["vcs"] or 0) >= 60, None),
    ("見送り：乖離率25日 15%以上", lambda r: (r["d25"] or 0) >= 15, None),
    ("見送り：乖離率25日 12%以上", lambda r: (r["d25"] or 0) >= 12, None),
    ("見送り：乖離率25日 18%以上", lambda r: (r["d25"] or 0) >= 18, None),
    ("見送り：乖離率21日 15%以上", lambda r: (r["d21"] or 0) >= 15, None),
    ("見送り：VCS10<40 か 乖離率25日 15%以上", lambda r: (r["vcs10"] or 0) < 40 or (r["d25"] or 0) >= 15, None),
    ("見送り：騰落レシオ25日 130以上", lambda r: (r["adr25"] or 0) >= 130, None),
    ("見送り：高値期日を過ぎて90日以内", lambda r: r["kd"] is not None and -90 <= r["kd"] < 0, None),
]


def main():
    res = json.load(open(os.path.join(OUT, "ext_trades.json")))
    closes = {}
    for mkt, rows in res.items():
        tick = sorted({r["tic"] for r in rows})
        P = dl(tick)
        for t, d in P.items():
            closes[(mkt, t)] = d["close"]
        print(mkt, len(tick), len(P), flush=True)
    L = ["# 見送りの形の確かめ（10銘柄・20銘柄、抜き方を2通り）（自動生成）", ""]
    for slots in (10, 20):
        for seed in (11, 29):
            shim = types.SimpleNamespace(**{k: getattr(np, k) for k in dir(np) if not k.startswith("__")})
            shim.random = types.SimpleNamespace(default_rng=lambda s, _seed=seed: np.random.default_rng(_seed))
            RA.np = shim
            RA.VARIANTS = VARIANTS
            tmp = tempfile.mkdtemp()
            RA.OUT = tmp
            RA.portfolio(res, closes, runs=40, slots=slots)
            s = open(os.path.join(tmp, "avwap_port.md"), encoding="utf-8").read()
            s = s.split("\n", 2)[2] if s.startswith("#") else s
            L += [f"## {slots}銘柄・抜き方 {seed}", s, ""]
            shutil.rmtree(tmp, ignore_errors=True)
    with open(os.path.join(OUT, "ext2_port.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
