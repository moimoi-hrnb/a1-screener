"""判定のメモのサインの選び方（src/research_signs.py）のテスト。作り物の数字だけを使う。"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
import research_signs as S  # noqa: E402


# ───────── 差と誤差 ─────────
def test_error_counts_that_both_sides_move_together():
    # 40か月、毎月「あり」1回と「なし」1回。月の平均との差なので、あり=+a なら なし=−a
    a = np.tile([3.0, 1.0], 20)
    y = pd.Series(np.column_stack([a, -a]).ravel())
    m = pd.Series([True, False] * 40)
    month = pd.Series(np.repeat(np.arange(40), 2))
    r = S.cdiff(y, m, month)
    # 月ごとの差は 6 と 2 が半分ずつ。平均 4、ばらつき 2 → 誤差 2÷√40 = 0.316
    # （あり・なしを別々に足す以前の式だと 0.22 になる）
    assert (r["m"], r["se"], r["n"]) == (4.0, 0.32, 40)


def test_random_marks_rarely_look_real():
    # 効果の無い印を200通り。誤差が正しければ |差÷誤差| > 2.5 は約1.2%（月の数が限られるので少し増える）
    rng = np.random.default_rng(1)
    month = pd.Series(np.repeat(np.arange(120), 20))
    hits = 0
    for _ in range(200):
        y = pd.Series(rng.normal(0, 10, len(month)))
        y -= y.groupby(month).transform("mean")
        r = S.cdiff(y, pd.Series(rng.random(len(month)) < 0.4), month)
        hits += abs(r["m"] / r["se"]) > 2.5
    assert hits <= 8


def test_too_few_marks_give_no_answer():
    y, month = pd.Series(np.arange(100.0)), pd.Series(np.arange(100) // 10)
    assert S.cdiff(y, pd.Series(np.arange(100) < 29), month) is None


# ───────── 選び方 ─────────
@pytest.fixture(scope="module")
def picked():
    """2008〜26年、毎月60回の合図。効果があるのは ★（+4%）と 25日線+20%以上（−4%）だけ。
    「20日で+30%以上」は、25日線+20%以上と85%重なるだけで、それ自体に効果は無い"""
    rng = np.random.default_rng(3)
    mon = [f"{y}-{m:02d}" for y in range(2008, 2027) for m in range(1, 13)]
    n = len(mon) * 60
    star, far = rng.random(n) < 0.2, rng.random(n) < 0.2
    hot = np.where(rng.random(n) < 0.85, far, rng.random(n) < 0.2)
    df = pd.DataFrame({
        "date": np.repeat([f"{x}-10" for x in mon], 60), "mon": np.repeat(mon, 60), "star": star.astype(int),
        "d25": np.where(far, 25.0, 12.0), "r20": np.where(hot, 35.0, 15.0), "att": -1.0,
        "rs": 90.0, "vol": 1.5, "up": 4.0, "adr": 5.0, "atrx": 5.0, "wst": 1, "mpA": 5, "h52": 0.9, "tmpl": 1.0, "u200": 1.0, "tv": 5.0})
    df["ret"] = 0.04 * star - 0.04 * far + rng.normal(0.02, 0.10, n)
    df["yd"] = df["ret"] - df.groupby("mon")["ret"].transform("mean")
    out, lines = S.evaluate(df)
    return {o["k"]: o for o in out}, "\n".join(lines)


def test_real_signs_are_kept_with_the_right_direction(picked):
    out, _ = picked
    assert {k: o["sign"] for k, o in out.items() if o["sign"]} == {"star": 1, "d25h": -1}


def test_overlapping_sign_is_dropped(picked):
    o = picked[0]["r20h"]
    assert o["all"]["m"] / o["all"]["se"] < -2.5        # 単独では、はっきり差がある
    assert o["sign"] == 0 and "重なり" in o["why"]
    assert o["recent"] == 0                             # 全期間で差があるのに「2020年以降だけ」と書かない


def test_site_fields_and_report(picked):
    out, text = picked
    for o in out.values():
        assert {"k", "name", "rule", "sign", "recent", "why", "note", "share", "per", "all"} <= set(o)
        assert len(o["per"]) == 4
    # 2008–19 だけで選んでも同じものが残り、2020–26 でも同じ向き
    late = text.split("## 別の期間での確かめ")[1].split("## 採用したもの")[0]
    assert "| ★あり | 通った | 良い |" in late and "| 25日線から離れすぎ（+20%以上） | 通った | 悪い |" in late
    assert "| 20日で+30%以上 | 通らない | 悪い |" in late and "逆" not in late.split("|---|")[-1]
