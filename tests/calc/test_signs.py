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
def signals(seed=3, star_effect=0.04, far_effect=-0.04):
    """2008〜26年、毎月60回の合図。効果があるのは ★ と 25日線+20%以上だけ。
    「20日で+30%以上」は、25日線+20%以上と85%重なるだけで、それ自体に効果は無い"""
    rng = np.random.default_rng(seed)
    mon = [f"{y}-{m:02d}" for y in range(2008, 2027) for m in range(1, 13)]
    n = len(mon) * 60
    star, far = rng.random(n) < 0.2, rng.random(n) < 0.2
    hot = np.where(rng.random(n) < 0.85, far, rng.random(n) < 0.2)
    df = pd.DataFrame({
        "date": np.repeat([f"{x}-10" for x in mon], 60), "mon": np.repeat(mon, 60), "star": star.astype(int),
        "d25": np.where(far, 25.0, 12.0), "r20": np.where(hot, 35.0, 15.0), "att": -1.0,
        "rs": 90.0, "vol": 1.5, "up": 4.0, "adr": 5.0, "atrx": 5.0, "wst": 1, "mpA": 5, "h52": 0.9, "tmpl": 1.0, "u200": 1.0, "tv": 5.0})
    df["ret"] = star_effect * star + far_effect * far + rng.normal(0.02, 0.10, n)
    df["yd"] = df["ret"] - df.groupby("mon")["ret"].transform("mean")
    return df


@pytest.fixture(scope="module")
def picked():
    out, lines = S.evaluate(signals())
    return {o["k"]: o for o in out}, "\n".join(lines)


def test_real_signs_are_kept_with_the_right_direction(picked):
    out, _ = picked
    assert {k: o["sign"] for k, o in out.items() if o["sign"]} == {"star": 1, "d25h": -1}


def test_overlapping_sign_is_dropped(picked):
    o = picked[0]["r20h"]
    assert o["all"]["m"] / o["all"]["se"] < -2.5        # 単独では、はっきり差がある
    assert o["sign"] == 0 and "重なり" in o["why"]
    assert o["recent"] == 0                             # 全期間で差があるのに「2020年以降だけ」と書かない


@pytest.mark.parametrize("seed,low,high,sign", [(5, 2.2, 2.5, 0), (64, 2.5, 2.8, 1)])
def test_threshold_is_two_and_a_half_errors(seed, low, high, sign):
    """差が誤差の2.4倍では採用しない、2.6倍なら採用する。どちらも全期間で同じ向きなので、分けるのは 2.5 の基準だけ"""
    o = {x["k"]: x for x in S.select(signals(seed, 0.0062, 0.0), S.PERS, S.ALLP, 3)}["star"]
    assert low < o["all"]["m"] / o["all"]["se"] < high and all(p["m"] > 0 for p in o["per"])
    assert o["sign"] == sign


def test_site_fields_and_report(picked):
    out, text = picked
    for o in out.values():
        assert {"k", "name", "rule", "sign", "recent", "why", "note", "share", "per", "all"} <= set(o)
        assert len(o["per"]) == 4
    # 2008–19 だけで選んでも同じものが残り、2020–26 でも同じ向き
    late = text.split("## 別の期間での確かめ")[1].split("## 採用したもの")[0]
    assert "| ★あり | 通った | 良い |" in late and "| 25日線から離れすぎ（+20%以上） | 通った | 悪い |" in late
    assert "| 20日で+30%以上 | 通らない | 悪い |" in late and "逆" not in late.split("|---|")[-1]


# ───────── 候補 ─────────
def test_trading_value_is_not_a_candidate(picked):
    """売買代金10億円以上は A1 の合図の条件。「10億円以上」「1億円未満」は必ず100%と0%になり、比べられない"""
    out, text = picked
    assert not {"tv10", "tv1"} & set(out) and "tv" not in S.NEED.values()
    assert "売買代金 10億円以上" not in text and "売買代金 1億円未満" not in text
    assert set(S.NEED) <= {c[0] for c in S.CANDS}


def test_all_or_nothing_candidates_do_not_change_the_rest(picked, monkeypatch):
    """外した2つ（必ず100%・0%）を戻しても、ほかの候補の結果は1つも変わらない"""
    monkeypatch.setattr(S, "CANDS", S.CANDS + [("all1", "全部", "", lambda d: d["rs"] > 0), ("all0", "なし", "", lambda d: d["rs"] < 0)])
    out = {o["k"]: o for o in S.evaluate(signals())[0]}
    assert [out.pop(k)["all"] for k in ("all1", "all0")] == [None, None]
    assert out == picked[0]
