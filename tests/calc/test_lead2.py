"""先導株の検証（src/research_lead2.py）の、差と誤差のテスト。作り物の数字だけを使う。"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
import research_lead2 as L  # noqa: E402


def test_error_counts_that_both_sides_move_together():
    # 40か月、毎月「先導株」1回と「それ以外」2回。月の平均との差なので、先導株=+2a なら それ以外=−a ずつ
    a = np.tile([3.0, 1.0], 20)
    y = pd.Series(np.column_stack([2 * a, -a, -a]).ravel())
    m = pd.Series([True, False, False] * 40)
    month = pd.Series(np.repeat(np.arange(40), 3))
    # 月ごとの差は 9 と 3 が半分ずつ。平均 6、ばらつき 3 → 誤差 3÷√40 = 0.47（以前の式だと 0.35）
    assert L.cdiff(y, m, month) == (6.0, 0.47, 40, 80)


def test_too_few_signals_give_no_answer():
    y, month = pd.Series(np.arange(100.0)), pd.Series(np.arange(100) // 10)
    assert L.cdiff(y, pd.Series(np.arange(100) < 29), month) is None
