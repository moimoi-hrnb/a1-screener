"""JPX の無料の公開データ（src/jpx_free.py）"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import jpx_free as F  # noqa: E402


def test_ratio_text():
    t = "業種 空売り\n水産・農林業 1,350 45.9% 1,506 51.2% 84 2.8% 2,940\n合計だけの行 100\n鉱業 12,932 65.7% 6,112 31.0% 654 3.3% 19,697"
    assert F.ratio_text(t) == {"水産・農林業": [1350, 1506, 84, 2940], "鉱業": [12932, 6112, 654, 19697]}


def test_iso():
    assert F.iso("261230") == "2026-12-30" and F.iso("20261230") == "2026-12-30"
