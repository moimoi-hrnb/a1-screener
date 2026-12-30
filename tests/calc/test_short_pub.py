"""空売り残高の足し方（作り物の報告）"""
import market  # noqa: F401
import short_pub as S


def r(calc, code, who, v):
    return [None, calc, code, "社名", "NAME", who, "住所", "", "", "", v, 1000]


def test_total_uses_last_report_and_drops_small():
    D = {"2026-01-05": [["見出し"], r("2025-12-29", "7203", "A", .01), r("2025-12-29", "7203", "B", .032)],
         "2026-01-06": [r("2025-12-30", "7203", "A", .006), r("2025-12-30", "285A", "A", .0049)],
         "2026-01-07": [r("2026-01-05", "7203", "B", .0045)]}
    assert S.total(D, 0)["7203"] == [4.2, 2]
    assert [round(x, 2) for x in S.total(D, 1)["7203"]] == [3.8, 2]
    assert [round(x, 2) for x in S.total(D, 2)["7203"]] == [.6, 1]
    assert "285A" not in S.total(D, 2)
    o = S.make(D)
    assert o["d"] == "2026-01-07" and o["s"] == {"7203": [.6, 1, None]}


def test_old_reports_expire():
    D = {f"d{i:04d}": [] for i in range(251)}
    D["d0000"] = [r("2025-01-01", "1301", "A", .05)]
    assert S.total(D, 249)["1301"][0] == 5 and "1301" not in S.total(D, 250)
