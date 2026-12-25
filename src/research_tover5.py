"""B24 の「極端に少ない」（出来高が50日平均の20%以下）を、値動きで分けて確かめる。日本株。

きっかけ：ストップ安で値が付かず出来高が細った日にも、ふだんの閑散日と同じ注意が出ていた（2026-12-25 の 4588）。
分け方（先に決めた）：張り付き上げ＝+5%以上で高値＝終値、張り付き下げ＝−5%以下で安値＝終値、ほか＝それ以外。一本値（高値＝安値）だけも見る
比べ方：翌日の寄りで買い、同じ日の全銘柄の平均との差（%）。売買代金の20日平均1億円以上
決め方（先に決めた）：20営業日後の差が全期間で誤差の2倍以上マイナスで、2023–26 もマイナスの区分だけ「注意」を残す。それ以外の区分は注意から外し、事実（張り付き）だけを書く
ついでに、出来高の多さに関係なく張り付いた日の翌日以降も並べる
出力：research/tover5_summary.md
"""
import os
import sys

import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import research_tover as T1  # noqa: E402
import research_volume as RV  # noqa: E402


def market(nm, px, floor):
    C, O, H, L, V = (x.astype("float64") for x in RV.frames(px))
    ch = C / C.shift(1) - 1
    dry = V / V.rolling(50, min_periods=30).mean() <= .2
    up, dn, one = (ch >= .05) & (C >= H), (ch <= -.05) & (C <= L), H <= L
    S = [("極端に少ない（ぜんぶ）", dry), ("└ 張り付き上げ", dry & up), ("　└ うち一本値（上げ）", dry & up & one), ("└ 張り付き下げ", dry & dn), ("　└ うち一本値（下げ）", dry & dn & one),
                                                            ("└ ほか（ふだんの閑散）", dry & ~up & ~dn), ("参考：少なくない日の一本値（上げ）", ~dry & up & one), ("参考：少なくない日の一本値（下げ）", ~dry & dn & one)]
    ok = np.array(((C * V).rolling(20, min_periods=14).mean() >= floor) & V.notna() & C.rolling(200, min_periods=150).mean().notna() & C.shift(1).notna() & (C.index.year >= 2008)[:, None])
    t = T1.Test(C, O, ok)
    Lm = []
    for h in (20, 60):
        Lm += [f"## {nm}・{h}営業日後", ""] + [x.replace("| 割合 |", "| 割合 | 件数 |").replace("|---|---|", "|---|---|---|", 1) for x in T1.HD]
        for k, m in S:
            r = t.row(k, m, h).split(" | ")
            Lm.append(" | ".join(r[:2] + [f"{int((m.to_numpy()[ok] & t.y[h][2]).sum()):,}"] + r[2:]))
        Lm.append("")
    return Lm


def main():
    from research_margin4 import dl_all
    u = pd.read_csv(os.path.join(RV.ROOT, "data", "universe_jp.csv"), dtype=str).dropna(subset=["code"]).drop_duplicates("code")
    R = ["# 「極端に少ない」を値動きで分ける（自動生成）", "", (__doc__ or "").split("出力：")[0].strip(), ""] + market("日本株", dl_all(sorted(u["code"] + ".T")), 1e8)
    open(os.path.join(RV.OUT, "tover5_summary.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    print("\n".join(R))


if __name__ == "__main__":
    main()
