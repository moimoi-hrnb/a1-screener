"""v133：大量保有報告書（EDINET）と、その後の値動きの検証（research/lvh_eval.md）。

仮説（ご本人）：
  ・大量保有の報告が出た銘柄は下値が固い（保有者が下値で買い集めていて、そこが支えになる）
  ・保有割合の増加は良い、減少は悪い（保有者が離れて浮動株が増える）
  ・アクティビスト（保有目的に「重要提案行為」等、またはよく知られたアクティビスト）は特にそう

出来事：提出日の翌営業日の終値から（先読みしない）。訂正報告書（360）は除く。
  新規＝直前の割合が無い・0、増加＝保有割合が直前より上、減少＝下（5%未満になったものを含む）
見るもの：20・60・120 営業日後の騰落率（同じ日の全銘柄の中央値との差）、
  下値の固さ＝60日以内に買値から10%以上下げた割合と、60日以内の最大の下げの中央値（全銘柄の同じ日の値と比べる）
期間：全期間、2021–22、2023–24、2025–26（向きが違えば分けて書く）
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from research_cloud import dl  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACT = ["オアシス", "Oasis", "エリオット", "Elliott", "バリューアクト", "ValueAct", "ストラテジックキャピタル", "エフィッシモ", "Effissimo",
       "シティインデックスイレブンス", "南青山不動産", "エスグラントコーポレーション", "ダルトン", "Dalton", "ニッポン・アクティブ・バリュー", "NAVF",
       "3D", "スリーディー", "パリサー", "Palliser", "ファラロン", "Farallon", "サード・ポイント", "Third Point", "キング・ストリート", "King Street",
       "ひびき・パース", "Hibiki", "ブランデス", "Brandes", "インダス", "シルチェスター", "Silchester", "アセット・バリュー", "AVI", "ありあけキャピタル",
       "フィデリティ", "スパークス"]


def is_act(x) -> bool:
    p = str(x.get("purpose", ""))
    if "重要提案" in p:
        return True
    return any(a in x.get("f", "") for a in ACT[:-2])


def main():
    js = json.load(open(os.path.join(ROOT, "data", "lvh_jp.json"), encoding="utf-8"))
    docs = [v for v in js["docs"].values() if v.get("t") == "350" and "r" in v]
    print("docs with ratio", len(docs))
    E = pd.DataFrame(docs)
    E["d"] = pd.to_datetime(E["d"])
    E["p"] = pd.to_numeric(E.get("p"), errors="coerce")
    E["kind"] = np.where(E["p"].isna() | (E["p"] <= 0), "新規", np.where(E["r"] > E["p"], "増加", np.where(E["r"] < E["p"], "減少", "同じ")))
    E["act"] = [is_act(x) for x in docs]
    codes = sorted(E["c"].unique())
    px = dl([f"{c}.T" for c in codes])
    C = pd.DataFrame({t[:-2]: p["close"] for t, p in px.items() if p is not None and len(p)}).sort_index()
    C = C[C.index >= "2021-01-01"]
    idx = C.index
    fw = {h: C.shift(-h) / C - 1 for h in (20, 60, 120)}
    med = {h: fw[h].median(axis=1) for h in fw}
    lows = C[::-1].rolling(60, min_periods=40).min()[::-1].shift(-1) / C - 1   # 次の60日の最安値まで
    dd_med = lows.median(axis=1)
    rows = []
    for _, x in E.iterrows():
        if x["c"] not in C.columns:
            continue
        p = idx.searchsorted(x["d"], side="right")   # 提出日の翌営業日
        if p >= len(idx):
            continue
        dte = idx[p]
        r = {"d": dte, "kind": x["kind"], "act": bool(x["act"])}
        for h in fw:
            v = fw[h].at[dte, x["c"]]
            r[f"x{h}"] = v - med[h].at[dte] if v == v else np.nan
        lo = lows.at[dte, x["c"]]
        r["lo"] = lo
        r["lox"] = lo - dd_med.at[dte] if lo == lo else np.nan
        rows.append(r)
    X = pd.DataFrame(rows)
    per = [("全期間", "2000", "2100"), ("2021–22", "2021", "2023"), ("2023–24", "2023", "2025"), ("2025–26", "2025", "2027")]
    L = ["# 大量保有報告書とその後の値動き（自動生成）", "",
         f"データ：EDINET（金融庁）の大量保有報告書・変更報告書 {len(docs)}件（{E['d'].min().date()}〜{E['d'].max().date()}）。提出日の翌営業日の終値から。",
         "超過＝同じ日の全銘柄（大量保有の対象になった銘柄）の中央値との差（%）。下値＝60日以内の最安値までの下げ（中央値）と、全銘柄の同じ日との差。", ""]

    def tab(sub, title):
        L.extend([f"### {title}", "", "| 区分 | 件数 | 20日後 超過 | 60日後 超過 | 120日後 超過 | 60日以内に−10%以上下げた | 60日の最大の下げ（中央値）・全銘柄との差 |",
                  "|---|---|---|---|---|---|---|"])
        for k in ("新規", "増加", "減少"):
            g = sub[sub["kind"] == k]
            if len(g) < 10:
                continue
            c = lambda col: f"{g[col].mean()*100:+.2f}（中央値 {g[col].median()*100:+.2f}）"  # noqa: E731
            L.append(f"| {k} | {len(g)} | {c('x20')} | {c('x60')} | {c('x120')} | {(g['lo'] <= -0.10).mean()*100:.0f}% | {g['lo'].median()*100:.1f}%（{g['lox'].median()*100:+.1f}） |")
        L.append("")
    for name, a, b in per:
        S = X[(X["d"] >= a) & (X["d"] < b)]
        if not len(S):
            continue
        L.append(f"## {name}")
        tab(S, "すべての提出者")
        tab(S[S["act"]], "アクティビスト（保有目的に重要提案行為等、またはよく知られたアクティビスト）")
    open(os.path.join(ROOT, "research", "lvh_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
