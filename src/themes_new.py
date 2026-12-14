"""v135：分野・テーマ(新) の判定。data/theme_dict_jp.json の分野・テーマのキーワードが、各社の有価証券報告書の
「事業の内容」（重み2）・「経営方針・課題」（重み1）に何回出るかで点数を付け、min×2 点以上の会社をそのテーマの銘柄にする。
・英字だけのキーワード（AI・EV など）は、前後が英字でないときだけ数える（別の単語の一部を拾わないように）
・1つのキーワードは5回まで（同じ語の繰り返しで点数が膨らまないように）
・1テーマは点数の高い順に MAXM 社まで。3社未満のテーマは出さない
入力：build/edinet_biz/biz.json（Actions のキャッシュ）、data/universe_jp.csv
出力：data/themes_new_jp.json、research/themes_new_eval.md（テーマごとの社数と上位の会社。見直し用）"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import unicodedata

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAXM = 60


def norm(s: str) -> str:
    return unicodedata.normalize("NFKC", s or "")


def pattern(k: str):
    k = norm(k)
    if re.fullmatch(r"[A-Za-z0-9\-\.]+", k):
        return re.compile(r"(?<![A-Za-z])" + re.escape(k) + r"(?![A-Za-z])")
    return re.compile(re.escape(k))


def main():
    asof = os.environ.get("BIZ_ASOF", "")   # v139：過去の時点の判定（検証用）。出力は build/edinet_biz/themes_{ASOF}.json（サイトには出さない）
    fn = os.path.join(ROOT, "build", "edinet_biz", f"biz_{asof}.json" if asof else "biz.json")
    if not os.path.exists(fn):
        print("biz.json が無い")
        return
    biz = json.load(open(fn, encoding="utf-8"))
    uni = pd.read_csv(os.path.join(ROOT, "data", "universe_jp.csv"), dtype=str)
    name = dict(zip(uni["code"], uni.get("name", uni["code"])))
    D = json.load(open(os.path.join(ROOT, "data", "theme_dict_jp.json"), encoding="utf-8"))["fields"]
    if asof:   # 過去の時点は、いま上場していない会社も入れる（生き残りの偏りを避ける）
        for c, v in biz.items():
            name.setdefault(c, v.get("n") or c)
    T = {c: (norm(v.get("biz")), norm(v.get("pol"))) for c, v in biz.items() if c in name}
    out = {"updated": str(dt.date.today()), "companies": len(T), "fields": {}}
    L = ["# 分野・テーマ(新) の判定結果（見直し用）", "", f"有報の事業の内容を読めた会社：{len(T):,}社（対象 {len(name):,}社）", ""]
    for fld, themes in D.items():
        arr = []
        for th in themes:
            pats = [pattern(k) for k in th["k"]]
            xs = [pattern(k) for k in th.get("x", [])]
            need = 2 * th.get("min", 3)
            sc = []
            for c, (b, p) in T.items():
                if any(x.search(b) for x in xs):
                    continue
                s = sum(2 * min(5, len(q.findall(b))) + min(5, len(q.findall(p))) for q in pats)
                if s >= need:
                    sc.append((s, c))
            sc.sort(reverse=True)
            mem = [{"code": c, "name": name.get(c, c), "s": s} for s, c in sc[:MAXM]]
            L.append(f"- {fld} / {th['t']}：{len(sc)}社" + ("（上限で切る）" if len(sc) > MAXM else "") + "　" + "、".join(f"{m['name']}({m['s']})" for m in mem[:8]))
            if len(mem) >= 3:
                arr.append({"t": th["t"], "members": mem})
        out["fields"][fld] = arr
    if asof:
        json.dump(out, open(os.path.join(ROOT, "build", "edinet_biz", f"themes_{asof}.json"), "w", encoding="utf-8"), ensure_ascii=False)
        print("\n".join(L[:6]))
        return
    json.dump(out, open(os.path.join(ROOT, "data", "themes_new_jp.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    os.makedirs(os.path.join(ROOT, "research"), exist_ok=True)
    open(os.path.join(ROOT, "research", "themes_new_eval.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[:80]))


if __name__ == "__main__":
    main()
