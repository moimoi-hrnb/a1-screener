"""無料の公開データ（src/jpx_free.py・margin_fetch.py・Yahoo）が J-Quants と同じ数字かを、契約のあるうちに照らし合わせる。
出すのは一致した割合だけ（数字そのものは出さない）→ research/jq_match.md"""
import csv
import glob
import gzip
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Q = os.path.join(ROOT, "build", "jqall")
F = os.path.join(ROOT, "build", "jpxfree")


def rows(ep, since="2025-12"):
    k = since.replace("-", "")
    for f in sorted(glob.glob(os.path.join(Q, ep.strip("/"), "**", "*.csv.gz"), recursive=True)):
        s = "".join(x for x in os.path.basename(f) if x.isdigit())[-8:]
        if ep == "/indices/bars/daily" and "/topix/" in f:
            continue
        s = os.path.basename(f).split("_")[-1].split(".")[0]
        if s.isdigit() and s[:6] < k:
            continue
        with gzip.open(f, "rt", encoding="utf-8-sig", newline="") as z:
            yield from csv.DictReader(z)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def main():
    out = ["# 無料の公開データと J-Quants の照らし合わせ", "", "契約のあるうちに、同じ日・同じ銘柄の数字が一致するかを確かめたもの。割合だけを載せる。", "", "| データ | 比べた数 | 一致した割合 |", "|---|---|---|"]
    L = lambda n: json.load(gzip.open(os.path.join(F, n + ".json.gz"), "rt", encoding="utf-8"))  # noqa: E731
    # 業種別の空売り：日ごとの、実注文・規制あり・規制なしの組（J-Quants は円、JPX は百万円）
    fr, n, ok = L("short_ratio"), 0, 0
    jq = {}
    seen = set()
    for r in rows("/markets/short-ratio"):
        k = (r["Date"], r.get("S33"))
        if k in seen:
            continue
        seen.add(k)
        v = [num(x) for c, x in r.items() if c not in ("Date", "S33")]
        jq.setdefault(r["Date"], []).append(v)
    for d, s in fr.items():
        if d not in jq:
            continue
        for nm, v in s.items():
            n += 1
            ok += any(len(q) >= 3 and None not in q[:3] and all(abs(a / 1e6 - b) <= 1.01 for a, b in zip(q[:3], v[:3])) for q in jq[d])
    out.append(f"| 業種別の空売り（{len(set(fr) & set(jq))}日） | {n:,} | {ok / max(n, 1):.2%} |")
    # 空売り残高報告：（計算日, コード, 残高の株数）の組
    A, B = {}, {}
    for d, R in L("short_pos").items():
        for r in R:
            if len(r) >= 12 and str(r[1])[:2] == "20" and r[2] is not None:
                A.setdefault(d, set()).add((str(r[1])[:10], str(r[2])[:4], int(float(r[11])) if num(r[11]) is not None else None))
    for r in rows("/markets/short-sale-report"):
        qty = next((num(r[c]) for c in r if c in ("ShrtPosShares", "ShortPositionsInSharesNumber")), None)
        B.setdefault(r.get("DiscDate") or r.get("DisclosedDate"), set()).add((r.get("CalcDate") or r.get("CalculatedDate"), str(r.get("Code"))[:4], None if qty is None else int(qty)))
    D = set(A) & set(B)
    n = sum(len(A[d]) for d in D)
    out.append(f"| 空売り残高報告（{len(D)}日） | {n:,} | {sum(len(A[d] & B[d]) for d in D) / max(n, 1):.2%} |")
    # 信用残（JPX の毎日のファイル）
    m = json.load(open(os.path.join(ROOT, "data", "margin_jp.json"), encoding="utf-8"))
    mw = json.load(open(os.path.join(ROOT, "data", "margin_weekly_jp.json"), encoding="utf-8"))
    J, n, ok = {}, 0, 0
    for r in rows("/markets/margin-interest"):
        J[(r["Date"], str(r["Code"])[:4])] = {num(x) for c, x in r.items() if c not in ("Date", "Code")}
    dd = {**mw, **m["days"]}
    days = {k[0] for k in J} & set(dd)
    for d in days:
        for c, v in dd[d].items():
            q = J.get((d, c))
            if q:
                n += 1
                ok += v[0] in q and v[1] in q
    out.append(f"| 信用残（{len(days)}日） | {n:,} | {ok / max(n, 1):.2%} |")
    # 株価（Yahoo）：直近1か月・無作為でない全銘柄は重いので、コード順に20おき
    import yfinance as yf
    P = {}
    for r in rows("/equities/bars/daily", "2026-12"):
        P.setdefault(str(r["Code"])[:4], {})[r["Date"]] = (num(r.get("C")), num(r.get("Vo")))
    codes = [c for c in sorted(P)[::20]]
    y = yf.download([c + ".T" for c in codes], start="2026-12-01", auto_adjust=False, group_by="ticker", progress=False, threads=True)
    n = ok = nv = okv = 0
    for c in codes:
        try:
            z = y[c + ".T"].dropna(subset=["Close"])
        except KeyError:
            continue
        for t, r in z.iterrows():
            q = P[c].get(str(t.date()))
            if q and q[0]:
                n += 1
                ok += abs(r["Close"] / q[0] - 1) < .0005
                if q[1]:
                    nv += 1
                    okv += abs(r["Volume"] / q[1] - 1) < .01
    out.append(f"| 株価の終値（Yahoo、{len(codes)}銘柄） | {n:,} | {ok / max(n, 1):.2%} |")
    out.append(f"| 出来高（Yahoo、差1%以内） | {nv:,} | {okv / max(nv, 1):.2%} |")
    open(os.path.join(ROOT, "research", "jq_match.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
