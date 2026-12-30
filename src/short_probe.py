"""一時的な確認：JPX の無料データの足し方と、検証で使った J-Quants の足し方が、最後の日で同じか（件数だけ）"""
import gzip, json, os
import pandas as pd
import research_jq as Q
import short_pub as S
import numpy as np
D = json.load(gzip.open(os.path.join(Q.ROOT, "build/jpxfree/short_pos.json.gz"), "rt", encoding="utf-8"))
print("見出し", [r for r in D[max(D)] if not str(r[1] if len(r) > 1 else "").startswith("20")][:8], flush=True)
m = Q.read("/equities/master", ["Date", "Code"]); m = m[m["Date"] == m["Date"].max()]
p = Q.read("/equities/bars/daily", ["Date", "Code", "C"])
ix = pd.DatetimeIndex(sorted(pd.to_datetime(p["Date"].unique())))
Q.G.update(ix=ix, codes=sorted(m["Code"].unique()))
T, _ = Q.shorts()
o = S.make(D)
i = ix.get_loc(pd.Timestamp(o["d"]))
for col, k in ((0, i), (2, i - 20)):
    a = {c[:4]: T[k, j] for j, c in enumerate(Q.G["codes"]) if T[k, j] > 0}
    b = {c: v[col] for c, v in o["s"].items() if v[col] > 0}
    both = set(a) & set(b)
    print(o["d"], col, "J-Quants", len(a), "JPX", len(b), "両方", len(both), "差0.02以内", sum(abs(a[c] - b[c]) <= .021 for c in both), "4%以上の判定が同じ", sum((a.get(c, 0) >= 4) == (b.get(c, 0) >= 4) for c in set(a) | set(b)), "/", len(set(a) | set(b)), "4%以上", sum(v >= 4 for v in a.values()), sum(v >= 4 for v in b.values()))
