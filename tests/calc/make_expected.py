"""固定の答え（expected.json）を作り直す。判定を意図して変えたときだけ使う。

    python tests/calc/make_expected.py
"""
import json
import pathlib

import market as m
import numpy as np

FLAGS = ["judge", "stage", "wStage", "mCloud", "b16", "gv", "mkt", "bottom", "caution", "fgStop", "sellUS", "miss",
         "fj", "fjR", "fjL", "left"]                                         # 1日1文字（値なしは .）
VALUES = ["target", "up", "vol", "since", "gap", "rs", "adr", "atrx", "tv", "missCode", "fjT"]


def summarize(results):
    out = {}
    for name, r in results.items():
        o = {c: "".join("." if np.isnan(x) else str(int(x)) for x in r[c].to_numpy(float)) for c in FLAGS}
        pick = r.iloc[[*range(300, len(r), 23), len(r) - 1]]              # 数字は23日おきと最後の日
        o.update({c: [None if np.isnan(x) else float(f"{x:.9g}") for x in pick[c].to_numpy(float)] for c in VALUES})
        out[name] = o
    return out


def nums(xs):
    return [None if np.isnan(x) else float(f"{x:.9g}") for x in np.asarray(xs, float)]


def everything():
    out = summarize(m.run_golden())
    for name, (r, last) in m.run_choppy().items():
        text = {c: "".join("." if np.isnan(x) else str(int(x)) for x in r[c].to_numpy(float)) for c in ("judge", "b16", "gv", "wStage")}
        out[name] = {**text, "gvLast": json.dumps(last)}
    for name, x in m.run_months().items():
        out[name] = {"months": json.dumps(x["months"]), "star": json.dumps(x["star"]), "sar": nums(x["sar"])}
    return out


if __name__ == "__main__":
    p = pathlib.Path(__file__).with_name("expected.json")
    p.write_text(json.dumps(everything(), indent=0) + "\n", encoding="utf-8")
    print("書き出しました:", p)
