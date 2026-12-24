"""売買代金の多い銘柄（research_volproj2.py が使う）"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def top(m, n=300):
    r = json.load(open(os.path.join(ROOT, "docs", "data", f"{m}.json")))["rows"]
    r = sorted(r, key=lambda x: -(x.get("tv") or 0))[:n]
    return [f"{x['code']}.T" if m == "jp" else str(x["code"]).replace(".", "-") for x in r]
