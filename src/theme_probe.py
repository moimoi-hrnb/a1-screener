"""テーマETFの保有銘柄ファイルの中身を確かめる（下調べ2回目：取れなかったものの形を見る）。
出力：research/theme_probe.md
"""
from __future__ import annotations

import io
import os
import re

import requests

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research", "theme_probe.md")
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}


def show(L, name, url, n=3000, binary=False):
    try:
        r = requests.get(url, headers=UA, timeout=60)
        L.append(f"### {name}\n\n{url}\n\nstatus {r.status_code}・{r.headers.get('content-type', '')}・{len(r.content)} bytes\n")
        b = r.content
        if binary:
            L.append(f"先頭のバイト：{b[:16]!r}\n")
        for enc in ("cp932", "utf-8"):
            try:
                t = b.decode(enc)
                break
            except UnicodeDecodeError:
                t = b.decode("utf-8", "ignore")
        return r, t
    except Exception as e:  # noqa: BLE001
        L.append(f"### {name}\n\n{url}\n\n失敗：{e}\n")
        return None, ""


def main():
    L = ["# テーマETFの保有銘柄ファイル（下調べ2回目・自動生成）", ""]
    for code in ("200A", "586A", "605A"):
        r, t = show(L, f"NF ページ {code}", f"https://nextfunds.jp/lineup/{code}/")
        links = sorted(set(re.findall(r'(?:https?:)?//[^"\s]*nomura-am\.co\.jp/fund/[^"\s]*\.(?:csv|xlsx|xls)', t)))
        L.append("ノムラのファイル：\n" + "\n".join(f"- {x}" for x in links) + "\n")
        pcf = [x for x in links if "/portfolio/" in x]
        if pcf:
            u = "https:" + pcf[0] if pcf[0].startswith("//") else pcf[0]
            r2, t2 = show(L, f"PCF {code}", u)
            L.append("```\n" + "\n".join(t2.splitlines()[:25]) + "\n```\n")
        for x in links:
            if "monthly_holdings" in x:
                u = "https:" + x if x.startswith("//") else x
                r3, _ = show(L, f"月次の保有 {code}", u, binary=True)
                if r3 is not None and r3.status_code == 200:
                    try:
                        import pandas as pd
                        df = pd.read_excel(io.BytesIO(r3.content), header=None)
                        L.append("```\n" + df.head(15).to_string()[:2500] + "\n```\n")
                    except Exception as e:  # noqa: BLE001
                        L.append(f"読めない：{e}\n")
    for tk in ("CIBR", "GRID"):
        r, t = show(L, f"FT {tk}", f"https://www.ftportfolios.com/Retail/Etf/EtfHoldings.aspx?Ticker={tk}")
        i = t.find("Identifier")
        L.append(f"'Identifier' の位置 {i}\n\n```\n{t[max(0, i - 1500):i + 1500] if i >= 0 else t[:1500]}\n```\n")
        try:
            import pandas as pd
            tabs = pd.read_html(io.StringIO(t))
            L.append(f"read_html の表 {len(tabs)} 個：" + "；".join(str(list(x.columns)[:8]) for x in tabs[:12]) + "\n")
        except Exception as e:  # noqa: BLE001
            L.append(f"read_html 失敗：{e}\n")
    r, t = show(L, "VanEck NLR", "https://www.vaneck.com/us/en/etf/equity/nlr/holdings/download/xlsx/", binary=True)
    L.append("```\n" + t[:800] + "\n```\n")
    r, t = show(L, "VanEck NLR ページ", "https://www.vaneck.com/us/en/investments/uranium-nuclear-energy-etf-nlr/holdings/")
    L.append("リンク：\n" + "\n".join(f"- {x}" for x in sorted(set(re.findall(r'href="([^"]*(?:download|xlsx|csv)[^"]*)"', t)))[:20]) + "\n")
    for fid in ("991", "1001", "1005"):
        r, t = show(L, f"Amplify {fid}", f"https://amplifyetfs.com/wp-json/wp/v2/fund-holding/{fid}")
        L.append("```\n" + t[:2500] + "\n```\n")
    r, t = show(L, "Amplify HACK ページ", "https://amplifyetfs.com/hack-holdings/")
    i = t.find("<table")
    L.append(f"<table の位置 {i}\n\n```\n{t[i:i + 2000] if i >= 0 else ''}\n```\n")
    L.append("リンク：\n" + "\n".join(f"- {x}" for x in sorted(set(re.findall(r'(https?://[^"\s]*(?:csv|xlsx|holding)[^"\s]*)', t)))[:30]) + "\n")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(L))


if __name__ == "__main__":
    main()
