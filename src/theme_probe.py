"""テーマETFの全保有銘柄を、運用会社などの公開ファイルから取れるかを確かめる（1回だけの下調べ）。
出力：research/theme_probe.md（URLごとの結果・先頭の行・ページ内の保有銘柄ファイルへのリンク）
"""
from __future__ import annotations

import os
import re

import requests

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "research", "theme_probe.md")
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
SOL = "https://solactive.com/downloads/etfservices/tse-pcf/single/{}.csv"
JP = ["2626", "2627", "2637", "2638", "2639", "2640", "2644", "2645", "282A", "2836", "2847", "513A", "651A", "2646", "609A",
      "200A", "586A", "1489", "1615", "2243", "213A"]
PAGES = {
    # 日本：運用会社のページ（保有銘柄ファイルへのリンクを探す）
    "NF 200A": "https://nextfunds.jp/lineup/200A/",
    "NF 586A": "https://nextfunds.jp/lineup/586A/",
    "日経 半導体 構成": "https://indexes.nikkei.co.jp/nkave/index/component?idx=nkscd",
    "日経 エンタメ 構成": "https://indexes.nikkei.co.jp/nkave/index/component?idx=nkentc",
    "日経 銀行 構成": "https://indexes.nikkei.co.jp/nkave/index/component?idx=nkbnk10",
    # 米国
    "GX BOTZ": "https://www.globalxetfs.com/funds/botz/",
    "GX SHLD": "https://www.globalxetfs.com/funds/shld/",
    "GX URA": "https://www.globalxetfs.com/funds/ura/",
    "GX DTCR": "https://www.globalxetfs.com/funds/dtcr/",
    "VanEck SMH": "https://www.vaneck.com/us/en/investments/semiconductor-etf-smh/holdings/",
    "VanEck NLR": "https://www.vaneck.com/us/en/investments/uranium-nuclear-energy-etf-nlr/holdings/",
    "Defiance QTUM": "https://www.defianceetfs.com/qtum/",
    "Defiance QTUM full": "https://defianceetfs.com/qtum-full-holdings",
    "FT CIBR": "https://www.ftportfolios.com/Retail/Etf/EtfHoldings.aspx?Ticker=CIBR",
    "FT GRID": "https://www.ftportfolios.com/Retail/Etf/EtfHoldings.aspx?Ticker=GRID",
    "FT SKYY": "https://www.ftportfolios.com/Retail/Etf/EtfHoldings.aspx?Ticker=SKYY",
    "ARK ARKX": "https://assets.ark-funds.com/fund-documents/funds-etf-csv/ARK_SPACE_EXPLORATION_&_INNOVATION_ETF_ARKX_HOLDINGS.csv",
    "SPDR KRE": "https://www.ssga.com/us/en/intermediary/library-content/products/fund-data/etfs/us/holdings-daily-us-en-kre.xlsx",
    "SPDR XBI": "https://www.ssga.com/us/en/intermediary/library-content/products/fund-data/etfs/us/holdings-daily-us-en-xbi.xlsx",
    "iShares SOXX": "https://www.ishares.com/us/products/239705/ishares-phlx-semiconductor-etf/1467271812596.ajax?fileType=csv&fileName=SOXX_holdings&dataType=fund",
    "iShares IGV": "https://www.ishares.com/us/products/239771/ishares-north-american-techsoftware-etf/1467271812596.ajax?fileType=csv&fileName=IGV_holdings&dataType=fund",
    "iShares ITA": "https://www.ishares.com/us/products/239502/ishares-us-aerospace-defense-etf/1467271812596.ajax?fileType=csv&fileName=ITA_holdings&dataType=fund",
    "iShares ICLN": "https://www.ishares.com/us/products/239738/ishares-global-clean-energy-etf/1467271812596.ajax?fileType=csv&fileName=ICLN_holdings&dataType=fund",
    "iShares IBB": "https://www.ishares.com/us/products/239699/ishares-nasdaq-biotechnology-etf/1467271812596.ajax?fileType=csv&fileName=IBB_holdings&dataType=fund",
    "iShares ITB": "https://www.ishares.com/us/products/239512/ishares-us-home-construction-etf/1467271812596.ajax?fileType=csv&fileName=ITB_holdings&dataType=fund",
    "Invesco TAN": "https://www.invesco.com/us/financial-products/etfs/holdings/main/holdings/0?audienceType=Investor&action=download&ticker=TAN",
    "Amplify BLOK": "https://amplifyetfs.com/blok-holdings/",
    "Amplify HACK": "https://amplifyetfs.com/hack-holdings/",
    "Amplify IPAY": "https://amplifyetfs.com/ipay-holdings/",
    "Procure UFO": "https://www.procureetfs.com/ufo",
}


def probe(name, url, L):
    try:
        r = requests.get(url, headers=UA, timeout=40)
        ct = r.headers.get("content-type", "")
        body = r.content[:400000]
        L.append(f"### {name}\n\n{url}\n\nstatus {r.status_code}・{ct}・{len(r.content)} bytes\n")
        if "html" in ct:
            t = body.decode("utf-8", "ignore")
            links = sorted(set(re.findall(r'href="([^"]*(?:csv|xlsx|xls|holding|Holding|pcf|PCF|download)[^"]*)"', t)))[:25]
            L.append("リンク：\n" + "\n".join(f"- {x}" for x in links) + "\n")
            codes = re.findall(r">\s*(\d{3}[0-9A-Z])\s*<", t)
            if codes:
                L.append(f"ページ内の4桁コード {len(codes)} 個：{' '.join(codes[:60])}\n")
        else:
            try:
                txt = body.decode("utf-8")
            except UnicodeDecodeError:
                txt = body.decode("cp932", "ignore")
            if "spreadsheet" in ct or url.endswith(".xlsx"):
                txt = "(xlsx)"
            lines = txt.splitlines()
            L.append(f"行数 {len(lines)}\n\n```\n" + "\n".join(lines[:12]) + "\n```\n")
    except Exception as e:  # noqa: BLE001
        L.append(f"### {name}\n\n{url}\n\n失敗：{e}\n")


def main():
    L = ["# テーマETFの保有銘柄の取り方（下調べ・自動生成）", ""]
    L.append("## 日本：Solactive の TSE PCF（Global X Japan が「全銘柄情報」として案内しているファイル）\n")
    for c in JP:
        probe(f"PCF {c}", SOL.format(c), L)
    L.append("## その他のページ・ファイル\n")
    for k, u in PAGES.items():
        probe(k, u, L)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(L))
    print("\n".join(L)[:3000])


if __name__ == "__main__":
    main()
