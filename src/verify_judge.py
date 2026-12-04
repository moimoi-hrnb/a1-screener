"""サイトの判定（a1calc）の履歴を、照合用に銘柄・日付ごとに書き出す。
TradingView の A1（Pineスクリーナー）・B17（チャートの Decision Panel）と同じ銘柄・同じ日で比べるため。"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import a1calc as A  # noqa: E402
import run as R  # noqa: E402

JP = ["4565", "2593", "6857", "7011", "8035", "7203", "9984", "6501", "8306", "4063", "6098", "7974"]
US = ["PANW", "NVDA", "ANET", "AAPL", "MSFT", "TSLA", "META", "AMD", "AVGO", "PLTR"]
OUT = os.path.join(os.path.dirname(__file__), "..", "research")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    vix_t, vix = R.first_ok(["^VIX"])
    rows = []
    info = {}
    for mkt, codes in (("jp", JP), ("us", US)):
        is_jp = mkt == "jp"
        fgs = None
        if is_jp:
            idx_t, idx = R.topix()
            _, iwf = R.first_ok(["IWF"], adjusted=True)
            _, iwd = R.first_ok(["IWD"], adjusted=True)
            gv = A.gv_states((iwf["close"] / iwd["close"]).dropna())
            spy = None
        else:
            idx_t, idx = R.first_ok(["^GSPC"])
            _, spyd = R.first_ok(["SPY"])
            spy = spyd["close"]
            gv = None
        if not is_jp:
            import fg as FG
            fgs = FG.load()
        info[mkt] = idx_t
        prices = R.download([R.yahoo_ticker(mkt, c) for c in codes])
        for c in codes:
            df = prices.get(R.yahoo_ticker(mkt, c))
            if df is None:
                continue
            r = A.compute(df, is_jp, idx, vix["close"], spy, gv, None, fgs)
            r = r[r.index >= "2023-06-01"]
            for d, x in r.iterrows():
                rows.append({"date": d.strftime("%Y-%m-%d"), "sym": c, "judge": int(x["judge"]), "b16": int(x["b16"]),
                             "mkt": int(x["mkt"]), "gv": int(x["gv"]), "rs": x["rs"], "stage": int(x["stage"]),
                             "mCloud": int(x["mCloud"]), "close": x["close"], "fg": x["fg"]})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "verify_judge.csv"), index=False)
    with open(os.path.join(OUT, "verify_judge_info.txt"), "w") as f:
        f.write(f"index jp={info.get('jp')} us={info.get('us')} vix={vix_t} rows={len(rows)}\n")
    print("done", info, len(rows))


if __name__ == "__main__":
    main()
