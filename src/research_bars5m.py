"""検証用：日本株の分足を Yahoo から1回だけ取る（5分足=全銘柄・約60日、1分足と1時間足=検証する銘柄だけ）。
公開リポジトリなので、結果は公開鍵で暗号化してブランチ bars-5m-data にだけ置く。サイトと main には影響しない。"""
import datetime as dt
import os
import sys
import time

import pandas as pd
import yfinance as yf

ALL = '141A 186A 215A 2160 2388 241A 2432 2440 2593 278A 2801 285A 290A 2914 3040 3042 3070 3260 3350 3358 336A 3382 338A 341A 3436 3475 350A 3563 3624 3632 3647 3656 3673 3692 3697 3719 3776 3779 3823 3856 3858 3903 3905 3927 3962 3968 4004 402A 4062 4082 4169 4170 4307 436A 4440 4452 4461 446A 4475 4493 4498 4543 4565 4576 4583 4586 4588 4591 4598 4599 464A 4667 4704 4755 4833 485A 4875 5076 5103 5301 5714 5721 5801 5802 5803 581A 593A 598A 5997 6047 6085 6098 6146 618A 6203 622A 623A 625A 6301 6315 6323 6330 6361 6370 646A 648A 6506 6522 6525 652A 6532 656A 6584 6590 6594 6645 6701 6702 6721 6723 674A 6762 6857 6869 6920 6954 6976 6981 6993 6999 7011 7035 7063 711A 7135 7201 7211 7267 7322 7453 7552 7603 7649 7701 7733 7735 7740 7762 7777 7832 7911 7966 7974 8035 8105 8306 8541 8746 8783 8801 8802 8830 8938 9064 9101 9107 9166 9270 9501 9519 9684 9697 9706 9766 9843 9984'.split()
LATE = '2160 241A 2432 285A 2914 3040 3042 341A 3436 3475 3563 3624 3632 3647 3656 3673 3692 3779 3905 3962 3968 4004 4062 4082 4461 4475 4493 4565 4583 4588 4704 4755 4875 5714 5801 5802 5803 5997 6146 623A 6301 6315 6330 6370 6506 6525 652A 656A 6590 6701 6702 6721 6723 674A 6762 6857 6920 6954 6999 7011 711A 7201 7267 7603 7701 7735 7740 7762 7777 7832 8035 8801 8802 8830 8938 9064 9166 9270 9501 9519 9684 9697 9766 9984'.split()


def get(codes, tries=2, **kw):
    out, left = [], list(codes)
    for r in range(tries):
        miss = []
        for i in range(0, len(left), 40):
            ch = [c + ".T" for c in left[i:i + 40]]
            try:
                raw = yf.download(ch, auto_adjust=False, actions=False, group_by="ticker", threads=True, progress=False, **kw)
            except Exception as e:  # noqa: BLE001
                print("retry", e, file=sys.stderr)
                raw = None
                time.sleep(20)
            have = set() if raw is None or raw.empty else set(raw.columns.get_level_values(0))
            for t in ch:
                d = raw[t].dropna(subset=["Close"]) if t in have else None
                if d is None or d.empty:
                    miss.append(t[:-2])
                    continue
                d = d[["Open", "High", "Low", "Close", "Volume"]].astype("float32")
                d.index = d.index.tz_convert("Asia/Tokyo").tz_localize(None)
                d.index.name = "t"
                d = d.reset_index()
                d.insert(0, "code", t[:-2])
                out.append(d)
            time.sleep(1)
        print(kw, "round", r, "codes", len(left), "missing", len(miss), flush=True)
        left = miss
        if not left:
            break
        time.sleep(45)
    print("not found:", " ".join(left)[:1500], flush=True)
    return pd.concat(out).drop_duplicates(["code", "t"]) if out else pd.DataFrame(columns=["code", "t"])


os.makedirs("build", exist_ok=True)
today = dt.date.today()
r = {}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mkt = pd.read_csv(os.path.join(ROOT, "data", "jpx_list.csv"), dtype=str)["code"].tolist()
r["m5"] = get(sorted(set(mkt) | set(ALL)), period="60d", interval="5m")
r["h1"] = get(ALL, start="2026-07-01", interval="1h")
m1 = []
for w in range(4):
    e = today + dt.timedelta(days=1) - dt.timedelta(days=7 * w)
    s = max(e - dt.timedelta(days=7), today - dt.timedelta(days=29))
    m1.append(get(LATE, tries=1, start=str(s), end=str(e), interval="1m"))
r["m1"] = pd.concat(m1).drop_duplicates(["code", "t"])
for k, d in r.items():
    d["code"] = d["code"].astype("category")
    d.to_parquet(f"build/{k}.parquet", index=False, compression="zstd")
    print(k, len(d), d["code"].nunique(), d["t"].min(), d["t"].max())
