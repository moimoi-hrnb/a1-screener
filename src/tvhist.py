"""TradingView の日足の履歴を取る（チャートと同じデータ。ログインなし）。
TOPIX（指数そのもの）は Yahoo にないため、Pine と同じ TSE:TOPIX をここから取る。"""
import json
import random
import re
import string

import pandas as pd
import websocket

WS = "wss://data.tradingview.com/socket.io/websocket"
HDR = ["Origin: https://www.tradingview.com",
       "User-Agent: Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"]


def _msg(func: str, args: list) -> str:
    s = json.dumps({"m": func, "p": args}, separators=(",", ":"))
    return f"~m~{len(s)}~m~{s}"


def _sid(prefix: str) -> str:
    return prefix + "".join(random.choice(string.ascii_lowercase) for _ in range(12))


def history(symbol: str, n_bars: int = 2500, timeout: float = 30.0) -> pd.DataFrame:
    """日足の open/high/low/close/volume（日付の index）。"""
    ws = websocket.create_connection(WS, header=HDR, timeout=timeout)
    cs = _sid("cs_")
    try:
        ws.send(_msg("set_auth_token", ["unauthorized_user_token"]))
        ws.send(_msg("chart_create_session", [cs, ""]))
        sym = json.dumps({"symbol": symbol, "adjustment": "splits", "session": "regular"}, separators=(",", ":"))
        ws.send(_msg("resolve_symbol", [cs, "sym1", "=" + sym]))
        ws.send(_msg("create_series", [cs, "s1", "s1", "sym1", "1D", n_bars]))
        rows = None
        while True:
            raw = ws.recv()
            for part in re.split(r"~m~\d+~m~", raw):
                if not part:
                    continue
                if part.startswith("~h~"):
                    ws.send(f"~m~{len(part)}~m~{part}")
                    continue
                if '"timescale_update"' in part:
                    d = json.loads(part)
                    s = d["p"][1]["s1"]["s"]
                    rows = [x["v"] for x in s]
                if '"series_completed"' in part:
                    if rows is None:
                        raise RuntimeError("no data for " + symbol)
                    df = pd.DataFrame([r[:6] + [None] * (6 - len(r[:6])) for r in rows],
                                      columns=["t", "open", "high", "low", "close", "volume"])
                    # 日足の時刻は取引の始まり（東証 0:00 UTC、米国 13:30/14:30 UTC、VIX 0:15 UTC など）なので、UTC の日付がその足の日付
                    df.index = pd.to_datetime(df["t"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
                    df = df[~df.index.duplicated(keep="last")]
                    return df[["open", "high", "low", "close", "volume"]].astype(float)
                if '"symbol_error"' in part or '"critical_error"' in part:
                    raise RuntimeError(part[:200])
    finally:
        try:
            ws.close()
        except Exception:  # noqa: BLE001
            pass
