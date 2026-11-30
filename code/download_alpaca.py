"""Download the daily SIP opening prices used in alpaca_validation.py.

Writes data_alpaca/alpaca_daily_open.csv with columns ticker, date, open: raw
(unadjusted) daily opening prices from the consolidated (SIP) feed of the Alpaca
Market Data API. The split adjustment is done in alpaca_validation.py.

Requires a free Alpaca account. Set your keys as environment variables:

    export APCA_API_KEY_ID=...
    export APCA_API_SECRET_KEY=...
    python code/download_alpaca.py

The tickers are taken from the Yahoo files in data/ (one <TICKER>.csv per fund).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "data_alpaca" / "alpaca_daily_open.csv"
START, END = "2016-01-01", "2023-12-31"
URL = "https://data.alpaca.markets/v2/stocks/bars"


def main() -> None:
    try:
        headers = {
            "APCA-API-KEY-ID": os.environ["APCA_API_KEY_ID"],
            "APCA-API-SECRET-KEY": os.environ["APCA_API_SECRET_KEY"],
        }
    except KeyError:
        sys.exit("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY first.")

    tickers = sorted(p.stem for p in DATA.glob("*.csv"))
    if not tickers:
        sys.exit(f"No ticker files found in {DATA}")

    rows = []
    for t in tickers:
        params = {
            "symbols": t,
            "timeframe": "1Day",
            "start": START,
            "end": END,
            "adjustment": "raw",
            "feed": "sip",
            "limit": 10000,
        }
        while True:
            r = requests.get(URL, headers=headers, params=params, timeout=60)
            if r.status_code == 429:  # rate limit
                time.sleep(5)
                continue
            r.raise_for_status()
            js = r.json()
            for b in (js.get("bars") or {}).get(t, []):
                rows.append((t, b["t"], b["o"]))
            tok = js.get("next_page_token")
            if not tok:
                break
            params["page_token"] = tok
        print(t, sum(1 for x in rows if x[0] == t))

    df = pd.DataFrame(rows, columns=["ticker", "ts", "open"])
    # daily bars are time-stamped at midnight New York time, in UTC
    df["date"] = pd.to_datetime(df.ts, utc=True).dt.tz_convert("America/New_York").dt.date
    df = df[["ticker", "date", "open"]].sort_values(["ticker", "date"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"wrote {len(df):,} rows for {df.ticker.nunique()} tickers to {OUT}")


if __name__ == "__main__":
    main()
