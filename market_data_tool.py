"""
The TOOL layer = mechanical work only (calling the yfinance API).
This file knows HOW to fetch price data. It doesn't decide WHEN to
fetch it or WHAT to do with it after — that's the agent's job.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

def fetch_price_history(tickers: list, lookback_years:int) -> pd.DataFrame:
    end_date = datetime.today()
    start_date = end_date - timedelta(days=365 * lookback_years)
    all_data = []
    for ticker in tickers:
        print(f" fetching {ticker}...")
        stock_data = yf.download(
            ticker,
            start = start_date.strftime("%Y-%m-%d"),
            end = end_date.strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=True
        )
        if stock_data.empty:
            print(f" WARNING: no data returned for {ticker}, skipping")
            continue
        if isinstance(stock_data.columns, pd.MultiIndex):
            stock_data.columns = stock_data.columns.get_level_values(0)
        stock_data = stock_data.reset_index()
        stock_data["Ticker"] = ticker
        all_data.append(stock_data)
    if not all_data:
        raise ValueError(
            "No data was fetched for any ticker. Check ticker symbols and your internet connection."
        )
    combined = pd.concat(all_data, ignore_index=True)
    return combined


if __name__ == "__main__":
    print("Testing market_data_tool.py...\n")

    test_tickers = ["AAPL", "MSFT"]
    print(f"1. Fetching 1 year of data for {test_tickers}...")

    df = fetch_price_history(test_tickers, lookback_years=1)

    print(f"\n2. Got {len(df)} total rows")
    print(f"3. Tickers present: {sorted(df['Ticker'].unique())}")
    print(f"4. Columns: {list(df.columns)}")
    print("\n5. Sample rows:")
    print(df.head())

    assert len(df) > 0, "Expected some rows of data"
    assert "Ticker" in df.columns, "Expected a Ticker column"
    assert set(df["Ticker"].unique()) == set(test_tickers), "Expected both tickers present"

    print("\nmarket_data_tool.py works correctly.")