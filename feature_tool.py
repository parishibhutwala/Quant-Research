"""
The TOOL layer = pure computation. No LLM, no API calls — just math
on the price data we already fetched. This keeps regime detection
GROUNDED in real numbers rather than an LLM "eyeballing" a chart,
per the doc's risk #5 (LLM-based decision errors).
"""

import pandas as pd
import numpy as np
import config

def compute_features(market_data: pd.DataFrame) -> pd.DataFrame:
    df = market_data.copy()
    df = df.sort_values(["Ticker", "Date"])

    df["daily_return"] = df.groupby("Ticker")["Close"].pct_change()
    df["momentum_20d"] = df.groupby("Ticker")["Close"].transform(lambda close: close.pct_change(periods=20))
    df["volatility_20d"] = df.groupby("Ticker")["daily_return"].transform(lambda returns: returns.rolling(window=20).std())

    return df


def detect_regime(features: pd.DataFrame) -> str:
    valid = features.dropna(subset=["volatility_20d"])

    latest_date = valid["Date"].max()
    latest_vol = valid[valid["Date"] == latest_date]["volatility_20d"].mean()

    all_vol_values = valid["volatility_20d"]
    percentile = (all_vol_values < latest_vol).mean() * 100

    if percentile <= config.VOLATILITY_PERCENTILE_THRESHOLD:
        regime = "low_volatility"
    else:
        regime = "high_volatility"

    print(f" latest avg volatility: {latest_vol:.4f}, percentile: {percentile:.1f}%")
    return regime

if __name__ == "__main__":
    import sys
    import os
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    from tools.market_data_tool import fetch_price_history

    print("Testing feature_tool.py...\n")

    print("1. Fetching real price data for a quick test...")
    raw_data = fetch_price_history(["AAPL", "MSFT"], lookback_years=1)

    print("\n2. Computing features...")
    features = compute_features(raw_data)
    print(f" columns now: {list(features.columns)}")
    print("\n sample rows with features:")
    print(features[["Date", "Ticker", "Close", "daily_return", "momentum_20d", "volatility_20d"]].tail())

    print("\n3. Detecting regime...")
    regime = detect_regime(features)
    print(f" detected regime: {regime}")

    assert regime in ["low_volatility", "high_volatility"]
    assert "momentum_20d" in features.columns
    assert "volatility_20d" in features.columns

    print("\nfeature_tool.py works correctly.")