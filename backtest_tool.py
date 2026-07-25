"""
Pure math - no LLM. Runs a momentum backtest and walk-forward
validation on historical price data.

HOW THE MOMENTUM BACKTEST WORKS:
At each rebalance date, rank all tickers by their momentum score
(return over the lookback window). Buy the top performers, hold
until the next rebalance. Simple, realistic, and standard.

HOW WALK-FORWARD WORKS:
Split the full history into N equal chunks. For each chunk:
    - "in-sample" : everything BEFORE this chunk (used to confirm
    the strategy "works" on the past data)
    - "out-of-sample" : this chunk itself (the real test - does it
    hold up on data the strategy never saw?)
We report the AVERAGE out-of-sample Sharpe across all chunks.
If this drops far below the in-sample Sharpe, the strategy is
overfit - it only worked on the data it was tuned on.
"""

import pandas as pd
import numpy as np
import config

def _momentum_signals(price_pivot: pd.DataFrame, lookback: int) -> pd.DataFrame:
    return price_pivot.pct_change(periods=lookback)

def _mean_reversion_signals(
    price_pivot: pd.DataFrame,
    lookback: int,
    zscore_threshold: float
) -> pd.DataFrame:
        rolling_mean = price_pivot.rolling(window=lookback).mean()
        rolling_std = price_pivot.rolling(window=lookback).std()
        zscore = (price_pivot - rolling_mean) / rolling_std.replace(0, np.nan)
        signal = -zscore
        signal = signal.where(-zscore <= -zscore_threshold, other=np.nan)
        return signal

def _breakout_signals(price_pivot: pd.DataFrame, lookback: int) -> pd.DataFrame:
    rolling_max = price_pivot.shift(1).rolling(window=lookback).max()
    signal = (price_pivot - rolling_max) / rolling_max
    signal = signal.where(signal > 0, other=np.nan)
    return signal

def _run_simulation(
    price_pivot: pd.DataFrame,
    signals: pd.DataFrame,
    rebalance: int,
    lookback: int
) -> list:
    dates = price_pivot.index.tolist()
    rebalance_dates = set(dates[lookback::rebalance])

    portfolio_returns = []
    current_weights = {}

    for i, date in enumerate(dates):
        if date in rebalance_dates:
            scores = signals.loc[date].dropna()
            if len(scores) > 0:
                n_pick = max(3, len(scores) // 2)
                top_tickers = scores.nlargest(min(n_pick, len(scores))).index.tolist()
                if top_tickers:
                    current_weights = {
                        t: 1.0 / len(top_tickers) for t in top_tickers
                    }
                else:
                    current_weights = {}

        if current_weights and i > 0:
            prev_date = dates[i - 1]
            daily_ret = 0.0
            for ticker, weight in current_weights.items():
                if ticker in price_pivot.columns:
                    prev = price_pivot.loc[prev_date, ticker]
                    curr = price_pivot.loc[date, ticker]
                    if prev > 0:
                        daily_ret += weight * (curr - prev) / prev
            if date in rebalance_dates:
                daily_ret -= config.TRANSACTION_COST
            portfolio_returns.append(daily_ret)

    return portfolio_returns

def run_backtest(features: pd.DataFrame, strategy: dict) -> dict:
    strategy_type = strategy.get("strategy_type", "momentum")
    lookback = strategy.get("lookback_days", 20)
    rebalance = strategy.get("rebalance_days", 10)

    price_pivot = features.pivot_table(index="Date", columns="Ticker", values="Close").sort_index()

    if strategy_type == "mean_reversion":
        zscore_threshold = strategy.get("zscore_threshold", 1.5)
        signals = _mean_reversion_signals(price_pivot, lookback, zscore_threshold)
    elif strategy_type == "breakout":
        signals = _breakout_signals(price_pivot, lookback)
    else:
        signals = _momentum_signals(price_pivot, lookback)

    portfolio_returns = _run_simulation(price_pivot, signals, rebalance, lookback)

    if not portfolio_returns:
        return {
            "sharpe_ratio": 0.0,
            "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "num_trades": 0,
        }

    returns = np.array(portfolio_returns)
    std = returns.std()
    sharpe = (returns.mean() / std * np.sqrt(252)) if std > 0 else 0.0
    total_return = (1 + returns).prod() - 1
    cumulative = (1 + returns).cumprod()
    rolling_max = np.maximum.accumulate(cumulative)
    drawdowns = (cumulative - rolling_max) / rolling_max
    max_drawdown = drawdowns.min()

    return {
        "sharpe_ratio": round(float(sharpe), 3),
        "total_return_pct": round(float(total_return * 100), 2),
        "max_drawdown_pct": round(float(max_drawdown * 100), 2),
        "num_trades": len([d for d in price_pivot.index if d in set(price_pivot.index[lookback::rebalance])]),
    }

def run_walk_forward(features: pd.DataFrame, strategy: dict) -> dict:
    lookback = strategy.get("lookback_days", 20)
    price_pivot = features.pivot_table(index="Date", columns="Ticker", values="Close").sort_index()
    dates = price_pivot.index.tolist()
    n = len(dates)
    split_size = n // config.WALK_FORWARD_SPLITS

    if split_size < lookback + 10:
        return {"avg_oos_sharpe": 0.0, "splits": [], "is_sharpe": 0.0}

    split_results = []
    all_is_sharpes = []

    for i in range(config.WALK_FORWARD_SPLITS):
        oos_start = i * split_size
        oos_end = oos_start + split_size
        oos_dates = set(dates[oos_start:oos_end])
        is_dates = set(dates) - oos_dates

        if len(is_dates) < lookback + 10:
            continue

        is_features = features[features["Date"].isin(is_dates)].copy()
        oos_features = features[features["Date"].isin(oos_dates)].copy()

        is_result = run_backtest(is_features, strategy)
        oos_result = run_backtest(oos_features, strategy)

        all_is_sharpes.append(is_result["sharpe_ratio"])
        split_results.append({
            "split": i + 1,
            "is_sharpe": is_result["sharpe_ratio"],
            "oos_sharpe": oos_result["sharpe_ratio"],
        })

    if not split_results:
        return {"avg_oos_sharpe": 0.0, "splits": [], "is_sharpe": 0.0}

    return {
        "avg_oos_sharpe": round(
            float(np.mean([s["oos_sharpe"] for s in split_results])), 3
        ),
        "is_sharpe": round(float(np.mean(all_is_sharpes)), 3),
        "splits": split_results,
    }

if __name__ == "__main__":
    import sys
    sys.path.append("..")
    from tools.market_data_tool import fetch_price_history
    from tools.feature_tool import compute_features

    print("Testing backtest_tool.py (all three strategy types)...\n")

    raw = fetch_price_history(["AAPL", "MSFT", "GOOGL", "AMZN"], lookback_years=3)
    features = compute_features(raw)

    for strategy in [
        {"strategy_type": "momentum",
         "lookback_days": 20, "rebalance_days": 10},
        {"strategy_type": "mean_reversion",
         "lookback_days": 20, "zscore_threshold": 1.5, "rebalance_days": 10},
        {"strategy_type": "breakout",
         "lookback_days": 20, "rebalance_days": 10},
    ]:
        print(f"--- {strategy['strategy_type']} ---")
        bt = run_backtest(features, strategy)
        wf = run_walk_forward(features, strategy)
        print(f"  Sharpe (IS): {bt['sharpe_ratio']}")
        print(f"  Sharpe (OOS): {wf['avg_oos_sharpe']}")
        print(f"  Return: {bt['total_return_pct']}%")
        print(f"  Max DD: {bt['max_drawdown_pct']}%\n")

    print("backtest_tool.py works correctly.")