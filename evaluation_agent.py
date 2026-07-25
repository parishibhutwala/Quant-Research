"""
WHAT IT DOES:
1. Selects the best candidate strategy from the list Agent 2 produced
   (MVP only has one candidate, so selection is trivial for now).
2. Runs the full backtest on the selected strategy.
3. Runs walk-forward validation to test out-of-sample performance.
4. Computes basic risk metrics (correlation between holdings).
5. Writes all results into state for the Critic agent to judge.

No LLM needed here — this is pure computation via the backtest tool.
The Critic agent is the one that JUDGES these numbers. This agent
just produces them honestly.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import pandas as pd
from tools.backtest_tool import run_backtest, run_walk_forward

def _compute_risk_metrics(features:pd.DataFrame, strategy:dict) -> dict:
    lookback = strategy["lookback_days"]
    price_pivot = features.pivot_table(index="Date", columns="Ticker", values="Close").sort_index()
    momentum = price_pivot.pct_change(periods=lookback)
    latest_scores = momentum.iloc[-1].dropna()
    if len(latest_scores) < 2:
        return {"avg_correlation":0.0, "num_holdings": len(latest_scores)}
    n_pick = max(3, len(latest_scores) // 2)
    top_tickers = latest_scores.nlargest(
        min(n_pick, len(latest_scores))
    ).index.tolist()
    returns = price_pivot[top_tickers].pct_change().dropna()
    corr_matrix = returns.corr()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    avg_corr = upper.stack().mean()
    return {
        "avg_correlation": round(float(avg_corr), 3),
        "num_holdings": len(top_tickers),
        "top_holdings": top_tickers
    }

def run_evaluation_agent(state):
    candidates = state.candidate_strategies
    if len(candidates) > 1:
        print(f"[Evaluation Agent] evaluating {len(candidates)} candidates...")
        best_candidate = None
        best_sharpe = -999
        for candidate in candidates:
            quick_bt = run_backtest(state.features, candidate)
            sharpe = quick_bt["sharpe_ratio"]
            print(f"  {candidate['strategy_type']}: IS Sharpe={sharpe}")
            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_candidate = candidate
        print(f"  selected: {best_candidate['strategy_type']} "
              f"(best IS Sharpe={best_sharpe})")
        state.selected_strategy = best_candidate
    else:
        print("[Evaluation Agent] single candidate, selecting directly...")
        state.selected_strategy = candidates[0]
        print(f"  selected: {state.selected_strategy}")

    print("[Evaluation Agent] running full backtest...")
    bt_results = run_backtest(state.features, state.selected_strategy)
    state.backtest_results = bt_results
    print(f"  in-sample Sharpe:   {bt_results['sharpe_ratio']}")
    print(f"  total return:       {bt_results['total_return_pct']}%")
    print(f"  max drawdown:       {bt_results['max_drawdown_pct']}%")

    print("[Evaluation Agent] running walk-forward validation...")
    wf_results = run_walk_forward(state.features, state.selected_strategy)
    state.walk_forward_results = wf_results
    print(f"  out-of-sample Sharpe (avg): {wf_results['avg_oos_sharpe']}")
    print(f"  in-sample Sharpe (avg):     {wf_results['is_sharpe']}")
    for s in wf_results["splits"]:
        print(f"    Split {s['split']}: IS={s['is_sharpe']}  OOS={s['oos_sharpe']}")

    print("[Evaluation Agent] computing risk metrics...")
    risk_results = _compute_risk_metrics(state.features, state.selected_strategy)
    state.risk_results = risk_results
    print(f"  avg correlation: {risk_results['avg_correlation']}")
    print(f"  num holdings:    {risk_results['num_holdings']}")
    print(f"  top holdings:    {risk_results.get('top_holdings', [])}")

    print("[Evaluation Agent] done")
    return state

if __name__ == "__main__":
    from state import create_initial_state
    from session import create_session_id
    from agents.query_data_agent import run_query_data_agent
    from agents.signal_generation_agent import run_signal_generation_agent

    print("Testing evaluation_agent.py (Phase 2c)...\n")

    sid = create_session_id()
    test_state = create_initial_state(
        user_query="find a good strategy for mid-cap energy stocks",
        session_id=sid,
    )

    test_state = run_query_data_agent(test_state)
    test_state.strategy_hint = None
    test_state = run_signal_generation_agent(test_state)

    print(f"\n(Agent 2 proposed {len(test_state.candidate_strategies)} candidates)")
    print("(Now running Agent 3)\n")
    result_state = run_evaluation_agent(test_state)

    print("\n--- Results ---")
    print(f"selected_strategy: {result_state.selected_strategy['strategy_type']}")
    print(f"backtest sharpe: {result_state.backtest_results['sharpe_ratio']}")
    print(f"walk-forward sharpe: {result_state.walk_forward_results['avg_oos_sharpe']}")
    print(f"avg correlation: {result_state.risk_results['avg_correlation']}")

    assert result_state.selected_strategy is not None
    assert result_state.backtest_results is not None
    assert result_state.walk_forward_results is not None

    print("\nevaluation_agent.py (Phase 2c) works correctly.")
