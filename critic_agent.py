"""
WHY THIS STAYS STANDALONE:
If the Evaluation agent both ran the backtest AND judged whether
it passed, there'd be no real check. A separate Critic with veto
power is what makes this system meaningful rather than decorative.

HOW THE DECISION WORKS:
1. Check real computed numbers against config thresholds (no LLM).
2. If numbers fail — reject immediately, no LLM needed.
3. If numbers pass — ask the LLM to write a clear approval summary.
4. Either way, write verdict + feedback into state.

MVP: checks walk-forward Sharpe only.
Phase 2: adds drawdown, correlation, turnover checks.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config
from llm_client import call_llm

def _check_thresholds(backtest_results: dict, walk_forward_results: dict) -> tuple:
    failures = []
    oos_sharpe = walk_forward_results.get("avg_oos_sharpe", 0.0)
    is_sharpe = walk_forward_results.get("is_sharpe", 0.0)

    if oos_sharpe < config.MIN_WALK_FORWARD_SHARPE:
        failures.append(
            f"Out-of-sample Sharpe ({oos_sharpe}) is below minimum"
            f"threshold ({config.MIN_WALK_FORWARD_SHARPE})"
        )

    if is_sharpe > 0:
        degradation_pct = ((is_sharpe - oos_sharpe) / is_sharpe) * 100
        if degradation_pct > config.MAX_SHARPE_DEGRADATION_PCT:
            failures.append(
                f"Sharpe degraded {degradation_pct:.1f}% from in-sample"
                f"({is_sharpe}) to out-of-sample ({oos_sharpe}) - "
                f"suggests overfitting (max allowed: {config.MAX_SHARPE_DEGRADATION_PCT}%)"
            )

    passed = len(failures) == 0
    return passed, failures

def _build_feedback_with_llm(
    passed: bool,
    failures: list,
    backtest_results: dict,
    walk_forward_results: dict,
    risk_results: dict,
    strategy: dict,
    session_id: str
) -> str:
    verdict_word = "APPROVED" if passed else "REJECTED"
    failures_text = "\n".join(f"- {f}" for f in failures) if failures else "None"

    prompt = f"""You are a quantitative risk officer reviewing a trading strategy.
    Strategy: {strategy.get('strategy_type','momentum')} with {strategy.get('lookback_days')} day lookback,

    Performance results:
    - In-sample Sharpe: {walk_forward_results.get('is_sharpe')}
    - Out-of-sample Sharpe: {walk_forward_results.get('avg_oos_sharpe')}
    - Total return: {backtest_results.get('total_return_pct')}%
    - Max drawdown: {backtest_results.get('max_drawdown_pct')}%
    - Avg correlation between holdings: {risk_results.get('avg_correlation')}
    - Number of holdings: {risk_results.get('num_holdings')}
    
    Decision: {verdict_word}
    Failure reasons: {failures_text}

    Write a 2-3 sentence feedback summary explaining this decision.
    Be specific about the numbers. If rejected, suggest one concrete improvement.
    If approved, note any remaining concerns to monitor.
    
    Your feedback:"""

    response = call_llm(
        prompt=prompt,
        session_id=session_id,
        agent_name="critic_agent",
        max_tokens=300,
        system="You are a quantitative risk officer. Write only your final feedback. Do not explain your reasoning process or use phrases like 'Okay' or 'the user is'. Go directly to the professional assessment.",
    )

    return response.strip() if response.strip() else (
        f"Strategy {verdict_word.lower()}. " + 
        ("; ".join(failures) if failures else "Metrics meet all thresholds.")
    )

def run_critic_agent(state):
    print("[Critic Agent] checking thresholds...")
    passed, failures = _check_thresholds(state.backtest_results, state.walk_forward_results)
    if failures:
        for f in failures:
            print(f" FAIL: {f}")
    else:
        print(f" All threshold checks passed")
    verdict = "approve" if passed else "reject"
    print(f"[Critic Agent] verdict: {verdict.upper()}")
    print("[Critic Agent] generating feedback...")
    feedback = _build_feedback_with_llm(
        passed=passed,
        failures=failures,
        backtest_results=state.backtest_results,
        walk_forward_results=state.walk_forward_results,
        risk_results=state.risk_results,
        strategy=state.selected_strategy,
        session_id=state.session_id
    )
    state.critic_verdict = verdict
    state.critic_feedback = feedback
    print(f"[Critic Agent] feedback: {feedback}")
    print("[Critic Agent] done")
    return state

if __name__ == "__main__":
    from state import create_initial_state
    from session import create_session_id
    from agents.query_data_agent import run_query_data_agent
    from agents.signal_generation_agent import run_signal_generation_agent
    from agents.evaluation_agent import run_evaluation_agent

    print("Testing critic_agent.py...\n")
    sid = create_session_id()
    test_state = create_initial_state(
        user_query="Is there a viable momentum strategy for mid-cap tech stocks in low-volatility conditions?",
        session_id=sid
    )

    print("(Running Agents 1, 2, and 3 first)\n")
    test_state = run_query_data_agent(test_state)
    test_state = run_signal_generation_agent(test_state)
    test_state = run_evaluation_agent(test_state)

    print("\n(Now running Agent 4)\n")
    result_state = run_critic_agent(test_state)

    print("\n--- Results ---")
    print(f"critic_verdict:  {result_state.critic_verdict}")
    print(f"critic_feedback: {result_state.critic_feedback}")

    assert result_state.critic_verdict in ["approve", "reject"]
    assert result_state.critic_feedback is not None
    assert len(result_state.critic_feedback) > 0

    print("\ncritic_agent.py works correctly.")