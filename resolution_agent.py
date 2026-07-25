"""
TWO PATHS, ONE AGENT:
- REJECT path: reads the Critic's specific feedback, revises the
  strategy's parameters, increments the retry counter, returns
  state so the pipeline can loop back to Evaluation.
- APPROVE path: writes the final research report memo combining
  performance metrics, risk caveats, and the RAG context from
  Agent 1.

These are mutually exclusive paths through the same "wrap things
up" responsibility, so one agent handling both makes sense.

RETRY GUARD: checks improvement_attempts against
config.MAX_IMPROVEMENT_RETRIES before looping. If exhausted,
reports failure honestly rather than looping forever.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import config
from llm_client import call_llm

def _revise_strategy_with_llm(
    strategy: dict,
    critic_feedback: str,
    attempt: int,
    session_id: str
) -> dict:
    prompt = f"""You are a quantitative analyst improving a rejected trading strategy.
    Current strategy parameters:
    - lookback_days: {strategy['lookback_days']}
    - rebalance_days: {strategy['rebalance_days']}
    Critic's rejection feedback: {critic_feedback}
    This is improvement attempt {attempt} of {config.MAX_IMPROVEMENT_RETRIES}.
    
    Based on the feedback, propose revised parameters.
    Common fixes:
    - If overfitting: increase lookback_days to reduce sensitivity.
    - If high drawdown: decrease lookback_days and rebalance more frequently.
    - If concentration risk: the strategy will automatically diversify with different params

    Reply with EXACTLY these three lines using real numbers (Example):
    LOOKBACK_DAYS: 30
    REBALANCE_DAYS: 10
    REASONING: Increased lookback reduces overfitting to short-term noise.

    You revised parameters:"""

    response = call_llm(
        prompt=prompt,
        session_id=session_id,
        agent_name="resolution_agent",
        max_tokens=300,
        system="You are a quantitative analyst. Output only the three requested lines. No preamble, no explanation.",
    )

    import re
    revised = dict(strategy)
    for line in response.strip().splitlines():
        line = line.strip().replace("**","").replace("`","")
        if "LOOKBACK_DAYS:" in line.upper():
            numbers = re.findall(r"\d+", line.split(":",1)[-1])
            if numbers:
                val = int(numbers[0])
                if 10 <= val <= 60:
                    revised["lookback_days"] = val
        elif "REBALANCE_DAYS:" in line.upper():
            numbers = re.findall(r"\d+", line.split(":",1)[-1])
            if numbers:
                val = int(numbers[0])
                if 5 <= val <= 20:
                    revised["rebalance_days"] = val
        elif "REASONING:" in line.upper():
            val = line.split(":",1)[-1].strip()
            if val and "<" not in val and len(val) > 10:
                revised["reasoning"] = val
    return revised

def _write_report(state, session_id: str) -> str :
    splits_text = ""
    for s in state.walk_forward_results.get("splits",[]):
        splits_text += f" Split {s['split']}: IS Sharpe={s['is_sharpe']}, OOS Sharpe={s['oos_sharpe']}\n"
    
    prompt = f"""You are writing a quantitative research memo for a trading strategy.
    Reasearch query: "{state.user_query}" 
    Strategy: {state.selected_strategy.get('strategy_type')} momentum
    - Lookback: {state.selected_strategy.get('lookback_days')} days
    - Rebalance: {state.selected_strategy.get('rebalance_days')} days
    - Regime: {state.regime}
    
    Performance:
    - In-sample Sharpe: {state.walk_forward_results.get('is_sharpe')}
    - Out-of-sample Sharpe: {state.walk_forward_results.get('avg_oos_sharpe')}
    - Total return: {state.backtest_results.get('total_return_pct')}%
    - Max Drawdown: {state.backtest_results.get('max_drawdown_pct')}%
    - Walk-forward splits: {splits_text}
    Risk:
    - Holdings: {state.risk_results.get('top_holdings')}
    - Avg Correlation: {state.risk_results.get('avg_correlation')}
    
    Critic verdict: {state.critic_verdict.upper()}
    Critic notes: {state.critic_feedback}
    
    Research context: {state.research_context}

    Write a concise research memo (3-4 paragraphs) covering:
    1. Strategy summary and detected regime
    2. Performance results with key metrics
    3. Risk assessment and walk-forward validation findings
    4. Final recommendation with any caveats
    
    Your memo:"""

    response = call_llm(
        prompt=prompt,
        session_id=session_id,
        agent_name="resolution_agent",
        max_tokens=1200,
        system="You are a quantitative research analyst writing a professional memo. Write only the memo content. No preamble.",
    )

    if not response.strip():
        return{
            f"RESEARCH MEMO\n\n"
            f"Query: {state.user_query}\n"
            f"Strategy: {state.selected_strategy}\n"
            f"Verdict: {state.critic_verdict.upper()}\n"
            f"In-sample Sharpe: {state.walk_forward_results.get('is_sharpe')}\n"
            f"Out-of-sample Sharpe: {state.walk_forward_results.get('avg_oos_sharpe')}\n"
            f"Feedback: {state.critic_feedback}\n"
        }
    return response.strip()

def run_resolution_agent(state):
    if state.critic_verdict == "reject":
        if state.improvement_attempts >= config.MAX_IMPROVEMENT_RETRIES:
            print(f"[Resolution Agent] retry cap reached "
                  f"({config.MAX_IMPROVEMENT_RETRIES}/{config.MAX_IMPROVEMENT_RETRIES})")
            print("[Resolution Agent] writing failure report...")
            state.final_report = (
                f"RESEARCH MEMO — STRATEGY NOT VIABLE\n\n"
                f"Query: {state.user_query}\n\n"
                f"After {config.MAX_IMPROVEMENT_RETRIES} improvement attempts, "
                f"no strategy meeting the quality thresholds was found.\n\n"
                f"Last critic feedback: {state.critic_feedback}"
            )
            return state
        
        state.improvement_attempts += 1
        print(f"[Resolution Agent] reject path — "
              f"attempt {state.improvement_attempts}/{config.MAX_IMPROVEMENT_RETRIES}")
        print(f"[Resolution Agent] revising based on: {state.critic_feedback}")
        revised = _revise_strategy_with_llm(
            strategy=state.selected_strategy,
            critic_feedback=state.critic_feedback,
            attempt=state.improvement_attempts,
            session_id=state.session_id,
        )
        print(f"[Resolution Agent] revised strategy: {revised}")

        state.candidate_strategies = [revised]
        state.selected_strategy = None
        state.backtest_results = None
        state.walk_forward_results = None
        state.risk_results = None
        state.critic_verdict = None
        state.critic_feedback = None

        print("[Resolution Agent] done - ready for re-evaluation")
    else:
        print("[Resolution Agent] approve path - writing final report...")
        state.final_report = _write_report(state, state.session_id)
        print(f"[Resolution Agent] report written")
        print(f"\n{'='*60}\n")
        print(state.final_report)
        print(f"\n{'='*60}\n")
    print("[Resolution Agent] done")
    return state

if __name__ == "__main__":
    from state import create_initial_state
    from session import create_session_id
    from agents.query_data_agent import run_query_data_agent
    from agents.signal_generation_agent import run_signal_generation_agent
    from agents.evaluation_agent import run_evaluation_agent
    from agents.critic_agent import run_critic_agent

    print("Testing resolution_agent.py...\n")

    sid = create_session_id()
    test_state = create_initial_state(
        user_query="Is there a viable momentum strategy for mid-cap tech stocks in low-volatility conditions?",
        session_id=sid,
    )

    print("(Running Agents 1, 2, 3, and 4 first)\n")
    test_state = run_query_data_agent(test_state)
    test_state = run_signal_generation_agent(test_state)
    test_state = run_evaluation_agent(test_state)
    test_state = run_critic_agent(test_state)

    print(f"\n(Critic verdict was: {test_state.critic_verdict})")
    print("(Now running Agent 5)\n")
    result_state = run_resolution_agent(test_state)

    print("\n--- Results ---")
    print(f"improvement_attempts: {result_state.improvement_attempts}")

    if result_state.final_report is not None:
        print(f"final_report: written ({len(result_state.final_report)} chars)")
        assert len(result_state.final_report) > 0
    else:
        print("verdict was reject — state reset for re-evaluation loop")
        assert result_state.candidate_strategies is not None
        assert result_state.backtest_results is None

    print("\nresolution_agent.py works correctly.")
