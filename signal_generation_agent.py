"""
WHAT IT DOES (MVP scope, momentum-only):
1. Calls the feature tool to compute momentum/volatility features
   on the price data Agent 1 already fetched (pure math, no LLM).
2. Calls the feature tool to detect the current regime (pure math,
   grounded in real volatility percentiles — not an LLM guess).
3. Asks the LLM to propose a momentum strategy's specific parameters
   (lookback window, rebalance frequency) given that regime.
4. Writes features, regime, and the candidate strategy into state.

Phase 2 adds mean-reversion and breakout reasoning alongside
momentum — this MVP version only ever proposes momentum strategies.
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from llm_client import call_llm
from tools.feature_tool import compute_features, detect_regime
import re


def _propose_momentum(regime: str, session_id: str) -> dict:
    prompt = f"""You are a quantitative analyst proposing parameters for a momentum trading strategy.
    Current market regime: {regime}

    Momentum buys assets with strong recent returns, betting the trend continues.
    Parameters:
    - lookback_days: how many past trading days define momentum (integer between 10 and 60)
    - rebalance_days: how often the portfolio rebalances (integer between 5 and 20)

    Guidelines:
    - low_volatility regime: use LONGER lookback (40-60) and LESS frequent rebalancing (15-20)
    - high_volatility regime: use SHORTER lookback (10-25) and MORE frequent rebalancing (5-10)

    Reply with ONLY these three lines using real numbers (Example):
    LOOKBACK_DAYS: 45
    REBALANCE_DAYS: 15
    REASONING: Low volatility allows momentum trends to persist longer.

    Your three lines for regime "{regime}":"""

    response = call_llm(
        prompt=prompt,
        session_id=session_id,
        agent_name="signal_generation_agent",
        max_tokens=400,
        system="You are a quantitative analyst. Output only the three requested lines. No preamble, no explanation of your reasoning.",
    )

    #Sprint(f"  DEBUG signal: {repr(response_text)}")

    strategy = {
        "strategy_type": "momentum",
        "lookback_days": 20,
        "rebalance_days": 10,
        "reasoning": "default momentum parameters (could not parse LLM response)",
    }

    candidates = {"lookback_days": [], "rebalance_days": [], "reasoning": []}
    for line in response.strip().splitlines():
        line = line.strip().replace("**", "").replace("`", "")
        if "LOOKBACK_DAYS:" in line.upper():
            nums = re.findall(r"\d+", line.split(":", 1)[-1])
            if nums and 10 <= int(nums[0]) <= 60:
                candidates["lookback_days"].append(int(nums[0]))
        elif "REBALANCE_DAYS:" in line.upper():
            nums = re.findall(r"\d+", line.split(":", 1)[-1])
            if nums and 5 <= int(nums[0]) <= 20:
                candidates["rebalance_days"].append(int(nums[0]))
        elif "REASONING:" in line.upper():
            val = line.split(":", 1)[-1].strip()
            if val and "<" not in val and len(val) > 10:
                candidates["reasoning"].append(val)

    if candidates["lookback_days"]:
        strategy["lookback_days"] = candidates["lookback_days"][-1]
    if candidates["rebalance_days"]:
        strategy["rebalance_days"] = candidates["rebalance_days"][-1]
    if candidates["reasoning"]:
        strategy["reasoning"] = candidates["reasoning"][-1]
    return strategy

def _propose_mean_reversion(regime: str, session_id: str) -> dict:
    prompt = f"""You are a quantitative analyst proposing mean-reversion strategy parameters. 
    Current market regime: {regime}
    
    Mean-reversion buys assets that have fallen significantly below their average,
    betting the price will return toward the mean.
    Parameters:
    - lookback_days: rolling window to compute the mean (integer 10-60)
    - zscore_threshold: how many standard deviation below mean triggers a buy (1.0-3.0)
    - rebalance_days: how often to rebalance (integer 5-20)
    
    Guidelines:
    - low_volatility: longer lookback (30-60), moderate threshold (1.5-2.0)
    - high_volatility: shorter lookback (10-25), higher threshold (2.0-3.0)
    
    Respond with exactly four lines (Example):
    LOOKBACK_DAYS: 30
    ZSCORE_THRESHOLD: 1.5
    REBALANCE_DAYS: 10
    REASONING: Moderate lookback captures stable mean in low volatility.
    
    Your answer for regime "{regime}" : """

    response = call_llm(
        prompt=prompt,
        session_id=session_id,
        agent_name="signal_generation_agent",
        max_tokens=400,
        system="You are a quantitative analyst. Output only the four requested lines.",
    )

    strategy = {
        "strategy_type": "mean_reversion",
        "lookback_days": 20,
        "zscore_threshold": 1.5,
        "rebalance_days": 10,
        "reasoning": "default mean-reversion parameters",
    }

    candidates = {
        "lookback_days": [], "zscore_threshold": [],
        "rebalance_days":[], "reasoning":[]
    }
    
    for line in response.strip().splitlines():
        line = line.strip().replace("**","").replace("`","")
        if "LOOKBACK_DAYS:" in line.upper():
            nums = re.findall(r"\d+", line.split(":", 1)[-1])
            if nums and 10 <= int(nums[0]) <= 60:
                candidates["lookback_days"].append(int(nums[0]))
        elif "ZSCORE_THRESHOLD:" in line.upper():
            nums = re.findall(r"\d+\.?\d*", line.split(":", 1)[-1])
            if nums and 1.0 <= float(nums[0]) <= 3.0:
                candidates["zscore_threshold"].append(float(nums[0]))
        elif "REBALANCE_DAYS:" in line.upper():
            nums = re.findall(r"\d+", line.split(":", 1)[-1])
            if nums and 5 <= int(nums[0]) <= 20:
                candidates["rebalance_days"].append(int(nums[0]))
        elif "REASONING:" in line.upper():
            val = line.split(":", 1)[-1].strip()
            if val and "<" not in val and len(val) > 10:
                candidates["reasoning"].append(val)

    if candidates["lookback_days"]:
        strategy["lookback_days"] = candidates["lookback_days"][-1]
    if candidates["zscore_threshold"]:
        strategy["zscore_threshold"] = candidates["zscore_threshold"][-1]
    if candidates["rebalance_days"]:
        strategy["rebalance_days"] = candidates["rebalance_days"][-1]
    if candidates["reasoning"]:
        strategy["reasoning"] = candidates["reasoning"][-1]

    return strategy

def _propose_breakout(regime: str, session_id: str) -> dict:
    prompt = f"""You are a quantitative analyst proposing breakout strategy parameters.
    Current market regime: {regime}

    Breakout buys when price rises above its recent high range, betting the upward
    move continues after breaking resistance.
    Parameters:
    - lookback_days: how many days define the recent high range (integer 10-60)
    - rebalance_days: how often to rebalance (integer 5-20)

    Guidelines:
    - low_volatility: longer lookback (30-60), less frequent rebalance (10-20)
    - high_volatility: shorter lookback (10-25), more frequent rebalance (5-10)

    Respond with exactly three lines:
    LOOKBACK_DAYS: 30
    REBALANCE_DAYS: 10
    REASONING: Longer lookback defines a more meaningful resistance level.

    Your answer for regime "{regime}":"""

    response = call_llm(
        prompt=prompt,
        session_id=session_id,
        agent_name="signal_generation_agent",
        max_tokens=400,
        system="You are a quantitative analyst. Output only the three requested lines.",
    )

    strategy = {
        "strategy_type": "breakout",
        "lookback_days": 20,
        "rebalance_days": 10,
        "reasoning": "default breakout parameters",
    }

    candidates = {"lookback_days": [], "rebalance_days": [], "reasoning": []}
    for line in response.strip().splitlines():
        line = line.strip().replace("**", "").replace("`", "")
        if "LOOKBACK_DAYS:" in line.upper():
            nums = re.findall(r"\d+", line.split(":", 1)[-1])
            if nums and 10 <= int(nums[0]) <= 60:
                candidates["lookback_days"].append(int(nums[0]))
        elif "REBALANCE_DAYS:" in line.upper():
            nums = re.findall(r"\d+", line.split(":", 1)[-1])
            if nums and 5 <= int(nums[0]) <= 20:
                candidates["rebalance_days"].append(int(nums[0]))
        elif "REASONING:" in line.upper():
            val = line.split(":", 1)[-1].strip()
            if val and "<" not in val and len(val) > 10:
                candidates["reasoning"].append(val)

    if candidates["lookback_days"]:
        strategy["lookback_days"] = candidates["lookback_days"][-1]
    if candidates["rebalance_days"]:
        strategy["rebalance_days"] = candidates["rebalance_days"][-1]
    if candidates["reasoning"]:
        strategy["reasoning"] = candidates["reasoning"][-1]

    return strategy


def run_signal_generation_agent(state):
    print("[Signal Generation Agent] computing features...")
    state.features = compute_features(state.market_data)
    print(f"  computed features for {state.features['Ticker'].nunique()} tickers")

    print("[Signal Generation Agent] detecting regime...")
    state.regime = detect_regime(state.features)
    print(f"  detected regime: {state.regime}")

    strategy_hint = getattr(state, "strategy_hint", None)
    if not strategy_hint and hasattr(state, "research_context"):
        pass
    hint = None
    if hasattr(state, "sector"):
        pass
    hint = getattr(state, "strategy_hint", None)

    print(f"[Signal Generation Agent] strategy hint: {hint}")
    print("[Signal Generation Agent] proposing strategy candidates...")

    if hint == "momentum":
        candidates = [_propose_momentum(state.regime, state.session_id)]
        print(f"  proposing momentum only (hint from query)")

    elif hint == "mean_reversion":
        candidates = [_propose_mean_reversion(state.regime, state.session_id)]
        print(f"  proposing mean_reversion only (hint from query)")

    elif hint == "breakout":
        candidates = [_propose_breakout(state.regime, state.session_id)]
        print(f"  proposing breakout only (hint from query)")

    else:
        print("  no strategy hint — proposing all three candidates")
        candidates = [
            _propose_momentum(state.regime, state.session_id),
            _propose_mean_reversion(state.regime, state.session_id),
            _propose_breakout(state.regime, state.session_id),
        ]

    for c in candidates:
        print(f"  candidate: {c}")

    state.candidate_strategies = candidates
    print("[Signal Generation Agent] done")
    return state


if __name__ == "__main__":
    from state import create_initial_state, ResearchState
    from session import create_session_id
    from agents.query_data_agent import run_query_data_agent

    print("Testing signal_generation_agent.py (Phase 2c)...\n")

    # Test 1: momentum hint
    print("=" * 50)
    print("Test 1: momentum hint")
    sid = create_session_id()
    test_state = create_initial_state(
        user_query="momentum strategy for mid-cap tech stocks",
        session_id=sid,
    )
    test_state = run_query_data_agent(test_state)
    test_state.strategy_hint = "momentum"
    result = run_signal_generation_agent(test_state)
    print(f"candidates: {[c['strategy_type'] for c in result.candidate_strategies]}")
    assert len(result.candidate_strategies) == 1
    assert result.candidate_strategies[0]["strategy_type"] == "momentum"

    # Test 2: mean_reversion hint
    print("\n" + "=" * 50)
    print("Test 2: mean_reversion hint")
    sid2 = create_session_id()
    test_state2 = create_initial_state(
        user_query="mean reversion strategy for healthcare stocks",
        session_id=sid2,
    )
    test_state2 = run_query_data_agent(test_state2)
    test_state2.strategy_hint = "mean_reversion"
    result2 = run_signal_generation_agent(test_state2)
    print(f"candidates: {[c['strategy_type'] for c in result2.candidate_strategies]}")
    assert len(result2.candidate_strategies) == 1
    assert result2.candidate_strategies[0]["strategy_type"] == "mean_reversion"

    # Test 3: no hint — all three proposed
    print("\n" + "=" * 50)
    print("Test 3: no strategy hint — all three proposed")
    sid3 = create_session_id()
    test_state3 = create_initial_state(
        user_query="find me a good strategy for energy stocks",
        session_id=sid3,
    )
    test_state3 = run_query_data_agent(test_state3)
    test_state3.strategy_hint = None
    result3 = run_signal_generation_agent(test_state3)
    print(f"candidates: {[c['strategy_type'] for c in result3.candidate_strategies]}")
    assert len(result3.candidate_strategies) == 3

    print("\nsignal_generation_agent.py (Phase 2c) works correctly.")