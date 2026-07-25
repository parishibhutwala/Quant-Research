"""
Every agent in this system receives the SAME "state" object, reads
what it needs from it, does its work, then writes results back in.
Think of it as a clipboard passed down an assembly line.
"""

from typing import Optional, Literal
from pydantic import BaseModel, Field
import pandas as pd

class ResearchState(BaseModel):
    model_config = {"arbitrary_types_allowed": True, "validate_assignment": True}

    # Input
    user_query: str
    session_id: str

    # Query & data agent
    sector: Optional[str] = None
    market_cap_range: Optional[tuple] = None
    market_cap_hint: Optional[str] = None
    tickers: Optional[list[str]] = None
    market_data: Optional[pd.DataFrame] = None
    research_context: Optional[str] = None
    macro_news: Optional[str] = None
    portfolio_context: Optional[str] = None
    strategy_hint: Optional[str] = None

    # Signal Generation Agent
    features: Optional[pd.DataFrame] = None
    regime: Optional[str] = None
    candidate_strategies: Optional[list[dict]] = None

    # Evaluation agent
    selected_strategy: Optional[dict] = None
    backtest_results: Optional[dict] = None
    walk_forward_results: Optional[dict] = None
    risk_results: Optional[dict] = None

    # Critic agent
    critic_verdict: Optional[Literal["approve", "reject"]] = None
    critic_feedback: Optional[str] = None

    # Resolution agent
    improvement_attempts: int = 0
    final_report: Optional[str] = None

    # Supervisor
    routing_history: list[str] = Field(default_factory=list)
    total_steps: int = 0

def create_initial_state(user_query: str, session_id:str) -> ResearchState:
    return ResearchState(user_query=user_query, session_id=session_id)

if __name__ == "__main__":
    print("Testing state.py...\n")

    test_state = create_initial_state("test query", "test-session-123")
    print("1. Created initial state:")
    for field_name, value in test_state.model_dump().items():
        print(f"{field_name}: {value}")

    print(f"\n2. Dot-notation access: test_state.user_query = '{test_state.user_query}'")

    test_state.critic_verdict = "reject"
    print(f"3. Set critic_verdict = 'reject' - accepted. Value: {test_state.critic_verdict}")

    print("\n4. Attempting to set critic_verdict = 'maybe' (shoulf fail)...")
    try:
        test_state.critic_verdict = "maybe"
        print("ERROR: this should not have been allowed!")
    except Exception as e:
        print(f"Correctly rejected. Pydantic error:\n {e}")

    print("\nState.py works correctly - validation is active.")
