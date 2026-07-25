"""
WHAT IT DOES (MVP scope):
1. Uses the LLM to parse the user's query into structured fields.
2. Uses a STATIC ticker list from config.py.
3. Fetches REAL price history via yfinance.
4. Fills placeholders for research_context, macro_news, portfolio_context.
5. Writes everything into state and returns it.
"""

import sys
import os
import re
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import config
from llm_client import call_llm
from tools.market_data_tool import fetch_price_history
from tools.rag_tool import retrieve
from tools.screener_tool import fetch_tickers

def _parse_query_with_llm(user_query: str, session_id: str) -> dict:
    prompt = f"""You are extracting information from a trading research query.
    Query: "{user_query}"
    Answer the following three questions about the query above:
    1. What sector? Choose EXACTLY one from this list or write NONE:
        Technology, Healthcare, Energy, Financial Services, Consumer Cyclical,
        Consumer Defensive, Industrials, Communication Services, Basic Materials,
        Real Estate, Utilities
    2. What strategy type is mentioned? Write exactly one of: momentum, mean_reversion, breakout, NONE
    3. What market regime is mentioned? Write exactly one of: low_volatility, high_volatility, NONE
    4. What market cap size? Choose one: micro, small, mid, large, mega, NONE
    5. What country or region? Write ONLY the 2-letter ISO code from this list:
        us, in, gb, de, fr, jp, ca, au, cn, br, sg, hk, kr, it, es, nl, se, ch, no, dk
        If multiple: comma-separated (e.g. us,in or de,fr).
        If not mentioned: write us.
        Do NOT write the full country name. Write only the 2-letter code.
    Example of Response Format:
    SECTOR: Technology
    STRATEGY_HINT: momentum
    REGIME_HINT: low_volatility
    MARKET_CAP: mid
    REGION: us
    Your answer:"""

    response_text = call_llm(
        prompt=prompt,
        session_id=session_id,
        agent_name="query_data_agent",
        max_tokens=500,
        system="You are an information extractor. Output only the five requested lines. No preamble or explanation.",
    )

    #print(f"  DEBUG: {repr(response_text)}")

    sector_candidates = []
    strategy_candidates = []
    regime_candidates = []
    market_cap_candidates = []
    region_candidates = []

    for line in response_text.strip().splitlines():
        line = line.strip().replace("**", "").replace("`", "")

        if "SECTOR:" in line.upper():
            val = line.split(":", 1)[-1].strip()
            val = val.replace('"', '').replace("'", '')
            val = val.split("(")[0].split(".")[0].strip().title()
            valid_sectors = {
                "Technology", "Healthcare", "Energy", "Financial Services",
                "Consumer Cyclical", "Consumer Defensive", "Industrials",
                "Communication Services", "Basic Materials", "Real Estate",
                "Utilities"
            }
            if val in valid_sectors:
                sector_candidates.append(val)

        elif "STRATEGY_HINT:" in line.upper() or "STRATEGY HINT:" in line.upper():
            val = line.split(":", 1)[-1].strip().lower()
            if "momentum" in val:
                strategy_candidates.append("momentum")
            elif "mean" in val or "reversion" in val:
                strategy_candidates.append("mean_reversion")
            elif "breakout" in val:
                strategy_candidates.append("breakout")

        elif "REGIME_HINT:" in line.upper() or "REGIME HINT:" in line.upper():
            val = line.split(":", 1)[-1].strip().lower()
            if "low" in val:
                regime_candidates.append("low_volatility")
            elif "high" in val:
                regime_candidates.append("high_volatility")

        elif "MARKET_CAP:" in line.upper() or "MARKET CAP:" in line.upper():
            val = line.split(":", 1)[-1].strip().lower()
            if val in ["micro", "small", "mid", "large", "mega"]:
                market_cap_candidates.append(val)

        elif "REGION:" in line.upper():
            val = line.split(":", 1)[-1].strip().lower()
            val = val.replace('"', '').replace("'", '').replace(" ", "")
            val = re.sub(r'[^a-z,]', '', val)
            if val and val != "none" and len(val) <= 8:
                region_candidates.append(val)
    sector_val = sector_candidates[-1] if sector_candidates else None
    strategy_val = strategy_candidates[-1] if strategy_candidates else None
    regime_val = regime_candidates[-1] if regime_candidates else None
    market_cap_val = market_cap_candidates[-1] if market_cap_candidates else "mid"
    region_val = region_candidates[-1] if region_candidates else "us"

    return {
        "sector": sector_val,
        "strategy_hint": strategy_val,
        "regime_hint": regime_val,
        "market_cap": market_cap_val,
        "region": region_val
    }


def run_query_data_agent(state):
    print("[Query & Data Agent] parsing query...")
    parsed = _parse_query_with_llm(state.user_query, state.session_id)
    print(f"  sector: {parsed['sector']}")
    print(f"  strategy_hint: {parsed['strategy_hint']}")
    print(f"  regime_hint: {parsed['regime_hint']}")
    print(f"  market_cap: {parsed['market_cap']}")
    print(f"  region: {parsed['region']}")

    state.sector = parsed["sector"]
    state.market_cap_hint = parsed["market_cap"]
    state.strategy_hint = parsed["strategy_hint"]

    if parsed["sector"]:
        print(f"[Query & Data Agent] resolving tickers via screener...")
        state.tickers = fetch_tickers(
            sector=parsed["sector"].title() if parsed["sector"] else None,
            market_cap_hint=parsed["market_cap"],
            region=parsed["region"],
        )
    else:
        print(f"[Query & Data Agent] no sector detected, using default tickers")
        state.tickers = config.DEFAULT_TICKERS

    print(f"  tickers: {state.tickers}")

    print("[Query & Data Agent] fetching price history...")
    state.market_data = fetch_price_history(
        tickers=state.tickers,
        lookback_years=config.LOOKBACK_YEARS,
    )
    print(f"  fetched {len(state.market_data)} rows")

    print("[Query & Data Agent] retrieving research context via RAG...")
    rag_query = (
        f"{parsed['strategy_hint'] or 'momentum'} strategy "
        f"{parsed['regime_hint'] or ''} "
        f"{parsed['sector'] or ''} stocks"
    ).strip()
    state.research_context = retrieve(rag_query, n_results=4)
    print(f"  retrieved {len(state.research_context)} chars of context")

    state.macro_news = (
        f"[PLACEHOLDER] Recent news for the "
        f"{parsed['sector'] or 'requested'} sector."
    )
    state.portfolio_context = "[PLACEHOLDER] Existing portfolio holdings."

    print("[Query & Data Agent] done")
    return state


if __name__ == "__main__":
    from state import create_initial_state
    from session import create_session_id

    print("Testing query_data_agent.py...\n")

    print("Testing query_data_agent.py (Phase 2b)...\n")

    queries = [
        "Is there a viable momentum strategy for mid-cap tech stocks in the US?",
        "Find a mean-reversion strategy for large-cap healthcare stocks in India",
        "Momentum strategy for technology stocks in Germany and France",
    ]

    for query in queries:
        print(f"\n{'='*50}")
        print(f"Query: {query}")
        print('='*50)
        sid = create_session_id()
        test_state = create_initial_state(user_query=query, session_id=sid)
        result = run_query_data_agent(test_state)
        print(f"tickers: {result.tickers}")
        print(f"rows: {len(result.market_data)}")