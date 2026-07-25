"""
The entry point for the entire pipeline.
Run this file with a research query to get a full analysis.

Usage:
    python main.py
    (edit the QUERY variable below to change the research question)

WHAT THIS DOES:
Runs the five agents in sequence, with a retry loop if the Critic
rejects — exactly the workflow described in the project doc.

    Agent 1 (Query & Data)
        ↓
    Agent 2 (Signal Generation)
        ↓
    Agent 3 (Evaluation)  ←──────────────┐
        ↓                                │
    Agent 4 (Critic)                     │
        ↓                                │
    Agent 5 (Resolution) ── reject ──────┘
        ↓ approve
    Final Report
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from state import create_initial_state
from session import create_session_id, save_session
from audit_logger import print_log
import config

from agents.query_data_agent import run_query_data_agent
from agents.signal_generation_agent import run_signal_generation_agent
from agents.evaluation_agent import run_evaluation_agent
from agents.critic_agent import run_critic_agent
from agents.resolution_agent import run_resolution_agent


# ----------------------------------------------------------------
# CHANGE THIS to ask a different research question
# ----------------------------------------------------------------
QUERY = "Is there a viable momentum strategy for mid-cap tech stocks in low-volatility conditions?"


def run_pipeline(query: str):
    print("=" * 60)
    print("MULTI-AGENT QUANT RESEARCH PLATFORM")
    print("=" * 60)
    print(f"Query: {query}")
    print("=" * 60)

    sid = create_session_id()
    state = create_initial_state(user_query=query, session_id=sid)
    print(f"Session ID: {sid}\n")

    print("\n[PIPELINE] Running Agent 1: Query & Data...")
    state = run_query_data_agent(state)
    save_session(sid, state)

    print("\n[PIPELINE] Running Agent 2: Signal Generation...")
    state = run_signal_generation_agent(state)
    save_session(sid, state)

    while True:
        print("\n[PIPELINE] Running Agent 3: Evaluation...")
        state = run_evaluation_agent(state)
        save_session(sid, state)

        print("\n[PIPELINE] Running Agent 4: Critic...")
        state = run_critic_agent(state)
        save_session(sid, state)

        print("\n[PIPELINE] Running Agent 5: Resolution...")
        state = run_resolution_agent(state)
        save_session(sid, state)

        if state.final_report is not None:
            break

        print(f"\n[PIPELINE] Strategy rejected — re-running evaluation "
              f"(attempt {state.improvement_attempts}/{config.MAX_IMPROVEMENT_RETRIES})")

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\nFINAL REPORT:\n")
    print(state.final_report)

    os.makedirs(config.REPORTS_DIR, exist_ok=True)
    report_path = os.path.join(config.REPORTS_DIR, f"{sid}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Query: {query}\n")
        f.write(f"Session: {sid}\n\n")
        f.write(state.final_report)
    print(f"\nReport saved to: {report_path}")

    print(f"\nAUDIT LOG:")
    print_log(sid)

    return state


if __name__ == "__main__":
    run_pipeline(QUERY)