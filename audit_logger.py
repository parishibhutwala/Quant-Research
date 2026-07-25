"""
Logs every agent action during a research session: which agent ran,
when, and what it decided. This is what lets you answer "why did
this happen" after the fact.

WHY A SEPARATE FILE FROM session.py:
session.py stores STATE — "what is currently true" (one snapshot,
overwritten each save). This file stores a LOG — "what happened,
in order" (a growing list of events, never overwritten, only
appended to). They're different kinds of data and shouldn't share
a file.

FORMAT: JSONL (JSON Lines) — one JSON object per line. This makes
appending a new entry simple (just add a line) and makes the file
readable line-by-line without loading the whole thing into memory.
"""

import json
import os
from datetime import datetime, timezone
import config

AUDIT_LOGS_DIR = "data/audit_logs"

def _log_file_path(session_id: str) -> str:
    return os.path.join(AUDIT_LOGS_DIR, f"{session_id}.jsonl")

def log_event(
    session_id: str,
    agent_name: str,
    action: str,
    decision: str = None,
    extra: dict = None,
) -> None:
    os.makedirs(AUDIT_LOGS_DIR, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "agent_name": agent_name,
        "action": action,
        "decision": decision,
        "extra": extra or {},
    }
    file_path = _log_file_path(session_id)
    with open(file_path, "a") as f:
        f.write(json.dumps(entry) + "\n")

def read_log(session_id: str) -> list[dict]:
    file_path = _log_file_path(session_id)
    if not os.path.exists(file_path):
        return []
    events = []
    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events

def print_log(session_id):
    events = read_log(session_id)
    if not events:
        print(f"No audit log found for session {session_id}")
        return
    print(f"Audit log for session {session_id}:")
    print("-" * 60)
    for i, event in enumerate(events, start=1):
        line = f"{i}. [{event['timestamp']}] {event['agent_name']} - {event['action']}"
        if event["decision"]:
            line += f" (decsion: {event['decision']})"
        print(line)
        if event["extra"]:
            print(f"    extra: {event['extra']}")


if __name__ == "__main__":
    print("Testing audit_logger.py...\n")

    test_session_id = "test-session-audit-demo"

    log_event(test_session_id, "query_data_agent", "started")
    log_event(test_session_id, "query_data_agent", "completed", extra={"tickers_found": 5})
    log_event(test_session_id, "signal_generation_agent", "started")
    log_event(test_session_id, "signal_generation_agent", "completed", extra={"regime": "low_volatility"})
    log_event(test_session_id, "critic_agent", "completed", decision="reject", extra={"reason": "sharpe too low"})
    log_event(test_session_id, "critic_agent", "completed", decision="approve")

    print("1. Logged 6 fake events\n")

    events = read_log(test_session_id)
    print(f"2. Read back {len(events)} events from disk")
    assert len(events) == 6, "Expected exactly 6 events"
    
    print("\n3. Pretty-printed log:\n")
    print_log(test_session_id)

    print("\naudit_logger.py works correctly.")