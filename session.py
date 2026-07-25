"""
Handles creating, saving, and loading a research "session" - one
session = one user's research run, identified by unique session_id.

Why this exists: once more than one query can be running, we can't
just keep state in a single Python variable anymore. Each session
needs its own saved state, so two different queries don't collide
and so a session can be resumed or audited later.

Storage: one JSON file per session, saved to data/sessions/
This is intentionally simple - no database needed at this project's scale.
A dataframe field gets specially converted since JSON can;t store it directly.
"""

import json
import os
import uuid
from datetime import datetime, timezone
import pandas as pd

import config

def create_session_id() -> str:
    return str(uuid.uuid4())

def _session_file_path(session_id:str) -> str:
    return os.path.join(config.SESSIONS_DIR, f"{session_id}.json")

def _make_json_safe(state: dict) -> dict:
    safe_state = dict(state)
    for field in ["market_data", "features"]:
        value = safe_state.get(field)
        if isinstance(value, pd.DataFrame):
            safe_state[field] = value.to_dict(orient="records")
            safe_state[f"_{field}_is_dataframe"] = True
        else:
            safe_state[f"_{field}_is_dataframe"] = False
    return safe_state

def _restore_from_json_safe(safe_state: dict) -> dict:
    state = dict(safe_state)
    for field in ["market_data", "features"]:
        flag_key = f"_{field}_is_dataframe"
        if state.pop(flag_key, False):
            state[field] = pd.DataFrame(state[field])
    return state
    
def save_session(session_id: str, state:dict) -> str:
    os.makedirs(config.SESSIONS_DIR, exist_ok=True)
    safe_state = _make_json_safe(state)
    safe_state["_last_saved_at"] = datetime.now(timezone.utc).isoformat()
    file_path = _session_file_path(session_id)
    with open(file_path, "w") as f:
        json.dump(safe_state, f, indent=2, default=str)
    return file_path

def load_session(session_id: str) -> dict:
    file_path = _session_file_path(session_id)
    if not os.path.exists(file_path):
        raise ValueError(f"No saved session found with id: {session_id}")
    with open(file_path, "r") as f:
        safe_state = json.load(f)

    return _restore_from_json_safe(safe_state)

def list_sessions() -> list:
    if not os.path.exists(config.SESSIONS_DIR):
        return []
    return [f.replace(".json", "") for f in os.listdir(config.SESSIONS_DIR) if f.endswith(".json")]

if __name__ == "__main__":
    from state import create_initial_state
    print("Testing session.py...\n")

    sid = create_session_id()
    print(f"1. Created session_id: {sid}")

    test_state = create_initial_state("test query", sid)
    test_state.market_data = pd.DataFrame({
        "Ticker": ["AAPL", "MSFT"],
        "Close": [190.5, 410.2],
    })
    print("2. Build test state with a Dataframe inside it")

    path = save_session(sid, test_state)
    print(f"3. Saved to: {path}")

    loaded = load_session(sid)
    print(f"4. Loaded back. user_query = '{loaded['user_query']}'")
    print(f"market_data type after loading: {type(loaded['market_data'])}")
    print(f"market_data contents:\n{loaded['market_data']}")

    print(f"\n5. All sessions on disk: {list_sessions()}")
    print("\nsession.py works correctly.")