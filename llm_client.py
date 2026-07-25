"""
A single wrapper function that every agent uses to call Gemini.

WHY THIS EXISTS AS ITS OWN FILE:
If every agent called the Gemini API directly, token-usage logging
would need to be repeated in five different files — easy to forget
in one of them, hard to keep consistent. By routing every LLM call
through this ONE function, token tracking happens exactly once,
here, and every agent gets it automatically for free.

This file does three things on every call:
  1. Sends the prompt to Gemini
  2. Reads how many input/output tokens were used from the response
  3. Logs that usage to the audit trail, tagged to the session and agent

TO SWITCH PROVIDER:
  Open config.py and change:
    LLM_PROVIDER = "gemini"       <- uses providers/gemini_provider.py
    LLM_PROVIDER = "openrouter"   <- uses providers/openrouter_provider.py
  That's it. No agent files need to change.
"""

import config
import audit_logger


def call_llm(
    prompt: str,
    session_id: str,
    agent_name: str,
    max_tokens: int = 1000,
    system: str = None,
) -> str:
    # Route to the right provider based on config
    provider = config.LLM_PROVIDER.lower().strip()

    if provider == "gemini":
        from providers.gemini_provider import call as provider_call
    elif provider == "openrouter":
        from providers.openrouter_provider import call as provider_call
    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{provider}' in config.py. "
            f"Valid options: 'gemini', 'openrouter'"
        )

    audit_logger.log_event(session_id, agent_name, "llm_call_started",
                           extra={"provider": provider})

    response_text, input_tokens, output_tokens = provider_call(
        prompt=prompt,
        max_tokens=max_tokens,
        system=system,
    )

    audit_logger.log_event(
        session_id,
        agent_name,
        "llm_call_completed",
        extra={
            "provider": provider,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )

    return response_text

if __name__ == "__main__":
    print(f"Testing llm_client.py with provider: '{config.LLM_PROVIDER}'\n")

    test_session_id = "test-session-llm-demo"

    print("1. Sending a small test prompt...")
    result = call_llm(
        prompt="Reply with exactly the word: hello",
        session_id=test_session_id,
        agent_name="test_agent",
        max_tokens=20,
    )
    print(f"2. Response: '{result.strip()}'")

    assert result.strip() != "", "Response was empty — check your API key and model availability"

    events = audit_logger.read_log(test_session_id)
    completed = [e for e in events if e["action"] == "llm_call_completed"]
    usage = completed[-1]["extra"]
    print(f"3. Tokens used — input: {usage['input_tokens']}, output: {usage['output_tokens']}")
    print(f"   Provider used: {usage['provider']}")

    print(f"\nllm_client.py works correctly with '{config.LLM_PROVIDER}' provider.")