"""
Gemini implementation of the LLM provider interface.
REQUIRED ENV VAR: GEMINI_API_KEY
Get a free key at: https://aistudio.google.com/apikey
Set it: $env:GEMINI_API_KEY='your-key-here'  (Windows PowerShell)
"""

import os
import time
from google import genai
from google.genai import errors as genai_errors

# Primary model, fallback if primary returns empty
PRIMARY_MODEL = "gemini-2.0-flash"
FALLBACK_MODEL = "gemini-1.5-flash"

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set.\n"
                "Get a free key at https://aistudio.google.com/apikey\n"
                "Set it: $env:GEMINI_API_KEY='your-key-here'"
            )
        _client = genai.Client(api_key=api_key)
    return _client


def _call_model(client, model_name: str, prompt: str, cfg: dict) -> tuple:
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=cfg,
    )
    text = response.text or ""
    input_tokens = response.usage_metadata.prompt_token_count or 0
    output_tokens = response.usage_metadata.candidates_token_count or 0
    return text, input_tokens, output_tokens


def call(
    prompt: str,
    max_tokens: int = 1000,
    system: str = None,
    max_retries: int = 3,
    retry_wait_seconds: int = 5,
) -> tuple:
    """
    Makes a Gemini API call.
    Returns (response_text, input_tokens, output_tokens).
    Retries on 503. Falls back to gemini-1.5-flash on empty response.
    """
    client = _get_client()

    cfg = {"max_output_tokens": max_tokens}
    if system:
        cfg["system_instruction"] = system

    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            text, input_tokens, output_tokens = _call_model(
                client, PRIMARY_MODEL, prompt, cfg
            )

            # If primary returns empty, try fallback once
            if not text.strip():
                print(f"  [gemini] {PRIMARY_MODEL} returned empty — trying {FALLBACK_MODEL}...")
                text, input_tokens, output_tokens = _call_model(
                    client, FALLBACK_MODEL, prompt, cfg
                )

            if not text.strip():
                print(f"  [gemini] WARNING: both models returned empty response.")

            return text, input_tokens, output_tokens

        except genai_errors.ServerError as e:
            last_error = e
            if attempt < max_retries:
                print(f"  [gemini] 503 on attempt {attempt}/{max_retries} "
                      f"— waiting {retry_wait_seconds}s...")
                time.sleep(retry_wait_seconds)
            else:
                print(f"  [gemini] 503 after {max_retries} attempts — giving up.")

        except Exception as e:
            raise e

    raise last_error
