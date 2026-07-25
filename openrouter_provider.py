"""
OpenRouter implementation of the LLM provider interface.
OpenRouter is a single API that routes to many models (GPT-4,
Claude, Llama, Mistral, etc.) — useful because it has a generous
free tier and doesn't require switching API keys per provider.

REQUIRED ENV VAR: OPENROUTER_API_KEY
Get a free key at: https://openrouter.ai/keys
Set it: $env:OPENROUTER_API_KEY='your-key-here'  (Windows PowerShell)

MODEL: we use "mistralai/mistral-7b-instruct:free" by default —
it's fully free on OpenRouter's free tier, no credits needed.
You can change MODEL_NAME below to any model listed at
https://openrouter.ai/models (look for ones marked "free").
"""

import os
import time
import requests

# Free tier model on OpenRouter — no credits needed.
# Other good free options:
#   "google/gemma-3-27b-it:free"
#   "meta-llama/llama-3.1-8b-instruct:free"
#   "microsoft/phi-3-mini-128k-instruct:free"
MODEL_NAME = "nvidia/nemotron-3-nano-30b-a3b:free"

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"


def _get_api_key() -> str:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is not set.\n"
            "Get a free key at https://openrouter.ai/keys\n"
            "Set it: $env:OPENROUTER_API_KEY='your-key-here'"
        )
    return api_key


def call(
    prompt: str,
    max_tokens: int = 1000,
    system: str = None,
    max_retries: int = 3,
    retry_wait_seconds: int = 5,
) -> tuple:
    api_key = _get_api_key()

    # Build the messages list — system prompt goes first if provided
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        # OpenRouter asks for a site URL and app name in headers —
        # these are optional but good practice to identify your app.
        "HTTP-Referer": "https://github.com/quant-research-platform",
        "X-Title": "Multi Agent Quant Research Platform",
    }

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": max_tokens,
    }

    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(
                OPENROUTER_API_URL,
                headers=headers,
                json=payload,
                timeout=30,  # seconds before giving up on one request
            )

            # Retry on server-side errors (5xx)
            if response.status_code in (503, 429, 500, 502):
                if attempt < max_retries:
                    print(f"  [openrouter] HTTP {response.status_code} on attempt "
                          f"{attempt}/{max_retries} — waiting {retry_wait_seconds}s...")
                    time.sleep(retry_wait_seconds)
                    continue
                else:
                    raise Exception(
                        f"OpenRouter returned HTTP {response.status_code} "
                        f"after {max_retries} attempts: {response.text}"
                    )

            # Raise for any other non-200 response
            response.raise_for_status()

            data = response.json()

            # Extract text from the response
            # OpenRouter follows the OpenAI format:
            # data["choices"][0]["message"]["content"]
            text = ""
            if data.get("choices"):
                text = data["choices"][0].get("message", {}).get("content", "") or ""

            if not text.strip():
                print(f"  [openrouter] WARNING: model returned empty response.")

            # Extract token usage
            usage = data.get("usage", {})
            input_tokens = usage.get("prompt_tokens", 0)
            output_tokens = usage.get("completion_tokens", 0)

            return text, input_tokens, output_tokens

        except requests.exceptions.Timeout:
            last_error = Exception("OpenRouter request timed out after 30s")
            if attempt < max_retries:
                print(f"  [openrouter] timeout on attempt {attempt}/{max_retries} "
                      f"— waiting {retry_wait_seconds}s...")
                time.sleep(retry_wait_seconds)

        except Exception as e:
            last_error = e
            if attempt < max_retries:
                print(f"  [openrouter] error on attempt {attempt}/{max_retries}: {e} "
                      f"— waiting {retry_wait_seconds}s...")
                time.sleep(retry_wait_seconds)
            else:
                raise e

    raise last_error
