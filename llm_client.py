# Provides a shared OpenAI API client with retry and backoff logic.
# This is used by both the API demo script and the full experiment runner.

from __future__ import annotations

import os
import random
import time
from typing import Any

import openai
from openai import OpenAI

from config import (
    MODEL,
    TEMPERATURE,
    MAX_TOKENS,
    TIMEOUT_S,
    MAX_RETRIES,
    VERBOSE_RETRIES,
)

# Lists the HTTP status codes that are reasonable to retry automatically.
_TRANSIENT_STATUS_CODES = {408, 409, 429}


def query_llm(prompt: str, **kwargs: Any) -> tuple[str, dict[str, Any], float]:
    # Sends a prompt to the OpenAI Responses API and returns the response text,
    # metadata, and request latency.
    #
    # Keyword arguments can override the default settings from config.py,
    # including temperature, max_tokens, model, timeout, retry count, and
    # whether retry messages should be printed.
    temperature: float = float(kwargs.get("temperature", TEMPERATURE))
    max_tokens: int = int(kwargs.get("max_tokens", MAX_TOKENS))
    model: str = str(kwargs.get("model", MODEL))
    timeout_s: float = float(kwargs.get("timeout_s", TIMEOUT_S))
    max_retries: int = int(kwargs.get("max_retries", MAX_RETRIES))
    verbose: bool = bool(kwargs.get("verbose", VERBOSE_RETRIES))

    # Stops immediately if the API key is missing from the environment.
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set.\n"
            'Example: export OPENAI_API_KEY="your_key_here"'
        )

    client = OpenAI(timeout=timeout_s)
    base_delay = 1.0
    last_err: BaseException | None = None

    # Retries transient failures with exponential backoff before giving up.
    for attempt in range(1, max_retries + 1):
        start = time.monotonic()
        try:
            resp = client.responses.create(
                model=model,
                input=prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
            )
            latency_s = time.monotonic() - start

            usage = _extract_usage(resp)
            meta: dict[str, Any] = {
                "model": model,
                "temperature": temperature,
                "max_output_tokens": max_tokens,
                "usage": usage,
            }
            return resp.output_text, meta, latency_s

        except openai.AuthenticationError:
            raise

        except openai.RateLimitError as e:
            last_err = e
            _sleep_backoff(attempt, base_delay, reason="rate limit", verbose=verbose)

        except openai.APIConnectionError as e:
            last_err = e
            _sleep_backoff(attempt, base_delay, reason="connection error", verbose=verbose)

        except openai.APITimeoutError as e:
            last_err = e
            _sleep_backoff(attempt, base_delay, reason="timeout", verbose=verbose)

        except openai.APIStatusError as e:
            status = getattr(e, "status_code", None)
            if status in _TRANSIENT_STATUS_CODES or (status is not None and status >= 500):
                last_err = e
                _sleep_backoff(attempt, base_delay, reason=f"HTTP {status}", verbose=verbose)
            else:
                raise

        if attempt == max_retries:
            raise RuntimeError(
                f"LLM request failed after {max_retries} attempts"
            ) from last_err

    raise RuntimeError("Unexpected retry loop exit")


def _sleep_backoff(
    attempt: int,
    base_delay: float,
    *,
    reason: str,
    verbose: bool,
) -> None:
    # Waits before the next retry using exponential backoff plus a small
    # random jitter, with the total delay capped at 30 seconds.
    delay = base_delay * (2 ** (attempt - 1))
    jitter = random.uniform(0.0, 0.25)
    sleep_s = min(delay + jitter, 30.0)
    if verbose:
        print(f"[retry] attempt {attempt} due to {reason}; sleeping {sleep_s:.2f}s")
    time.sleep(sleep_s)


def _extract_usage(resp: Any) -> dict[str, int | None]:
    # Pulls token usage fields from the API response and returns them in a
    # simple dictionary, filling in total_tokens when possible.
    usage_obj = getattr(resp, "usage", None)
    if usage_obj is None:
        return {"input_tokens": None, "output_tokens": None, "total_tokens": None}

    def _get(obj: Any, key: str) -> Any:
        if isinstance(obj, dict):
            return obj.get(key)
        return getattr(obj, key, None)

    input_t = _get(usage_obj, "input_tokens")
    output_t = _get(usage_obj, "output_tokens")
    total_t = _get(usage_obj, "total_tokens")

    if total_t is None and input_t is not None and output_t is not None:
        total_t = input_t + output_t

    return {
        "input_tokens": _to_int_or_none(input_t),
        "output_tokens": _to_int_or_none(output_t),
        "total_tokens": _to_int_or_none(total_t),
    }


def _to_int_or_none(x: Any) -> int | None:
    # Safely converts a value to an integer when possible and returns None
    # when the value is missing or cannot be converted.
    try:
        return None if x is None else int(x)
    except Exception:
        return None
