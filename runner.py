# Runs every experiment combination, collects the outputs, and returns the
# finished list of result objects.

from __future__ import annotations

from typing import Dict, List

from config import (
    MODEL, TEMPERATURE, MAX_TOKENS, TIMEOUT_S, MAX_RETRIES,
    VERBOSE_RETRIES, TECHNIQUES,
    SENTIMENT_REVIEW_URLS, REASONING_PROBLEMS,
)
from llm_client import query_llm
from prompts import build_sentiment_prompt, build_reasoning_prompt
from results import RunResult
from scraper import fetch_article_text


def run_all() -> List[RunResult]:
    # Runs all task, technique, and prompt combinations and returns the full
    # set of collected results.
    results: List[RunResult] = []

    # Fetches each article once up front so the sentiment task does not make
    # the same web request repeatedly across techniques.
    print("Fetching article text for sentiment tasks…")
    url_to_text: Dict[str, str] = {}
    for url in SENTIMENT_REVIEW_URLS:
        print(f"  {url}")
        url_to_text[url] = fetch_article_text(url)

    # Runs the 12 sentiment experiments using all techniques and URLs.
    print("\nRunning sentiment experiments…")
    for technique in TECHNIQUES:
        for prompt_id, url in enumerate(SENTIMENT_REVIEW_URLS, start=1):
            print(f"  [{technique}] prompt {prompt_id}")
            full_prompt = build_sentiment_prompt(technique, url, url_to_text[url])

            text, meta, latency_s = query_llm(
                full_prompt,
                model=MODEL,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                timeout_s=TIMEOUT_S,
                max_retries=MAX_RETRIES,
                verbose=VERBOSE_RETRIES,
            )
            usage = meta.get("usage", {})
            results.append(RunResult(
                task="sentiment",
                technique=technique,
                prompt_id=prompt_id,
                full_prompt=full_prompt,
                response_text=text.strip(),
                latency_s=latency_s,
                input_tokens=usage.get("input_tokens"),
                output_tokens=usage.get("output_tokens"),
                total_tokens=usage.get("total_tokens"),
            ))

    # Runs the 12 reasoning experiments using all techniques and problems.
    print("\nRunning reasoning experiments…")
    for technique in TECHNIQUES:
        for prompt_id, problem in enumerate(REASONING_PROBLEMS, start=1):
            print(f"  [{technique}] prompt {prompt_id}")
            full_prompt = build_reasoning_prompt(technique, problem)

            text, meta, latency_s = query_llm(
                full_prompt,
                model=MODEL,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                timeout_s=TIMEOUT_S,
                max_retries=MAX_RETRIES,
                verbose=VERBOSE_RETRIES,
            )
            usage = meta.get("usage", {})
            results.append(RunResult(
                task="reasoning",
                technique=technique,
                prompt_id=prompt_id,
                full_prompt=full_prompt,
                response_text=text.strip(),
                latency_s=latency_s,
                input_tokens=usage.get("input_tokens"),
                output_tokens=usage.get("output_tokens"),
                total_tokens=usage.get("total_tokens"),
            ))

    return results
