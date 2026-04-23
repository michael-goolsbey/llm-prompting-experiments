# Sends a few sample prompts to the OpenAI API and prints the responses.
# Run this first to confirm the API key and connection are working before
# running the full experiment suite.

from __future__ import annotations

import openai

from llm_client import query_llm

DEMO_PROMPTS = [
    "In 2 sentences, explain what WSL is.",
    "Recommend me 5 indie bands.",
    "Write a short Python function that checks if a number is prime.",
]


def main() -> None:
    # Loops through the demo prompts one at a time so the connection can be
    # tested with a few simple API calls.
    for i, prompt in enumerate(DEMO_PROMPTS, start=1):
        print(f"\n=== Prompt {i} ===")
        print(prompt)
        try:
            text, _meta, latency_s = query_llm(prompt, temperature=0.7, max_tokens=200)
            print(f"\n--- Response ({latency_s:.2f}s) ---")
            print(text)
        except openai.AuthenticationError:
            print("Authentication failed — check your OPENAI_API_KEY.")
            raise
        except Exception as e:
            print(f"Error: {e}")
            raise


if __name__ == "__main__":
    main()
