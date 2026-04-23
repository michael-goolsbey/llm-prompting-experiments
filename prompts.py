# Builds the prompt text used for the sentiment and reasoning experiments.
# Each function returns a fully formatted prompt based on the selected
# prompting technique.

from __future__ import annotations

from config import FEWSHOT_SENTIMENT_EXAMPLES, FEWSHOT_REASONING_EXAMPLES


def build_sentiment_prompt(technique: str, url: str, article_text: str) -> str:
    # Builds a sentiment-classification prompt using the chosen technique,
    # the source URL, and the cleaned article text.
    body = f"URL: {url}\n{article_text}\n\nLabel:"

    if technique == "zero-shot":
        return (
            "Task: Classify the sentiment of the following text as exactly one of: "
            "positive, negative, neutral.\n"
            "Return ONLY the label.\n\n"
            + body
        )

    if technique == "few-shot":
        examples = "\n".join(f"{a}\n{b}\n" for a, b in FEWSHOT_SENTIMENT_EXAMPLES)
        return (
            "Task: Classify the sentiment of a text as exactly one of: "
            "positive, negative, neutral.\n"
            "Return ONLY the label.\n\n"
            "Examples:\n"
            f"{examples}\n"
            + body
        )

    if technique == "cot":
        return (
            "Task: Classify the sentiment of the following text as exactly one of: "
            "positive, negative, neutral.\n"
            "Think step-by-step internally. Then output ONLY the label.\n\n"
            + body
        )

    if technique == "roleplay":
        return (
            "You are the creator of this product reading a customer text/review. "
            "Even if you feel defensive, you must label the sentiment accurately.\n"
            "Classify the sentiment as exactly one of: positive, negative, neutral.\n"
            "Return ONLY the label.\n\n"
            + body
        )

    raise ValueError(f"Unknown technique: {technique!r}")


def build_reasoning_prompt(technique: str, problem: str) -> str:
    # Builds a reasoning prompt using the chosen technique and the problem
    # text supplied to the experiment runner.
    body = f"Problem: {problem}\nAnswer:"

    if technique == "zero-shot":
        return (
            "Task: Solve the following reasoning problem.\n"
            "Return ONLY the final answer (no steps).\n\n"
            + body
        )

    if technique == "few-shot":
        examples = "\n".join(f"{a}\n{b}\n" for a, b in FEWSHOT_REASONING_EXAMPLES)
        return (
            "Task: Solve the reasoning problem.\n"
            "Return ONLY the final answer (no steps).\n\n"
            "Examples:\n"
            f"{examples}\n"
            + body
        )

    if technique == "cot":
        return (
            "Task: Solve the following reasoning problem.\n"
            "Think step-by-step internally. Then provide the final answer "
            "and a 1-sentence explanation.\n\n"
            + body
        )

    if technique == "roleplay":
        return (
            "Role-play as a great detective. You must solve the case with sharp logic.\n"
            "Think step-by-step internally. Then provide the final answer "
            "and a 1-sentence explanation.\n\n"
            + body
        )

    raise ValueError(f"Unknown technique: {technique!r}")
