# Defines the result structure for each experiment run and formats the final
# report that is printed and written to disk.

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from config import MODEL, TEMPERATURE, MAX_TOKENS, TIMEOUT_S, MAX_RETRIES


@dataclass
class RunResult:
    # Stores the inputs, outputs, and metrics for one LLM request.
    task: str            # "sentiment" or "reasoning"
    technique: str       # "zero-shot", "few-shot", "cot", or "roleplay"
    prompt_id: int       # 1-3 within each task
    full_prompt: str
    response_text: str
    latency_s: float
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    total_tokens: Optional[int]


def redact_sentiment_prompt(full_prompt: str, url: str) -> str:
    # Replaces the scraped article body inside a sentiment prompt with a
    # placeholder so saved reports do not include the full article text.
    marker = f"URL: {url}\n"
    idx = full_prompt.find(marker)
    if idx == -1:
        return full_prompt

    head = full_prompt[: idx + len(marker)]

    tail_marker = "\n\nLabel:"
    tail_idx = full_prompt.rfind(tail_marker)
    tail = full_prompt[tail_idx:] if tail_idx != -1 else "\n\nLabel:"

    return head + "[REDACTED]" + tail


def format_report(results: List[RunResult]) -> str:
    # Builds the full experiment report, including the settings, each run's
    # prompt and response, and an aggregate summary by task and technique.
    lines: List[str] = []

    lines.append("EXPERIMENT SETTINGS (constant)")
    lines.append(f"model        : {MODEL}")
    lines.append(f"temperature  : {TEMPERATURE}")
    lines.append(f"max_tokens   : {MAX_TOKENS}")
    lines.append(f"timeout_s    : {TIMEOUT_S}")
    lines.append(f"max_retries  : {MAX_RETRIES}")
    lines.append("")

    for r in results:
        lines.append("-" * 60)
        lines.append(f"Task      : {r.task}")
        lines.append(f"Technique : {r.technique}")
        lines.append(f"Prompt #  : {r.prompt_id}")

        if r.task == "sentiment":
            url = _extract_url(r.full_prompt)
            shown = redact_sentiment_prompt(r.full_prompt, url) if url else r.full_prompt

            # Shows only the first line for sentiment responses because the
            # expected output is just the final label.
            response_line = r.response_text.strip().splitlines()[0].strip()
            lines.append("\n[Full Prompt Used (article text redacted)]")
            lines.append(shown)
            lines.append("\n[Response]")
            lines.append(response_line)
        else:
            lines.append("\n[Full Prompt]")
            lines.append(r.full_prompt)
            lines.append("\n[Response]")
            lines.append(r.response_text)

        lines.append("\n[Metrics]")
        lines.append(f"latency_s     : {r.latency_s:.3f}")
        lines.append(f"input_tokens  : {r.input_tokens}")
        lines.append(f"output_tokens : {r.output_tokens}")
        lines.append(f"total_tokens  : {r.total_tokens}")
        lines.append("")

    # Groups the results by task and technique so average metrics can be
    # reported at the end.
    lines.append("AGGREGATE SUMMARY")
    by_group: Dict[Tuple[str, str], List[RunResult]] = {}
    for r in results:
        by_group.setdefault((r.task, r.technique), []).append(r)

    for (task, tech), group in sorted(by_group.items()):
        avg_latency = sum(x.latency_s for x in group) / len(group)
        toks = [x.total_tokens for x in group if x.total_tokens is not None]
        avg_tokens = (sum(toks) / len(toks)) if toks else None
        lines.append(
            f"{task:10s} | {tech:9s} | "
            f"avg_latency_s={avg_latency:.3f} | avg_total_tokens={avg_tokens}"
        )

    lines.append("")
    return "\n".join(lines)


def _extract_url(prompt: str) -> str:
    # Pulls the source URL back out of a sentiment prompt when one is present.
    for line in prompt.splitlines():
        if line.startswith("URL: "):
            return line.replace("URL: ", "", 1).strip()
    return ""
