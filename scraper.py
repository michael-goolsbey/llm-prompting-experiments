# Downloads a web page and extracts a cleaned version of the readable article
# text for the sentiment classification task.

from __future__ import annotations

import re
from typing import List

import requests
from bs4 import BeautifulSoup


def fetch_article_text(
    url: str,
    *,
    timeout_s: float = 15.0,
    max_chars: int = 6000,
) -> str:
    # Fetches the page, removes obvious non-content HTML, collects readable
    # text, and trims the result to a reasonable maximum length.
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    resp = requests.get(url, headers=headers, timeout=timeout_s)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, "html.parser")

    # Removes tags that usually contain navigation, media, or page chrome
    # rather than the main article text.
    for tag in soup(["script", "style", "noscript", "svg", "img",
                     "header", "footer", "nav", "aside"]):
        tag.decompose()

    root = soup.find("article") or soup.body or soup

    # Collects text from common article elements in reading order.
    parts: List[str] = []
    for el in root.find_all(["h1", "h2", "h3", "p", "li"]):
        txt = el.get_text(" ", strip=True)
        if txt:
            parts.append(txt)

    text = "\n".join(parts)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if not text:
        raise RuntimeError(f"Could not extract readable text from: {url}")

    # Truncates long article text at a word boundary so the prompt stays
    # compact and readable.
    if len(text) > max_chars:
        text = text[:max_chars].rsplit(" ", 1)[0] + "…"

    return text
