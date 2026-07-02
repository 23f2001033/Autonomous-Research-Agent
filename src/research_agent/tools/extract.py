"""Main-content extraction from raw HTML.

trafilatura does the heavy lifting (boilerplate/ad/nav stripping, metadata
extraction). BeautifulSoup is a last-resort fallback for pages trafilatura
can't parse, so a single ugly page never kills a whole run.
"""

from __future__ import annotations

import logging

import trafilatura
from pydantic import BaseModel

logger = logging.getLogger(__name__)


class ExtractedContent(BaseModel):
    url: str
    title: str = ""
    author: str = ""
    published_date: str = ""
    text: str = ""

    @property
    def is_empty(self) -> bool:
        return len(self.text.strip()) < 200


def _fallback_extract(html: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def extract(url: str, html: str) -> ExtractedContent:
    if not html:
        return ExtractedContent(url=url)

    text = trafilatura.extract(html, url=url, favor_precision=True, include_comments=False) or ""
    metadata = trafilatura.extract_metadata(html, default_url=url)

    if len(text.strip()) < 200:
        logger.info("trafilatura extraction thin for %s, using BS4 fallback", url)
        text = _fallback_extract(html)

    return ExtractedContent(
        url=url,
        title=(metadata.title if metadata and metadata.title else ""),
        author=(metadata.author if metadata and metadata.author else ""),
        published_date=(metadata.date if metadata and metadata.date else ""),
        text=text.strip(),
    )
