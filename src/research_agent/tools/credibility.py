"""Source credibility scoring (0-100).

Composite of three signals:
  1. Domain tier    — hand-curated high-trust suffixes/domains vs. known
                       low-quality patterns (content farms, SEO spam).
  2. Content signals — presence of author/date, extracted text length,
                        text-to-boilerplate ratio.
  3. Cross-agreement — filled in later by the verifier, once multiple
                        sources on the same claim are available; this module
                        only produces the base (pre-agreement) score.

Sources scoring below ``settings.credibility_threshold`` are excluded from
synthesis but retained in the report's "excluded sources" appendix so the
filtering is transparent rather than silent.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from research_agent.tools.extract import ExtractedContent

HIGH_TRUST_SUFFIXES = (".gov", ".edu", ".mil")
HIGH_TRUST_DOMAINS = {
    "wikipedia.org",
    "nature.com",
    "science.org",
    "sciencedirect.com",
    "ncbi.nlm.nih.gov",
    "pubmed.ncbi.nlm.nih.gov",
    "arxiv.org",
    "who.int",
    "un.org",
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "nytimes.com",
    "wsj.com",
    "economist.com",
    "nejm.org",
    "thelancet.com",
}
MID_TRUST_DOMAINS = {
    "medium.com",
    "substack.com",
    "forbes.com",
    "techcrunch.com",
    "wired.com",
}
LOW_TRUST_PATTERNS = (
    r"\bfree.*download\b",
    r"\btop\d+\b.*\blist(icle)?\b",
    r"\bclickbait\b",
)


def _domain_tier_score(url: str) -> int:
    domain = urlparse(url).netloc.lower().removeprefix("www.")
    if any(domain.endswith(suffix) for suffix in HIGH_TRUST_SUFFIXES):
        return 90
    if domain in HIGH_TRUST_DOMAINS:
        return 90
    if domain in MID_TRUST_DOMAINS:
        return 55
    if any(re.search(pattern, domain, re.IGNORECASE) for pattern in LOW_TRUST_PATTERNS):
        return 15
    return 55  # unknown domain: neutral-ish default, content signals adjust it


def _content_signal_score(content: ExtractedContent) -> int:
    score = 0
    if content.author:
        score += 15
    if content.published_date:
        score += 15
    length = len(content.text)
    if length > 3000:
        score += 20
    elif length > 1000:
        score += 12
    elif length > 300:
        score += 5
    return score


def score_source(url: str, content: ExtractedContent) -> int:
    """Return a 0-100 credibility score for a fetched, extracted source."""
    domain_score = _domain_tier_score(url)
    content_score = _content_signal_score(content)
    # Domain reputation dominates, content signals nudge it up or down.
    combined = round(domain_score * 0.7 + content_score * 0.3)
    return max(0, min(100, combined))


def is_credible(score: int, threshold: int) -> bool:
    return score >= threshold
