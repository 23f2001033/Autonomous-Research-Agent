"""Web search adapters.

Default backend is DuckDuckGo via the `ddgs` package — free, no API key.
A self-hosted SearXNG instance or Tavily can be swapped in via config without
touching any calling code, since every adapter returns the same
``SearchResult`` shape.
"""

from __future__ import annotations

import logging

import httpx
from pydantic import BaseModel

from research_agent.config import settings

logger = logging.getLogger(__name__)


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str = ""


def _search_duckduckgo(query: str, max_results: int) -> list[SearchResult]:
    from ddgs import DDGS

    results: list[SearchResult] = []
    with DDGS() as ddgs:
        for hit in ddgs.text(query, max_results=max_results):
            results.append(
                SearchResult(
                    title=hit.get("title", ""),
                    url=hit.get("href", hit.get("link", "")),
                    snippet=hit.get("body", ""),
                )
            )
    return results


def _search_searxng(query: str, max_results: int) -> list[SearchResult]:
    resp = httpx.get(
        f"{settings.searxng_url.rstrip('/')}/search",
        params={"q": query, "format": "json"},
        timeout=15.0,
    )
    resp.raise_for_status()
    data = resp.json()
    results = []
    for hit in data.get("results", [])[:max_results]:
        results.append(
            SearchResult(
                title=hit.get("title", ""), url=hit.get("url", ""), snippet=hit.get("content", "")
            )
        )
    return results


def _search_tavily(query: str, max_results: int) -> list[SearchResult]:
    resp = httpx.post(
        "https://api.tavily.com/search",
        json={"api_key": settings.tavily_api_key, "query": query, "max_results": max_results},
        timeout=15.0,
    )
    resp.raise_for_status()
    data = resp.json()
    results = []
    for hit in data.get("results", [])[:max_results]:
        results.append(
            SearchResult(
                title=hit.get("title", ""), url=hit.get("url", ""), snippet=hit.get("content", "")
            )
        )
    return results


def search(query: str, max_results: int | None = None) -> list[SearchResult]:
    """Run a web search using the best available configured backend.

    Preference order: Tavily (if key set) > SearXNG (if URL set) > DuckDuckGo (always free).
    Falls back to DuckDuckGo on any backend error.
    """
    n = max_results or settings.search_results_per_query
    try:
        if settings.tavily_api_key:
            return _search_tavily(query, n)
        if settings.searxng_url:
            return _search_searxng(query, n)
        return _search_duckduckgo(query, n)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Search backend failed for %r (%s), falling back to DuckDuckGo", query, exc)
        if not settings.tavily_api_key and not settings.searxng_url:
            raise
        try:
            return _search_duckduckgo(query, n)
        except Exception:  # noqa: BLE001
            logger.exception("DuckDuckGo fallback also failed for query %r", query)
            return []


def dedupe_by_url(results: list[SearchResult]) -> list[SearchResult]:
    seen: set[str] = set()
    deduped = []
    for r in results:
        key = r.url.rstrip("/")
        if key and key not in seen:
            seen.add(key)
            deduped.append(r)
    return deduped
