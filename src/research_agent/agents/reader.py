"""Reader agent: fetches, extracts, scores, and indexes candidate sources.

For each URL found by the searcher: fetch -> extract main content -> score
credibility -> ask a small LLM to rate relevance to its sub-question (0-10)
-> drop anything below the relevance bar -> chunk + embed the survivors into
the session's vector store.
"""

from __future__ import annotations

import asyncio
import logging

from pydantic import BaseModel, Field

from research_agent.agents.state import ResearchState, Source
from research_agent.config import settings
from research_agent.llm.client import ModelTier
from research_agent.llm.structured import generate_structured
from research_agent.retrieval.chunker import chunk_text
from research_agent.retrieval.store import SessionStore
from research_agent.tools.credibility import is_credible, score_source
from research_agent.tools.extract import extract
from research_agent.tools.fetch import fetch_many

logger = logging.getLogger(__name__)

RELEVANCE_DROP_THRESHOLD = 5


class RelevanceRating(BaseModel):
    relevance: int = Field(ge=0, le=10)


def _rate_relevance(sub_question: str, title: str, text: str) -> int:
    prompt = (
        f"Sub-question: {sub_question}\n\n"
        f"Source title: {title}\n"
        f"Source excerpt: {text[:1500]}\n\n"
        "Rate how relevant this source is to answering the sub-question, 0 (irrelevant) "
        "to 10 (directly answers it)."
    )
    try:
        rating = generate_structured(prompt, RelevanceRating, tier=ModelTier.SMALL)
        return rating.relevance
    except Exception:  # noqa: BLE001
        logger.warning("Relevance rating failed, defaulting to neutral score", exc_info=True)
        return 6  # fail open rather than silently dropping a possibly-good source


def read_sources(state: ResearchState) -> dict:
    hits: list[tuple[str, str]] = state.get("search_hits") or []
    if not hits:
        return {"sources": [], "events": ["No candidate sources to read"]}

    urls = [url for url, _ in hits]
    pages = asyncio.run(fetch_many(urls))

    store = SessionStore(session_id=state["session_id"])
    sources: list[Source] = []
    all_chunks = []

    for (url, sub_question), page in zip(hits, pages, strict=True):
        if not page.ok:
            continue
        content = extract(url, page.html)
        if content.is_empty:
            continue

        credibility = score_source(url, content)
        relevance = _rate_relevance(sub_question, content.title, content.text)
        if relevance < RELEVANCE_DROP_THRESHOLD:
            continue

        source = Source(
            url=url,
            title=content.title,
            author=content.author,
            published_date=content.published_date,
            text=content.text,
            credibility_score=credibility,
            relevance_score=relevance,
            sub_question=sub_question,
        )
        sources.append(source)

        if is_credible(credibility, settings.credibility_threshold):
            all_chunks.extend(chunk_text(url, content.text))

    store.add_chunks(all_chunks)

    event = f"Read {len(sources)} usable source(s) from {len(urls)} candidate URL(s)"
    return {"sources": sources, "events": [event]}
