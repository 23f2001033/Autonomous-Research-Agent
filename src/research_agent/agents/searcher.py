"""Searcher agent: runs web searches for the plan's pending sub-questions.

Deterministic — no LLM call. Executes every search query attached to each
pending sub-question, deduplicates by URL across the whole batch, and caps
the result at ``settings.max_sources_per_iteration`` URLs so a single
iteration can't balloon into hundreds of fetches.
"""

from __future__ import annotations

from research_agent.agents.state import ResearchState
from research_agent.config import settings
from research_agent.tools.search import dedupe_by_url, search


def run_search(state: ResearchState) -> dict:
    pending = state.get("pending_sub_questions") or []
    url_to_sub_question: dict[str, str] = {}
    all_results = []

    for sub_q in pending:
        for query in sub_q.search_queries:
            results = search(query)
            for r in results:
                if r.url not in url_to_sub_question:
                    url_to_sub_question[r.url] = sub_q.question
            all_results.extend(results)

    deduped = dedupe_by_url(all_results)[: settings.max_sources_per_iteration]

    event = f"Found {len(deduped)} candidate source(s) across {len(pending)} sub-question(s)"
    return {
        "search_hits": [(r.url, url_to_sub_question.get(r.url, "")) for r in deduped],
        "events": [event],
    }
