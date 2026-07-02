"""Finalize node: assembles the approved draft + citations into a ``Report``."""

from __future__ import annotations

import time
from datetime import UTC, datetime

from research_agent.agents.state import ResearchState
from research_agent.config import settings
from research_agent.report.models import ExcludedSource, Report, ReportMetadata


def finalize(state: ResearchState) -> dict:
    draft = state["draft_output"]
    citations = state.get("citations") or []
    sources = state.get("sources") or []

    used_urls = {c.url for c in citations}
    excluded = [
        ExcludedSource(
            url=s.url,
            title=s.title,
            credibility_score=s.credibility_score,
            reason=f"below credibility threshold ({s.credibility_score} < {settings.credibility_threshold})",
        )
        for s in sources
        if s.url not in used_urls
    ]

    report = Report(
        query=state["query"],
        executive_summary=draft.executive_summary,
        sections=draft.sections,
        key_findings=state.get("key_findings") or [],
        contradictions=draft.contradictions,
        citations=citations,
        excluded_sources=excluded,
        metadata=ReportMetadata(
            iterations=state.get("iteration", 1),
            sources_read=len(sources),
            sources_used=len(used_urls),
            sources_excluded=len(excluded),
            model_provider=settings.llm_provider,
            duration_seconds=time.monotonic() - state["started_at"],
            generated_at=datetime.now(UTC),
        ),
    )

    return {"report": report, "events": ["Report finalized"]}
