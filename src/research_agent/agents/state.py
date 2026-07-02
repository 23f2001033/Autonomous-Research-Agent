"""Shared state and per-node data models for the LangGraph research graph."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field

from research_agent.report.models import Citation, Contradiction, Finding, Report, Section


class SubQuestion(BaseModel):
    question: str
    search_queries: list[str]


class ResearchPlan(BaseModel):
    sub_questions: list[SubQuestion]


class Source(BaseModel):
    url: str
    title: str = ""
    author: str = ""
    published_date: str = ""
    text: str = ""
    credibility_score: int = 0
    relevance_score: int = 0
    sub_question: str = ""


class ClaimSupport(BaseModel):
    source_url: str
    stance: str  # "supports" | "contradicts"


class Claim(BaseModel):
    text: str
    sub_question: str
    supports: list[ClaimSupport] = Field(default_factory=list)

    @property
    def distinct_domains(self) -> int:
        from urllib.parse import urlparse

        return len({urlparse(s.source_url).netloc for s in self.supports if s.stance == "supports"})

    @property
    def is_contradicted(self) -> bool:
        stances = {s.stance for s in self.supports}
        return "supports" in stances and "contradicts" in stances


class CritiqueIssue(BaseModel):
    sentence: str
    citation_n: int
    problem: str


class CritiqueResult(BaseModel):
    approved: bool
    issues: list[CritiqueIssue] = Field(default_factory=list)


class DraftOutput(BaseModel):
    """The LLM only writes prose (summary, sections, contradictions).

    ``key_findings`` (claim, status, confidence) is deliberately NOT part of
    this schema: those values are already known from the verifier's claim
    corroboration analysis, so asking the LLM to restate them just invites
    small models to garble the enum/confidence fields. See writer.py.
    """

    executive_summary: str
    sections: list[Section]
    contradictions: list[Contradiction] = Field(default_factory=list)


def _keep_last(_current: int, new: int) -> int:
    return new


class ResearchState(TypedDict, total=False):
    session_id: str
    query: str
    started_at: float
    plan: ResearchPlan
    pending_sub_questions: list[SubQuestion]
    search_hits: list[tuple[str, str]]
    sources: Annotated[list[Source], operator.add]
    claims: list[Claim]
    gaps: list[str]
    iteration: Annotated[int, _keep_last]
    critic_iteration: Annotated[int, _keep_last]
    draft_output: DraftOutput
    citations: list[Citation]
    key_findings: list[Finding]
    critique: CritiqueResult | None
    report: Report | None
    events: Annotated[list[str], operator.add]
