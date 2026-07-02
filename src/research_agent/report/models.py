"""Pydantic schemas for the final research report."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class ClaimStatus(str, Enum):
    CORROBORATED = "corroborated"
    SINGLE_SOURCE = "single_source"
    CONTRADICTED = "contradicted"


class Citation(BaseModel):
    n: int
    title: str
    url: str
    domain: str
    credibility_score: int
    accessed_at: datetime


class ExcludedSource(BaseModel):
    url: str
    title: str = ""
    credibility_score: int
    reason: str


class Finding(BaseModel):
    claim: str
    status: ClaimStatus
    confidence: float = Field(ge=0.0, le=1.0)
    citation_ns: list[int]


class Contradiction(BaseModel):
    topic: str
    position_a: str
    position_a_citation_ns: list[int]
    position_b: str
    position_b_citation_ns: list[int]


class Section(BaseModel):
    heading: str
    body_markdown: str


class ReportMetadata(BaseModel):
    iterations: int
    sources_read: int
    sources_used: int
    sources_excluded: int
    model_provider: str
    duration_seconds: float
    generated_at: datetime


class Report(BaseModel):
    query: str
    executive_summary: str
    sections: list[Section]
    key_findings: list[Finding]
    contradictions: list[Contradiction] = Field(default_factory=list)
    citations: list[Citation]
    excluded_sources: list[ExcludedSource] = Field(default_factory=list)
    metadata: ReportMetadata
