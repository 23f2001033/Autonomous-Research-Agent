"""Atomic claim extraction from retrieved chunks for a given sub-question."""

from __future__ import annotations

from pydantic import BaseModel

from research_agent.llm.client import ModelTier
from research_agent.llm.structured import generate_structured

SYSTEM_PROMPT = (
    "You are a rigorous fact-checking research assistant. You will be given a research "
    "sub-question and a set of excerpts, each labeled with its source URL. Extract the "
    "atomic factual claims (specific, checkable statements) that answer the sub-question. "
    "For each claim, list the source URLs whose excerpt supports it, and separately list any "
    "source URLs whose excerpt contradicts it. Only cite URLs that are actually present in "
    "the excerpts provided. If the excerpts do not answer the sub-question, return an empty "
    "claims list."
)


class ExtractedClaim(BaseModel):
    text: str
    supporting_urls: list[str] = []
    contradicting_urls: list[str] = []


class ClaimExtraction(BaseModel):
    claims: list[ExtractedClaim] = []


def format_chunks(chunks: list[dict]) -> str:
    lines = [f"[SOURCE: {c['source_url']}]\n{c['text']}\n" for c in chunks]
    return "\n---\n".join(lines)


def extract_claims(sub_question: str, chunks: list[dict]) -> ClaimExtraction:
    prompt = f"Sub-question: {sub_question}\n\nExcerpts:\n{format_chunks(chunks)}"
    return generate_structured(prompt, ClaimExtraction, system=SYSTEM_PROMPT, tier=ModelTier.LARGE)
