"""Verifier agent: extracts atomic claims and checks cross-source agreement.

For each sub-question, the top retrieved chunks (each labeled with its
source URL) are handed to the LLM (via ``verification.claims``), which
extracts the atomic factual claims that answer the sub-question and, for
each claim, lists which source URLs support it and which contradict it.
A claim is:

- ``corroborated``   if >=2 *distinct domains* support it and none contradict,
- ``contradicted``   if at least one source supports and another contradicts,
- ``single_source``  if only one domain backs it.

Sub-questions that produced no claims, or whose claims are all single-source
or contradicted, become "gaps" that route back to the planner for another
search iteration (bounded by ``settings.max_reflect_iterations``).
"""

from __future__ import annotations

from urllib.parse import urlparse

from research_agent.agents.state import Claim, ClaimSupport, ResearchState
from research_agent.config import settings
from research_agent.retrieval.store import SessionStore
from research_agent.verification.claims import extract_claims


def verify(state: ResearchState) -> dict:
    plan = state["plan"]
    store = SessionStore(session_id=state["session_id"])
    claims: list[Claim] = list(state.get("claims") or [])
    gaps: list[str] = []

    for sub_q in plan.sub_questions:
        chunks = store.query(sub_q.question)
        if not chunks:
            gaps.append(sub_q.question)
            continue

        try:
            extraction = extract_claims(sub_q.question, chunks)
        except Exception:  # noqa: BLE001
            gaps.append(sub_q.question)
            continue

        if not extraction.claims:
            gaps.append(sub_q.question)
            continue

        sub_q_has_strong_claim = False
        for ec in extraction.claims:
            supports = [ClaimSupport(source_url=u, stance="supports") for u in ec.supporting_urls]
            supports += [
                ClaimSupport(source_url=u, stance="contradicts") for u in ec.contradicting_urls
            ]
            claim = Claim(text=ec.text, sub_question=sub_q.question, supports=supports)
            claims.append(claim)

            distinct_support_domains = {
                urlparse(s.source_url).netloc for s in supports if s.stance == "supports"
            }
            if len(distinct_support_domains) >= 2 and not claim.is_contradicted:
                sub_q_has_strong_claim = True

        if not sub_q_has_strong_claim:
            gaps.append(sub_q.question)

    iteration = state.get("iteration", 0)
    if iteration >= settings.max_reflect_iterations:
        gaps = []  # stop looping regardless of remaining gaps; write with what we have

    event = f"Extracted {len(claims)} claim(s); {len(gaps)} gap(s) remaining"
    return {"claims": claims, "gaps": gaps, "events": [event]}
