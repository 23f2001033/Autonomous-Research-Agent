"""Writer agent: synthesizes the cited report from verified claims.

The writer is only shown verified claims (with their source citations) and
the sources' extracted text — never raw search snippets — so it cannot cite
something that was never actually read and checked. Every citation number in
the draft must correspond to a real source in ``state["sources"]``; the
critic agent double-checks this afterward.
"""

from __future__ import annotations

from datetime import UTC
from urllib.parse import urlparse

from research_agent.agents.state import Claim, DraftOutput, ResearchState
from research_agent.llm.client import ModelTier
from research_agent.llm.structured import generate_structured
from research_agent.report.models import ClaimStatus, Finding

SYSTEM_PROMPT = (
    "You are a professional research analyst writing a structured, cited report. You will "
    "be given verified claims (each tagged with its evidence status and citation numbers) "
    "grouped by sub-question. Write clear, well-organized sections that synthesize the "
    "claims into prose. EVERY factual sentence must end with citation markers like [1] or "
    "[2][3] referencing the provided citation numbers. Do not invent facts or citations "
    "beyond what is given. Explicitly call out contradictions where they exist."
)

# Deterministic confidence-by-status mapping used for key findings — see the
# note on DraftOutput in agents/state.py for why this isn't LLM-generated.
_CONFIDENCE_BY_STATUS = {
    ClaimStatus.CORROBORATED: 0.9,
    ClaimStatus.SINGLE_SOURCE: 0.6,
    ClaimStatus.CONTRADICTED: 0.4,
}


def _build_citation_map(state: ResearchState) -> tuple[dict[str, int], list]:
    from datetime import datetime

    from research_agent.report.models import Citation

    sources = state.get("sources") or []
    credible = [s for s in sources if s.credibility_score >= _threshold()]
    url_to_n: dict[str, int] = {}
    citations = []
    for i, s in enumerate(credible, start=1):
        url_to_n[s.url] = i
        citations.append(
            Citation(
                n=i,
                title=s.title or s.url,
                url=s.url,
                domain=urlparse(s.url).netloc,
                credibility_score=s.credibility_score,
                accessed_at=datetime.now(UTC),
            )
        )
    return url_to_n, citations


def _threshold() -> int:
    from research_agent.config import settings

    return settings.credibility_threshold


def _claim_citations(claim: Claim, url_to_n: dict[str, int]) -> tuple[list[int], list[int]]:
    support_ns = sorted(
        {
            url_to_n[s.source_url]
            for s in claim.supports
            if s.source_url in url_to_n and s.stance == "supports"
        }
    )
    contra_ns = sorted(
        {
            url_to_n[s.source_url]
            for s in claim.supports
            if s.source_url in url_to_n and s.stance == "contradicts"
        }
    )
    return support_ns, contra_ns


def _claim_status(support_ns: list[int], contra_ns: list[int]) -> ClaimStatus:
    if support_ns and contra_ns:
        return ClaimStatus.CONTRADICTED
    if len(support_ns) >= 2:
        return ClaimStatus.CORROBORATED
    return ClaimStatus.SINGLE_SOURCE


def _format_claims_for_prompt(state: ResearchState, url_to_n: dict[str, int]) -> str:
    claims = state.get("claims") or []
    lines = []
    for c in claims:
        support_ns, contra_ns = _claim_citations(c, url_to_n)
        if not support_ns and not contra_ns:
            continue
        status = _claim_status(support_ns, contra_ns)
        lines.append(
            f"- [{c.sub_question}] ({status.value.upper()}) {c.text} "
            f"supporting citations={support_ns} contradicting citations={contra_ns}"
        )
    return "\n".join(lines)


def _compute_key_findings(state: ResearchState, url_to_n: dict[str, int]) -> list[Finding]:
    """Derive findings straight from the verifier's claims rather than the LLM.

    Status and confidence are known facts by this point (computed from cross-
    source corroboration), not something a language model should be asked to
    recall accurately — see the note on DraftOutput in agents/state.py.
    """
    claims = state.get("claims") or []
    findings = []
    for c in claims:
        support_ns, contra_ns = _claim_citations(c, url_to_n)
        if not support_ns and not contra_ns:
            continue
        status = _claim_status(support_ns, contra_ns)
        findings.append(
            Finding(
                claim=c.text,
                status=status,
                confidence=_CONFIDENCE_BY_STATUS[status],
                citation_ns=sorted(set(support_ns) | set(contra_ns)),
            )
        )
    return findings


def write(state: ResearchState) -> dict:
    url_to_n, citations = _build_citation_map(state)
    claims_text = _format_claims_for_prompt(state, url_to_n)

    prompt = (
        f"Research question: {state['query']}\n\n"
        f"Verified claims (with citation numbers already assigned):\n{claims_text}\n\n"
        "Write the report now. Use only the citation numbers listed above."
    )

    critique = state.get("critique")
    if critique is not None and not critique.approved and critique.issues:
        issues_text = "\n".join(
            f'- "{i.sentence}" (cited [{i.citation_n}]): {i.problem}' for i in critique.issues
        )
        prompt += (
            "\n\nThe previous draft had citation problems that must be fixed this time — "
            "either rewrite these sentences so they are directly supported by their citation, "
            "or remove them:\n" + issues_text
        )

    draft = generate_structured(prompt, DraftOutput, system=SYSTEM_PROMPT, tier=ModelTier.LARGE)
    key_findings = _compute_key_findings(state, url_to_n)

    event = f"Drafted report with {len(draft.sections)} section(s) and {len(citations)} citation(s)"
    return {
        "draft_output": draft,
        "citations": citations,
        "key_findings": key_findings,
        "events": [event],
    }
