"""Critic agent: verifies every cited sentence in the draft is actually
entailed by the source it cites, using a local NLI cross-encoder.

Sentences that fail entailment are reported as issues. The writer is then
re-invoked with those issues so it can rewrite or drop the offending
sentences. Bounded by ``settings.max_critic_iterations`` — after that, the
draft is force-approved so a run can never hang indefinitely.
"""

from __future__ import annotations

import re

from research_agent.agents.state import CritiqueIssue, CritiqueResult, ResearchState
from research_agent.config import settings
from research_agent.verification.nli import entails

_SENTENCE_CITATION_RE = re.compile(r"([^.!?\n]+[.!?])\s*((?:\[\d+\])+)")
_CITATION_NUM_RE = re.compile(r"\[(\d+)\]")


def _iter_sentence_citations(markdown: str):
    for match in _SENTENCE_CITATION_RE.finditer(markdown):
        sentence, citation_markers = match.group(1).strip(), match.group(2)
        for n in _CITATION_NUM_RE.findall(citation_markers):
            yield sentence, int(n)


def critique(state: ResearchState) -> dict:
    draft = state.get("draft_output")
    sources = state.get("sources") or []
    citations = state.get("citations") or []
    critic_iteration = state.get("critic_iteration", 0)

    n_to_url = {c.n: c.url for c in citations}
    url_to_text = {s.url: s.text for s in sources}

    issues: list[CritiqueIssue] = []
    if draft is not None:
        for section in draft.sections:
            for sentence, n in _iter_sentence_citations(section.body_markdown):
                url = n_to_url.get(n)
                source_text = url_to_text.get(url, "") if url else ""
                if not source_text:
                    issues.append(
                        CritiqueIssue(sentence=sentence, citation_n=n, problem="citation not found")
                    )
                    continue
                verdict = entails(source_text, sentence)
                if verdict is False:
                    issues.append(
                        CritiqueIssue(
                            sentence=sentence, citation_n=n, problem="not supported by cited source"
                        )
                    )

    force_approve = critic_iteration >= settings.max_critic_iterations
    approved = force_approve or not issues

    event = f"Critic pass {critic_iteration + 1}: {'approved' if approved else f'{len(issues)} issue(s) found'}"
    return {
        "critique": CritiqueResult(approved=approved, issues=issues),
        "critic_iteration": critic_iteration + 1,
        "events": [event],
    }
