from datetime import UTC, datetime

from research_agent.agents import critic as critic_mod
from research_agent.agents.state import DraftOutput, Source
from research_agent.report.models import Citation, Section


def _state(body_markdown: str, critic_iteration: int = 0):
    draft = DraftOutput(
        executive_summary="Summary.",
        sections=[Section(heading="Findings", body_markdown=body_markdown)],
    )
    citations = [
        Citation(
            n=1,
            title="Source",
            url="https://example.com/1",
            domain="example.com",
            credibility_score=80,
            accessed_at=datetime(2024, 1, 1, tzinfo=UTC),
        )
    ]
    sources = [
        Source(url="https://example.com/1", title="Source", text="X is definitely Y in all cases.")
    ]
    return {
        "draft_output": draft,
        "citations": citations,
        "sources": sources,
        "critic_iteration": critic_iteration,
    }


def test_critique_approves_when_entailed(monkeypatch):
    monkeypatch.setattr(critic_mod, "entails", lambda premise, hypothesis: True)
    state = _state("X is Y according to the source. [1]")
    result = critic_mod.critique(state)
    assert result["critique"].approved is True
    assert result["critique"].issues == []


def test_critique_flags_unsupported_sentence(monkeypatch):
    monkeypatch.setattr(critic_mod, "entails", lambda premise, hypothesis: False)
    state = _state("X causes total annihilation of Z. [1]")
    result = critic_mod.critique(state)
    assert result["critique"].approved is False
    assert len(result["critique"].issues) == 1
    assert result["critique"].issues[0].citation_n == 1


def test_critique_force_approves_after_max_iterations(monkeypatch):
    monkeypatch.setattr(critic_mod, "entails", lambda premise, hypothesis: False)
    monkeypatch.setattr(critic_mod.settings, "max_critic_iterations", 2)
    state = _state("X causes total annihilation of Z. [1]", critic_iteration=2)
    result = critic_mod.critique(state)
    assert result["critique"].approved is True


def test_critique_flags_unknown_citation(monkeypatch):
    monkeypatch.setattr(critic_mod, "entails", lambda premise, hypothesis: True)
    state = _state("X is Z according to a mystery source. [99]")
    result = critic_mod.critique(state)
    assert result["critique"].approved is False
    assert result["critique"].issues[0].problem == "citation not found"
