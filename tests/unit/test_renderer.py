from datetime import UTC, datetime

from research_agent.report.models import (
    Citation,
    ClaimStatus,
    Contradiction,
    ExcludedSource,
    Finding,
    Report,
    ReportMetadata,
    Section,
)
from research_agent.report.renderer import to_json, to_markdown


def _sample_report() -> Report:
    return Report(
        query="What is X?",
        executive_summary="X is Y.",
        sections=[Section(heading="Background", body_markdown="X has been studied [1].")],
        key_findings=[
            Finding(
                claim="X is Y", status=ClaimStatus.CORROBORATED, confidence=0.9, citation_ns=[1]
            )
        ],
        contradictions=[
            Contradiction(
                topic="Effect of X",
                position_a="X increases Y",
                position_a_citation_ns=[1],
                position_b="X decreases Y",
                position_b_citation_ns=[2],
            )
        ],
        citations=[
            Citation(
                n=1,
                title="Source One",
                url="https://example.com/1",
                domain="example.com",
                credibility_score=80,
                accessed_at=datetime(2024, 1, 1, tzinfo=UTC),
            )
        ],
        excluded_sources=[
            ExcludedSource(
                url="https://spam.example/x",
                title="Spam",
                credibility_score=10,
                reason="low credibility",
            )
        ],
        metadata=ReportMetadata(
            iterations=1,
            sources_read=3,
            sources_used=1,
            sources_excluded=1,
            model_provider="ollama",
            duration_seconds=12.3,
            generated_at=datetime(2024, 1, 1, tzinfo=UTC),
        ),
    )


def test_to_markdown_contains_key_sections():
    md = to_markdown(_sample_report())
    assert "# Research Report: What is X?" in md
    assert "## Executive Summary" in md
    assert "## Background" in md
    assert "## Key Findings" in md
    assert "## Contradictions Found" in md
    assert "## Citations" in md
    assert "[1]" in md
    assert "https://example.com/1" in md
    assert "## Excluded Sources" in md


def test_to_json_round_trips():
    report = _sample_report()
    payload = to_json(report)
    reparsed = Report.model_validate_json(payload)
    assert reparsed.query == report.query
    assert reparsed.citations[0].url == "https://example.com/1"
