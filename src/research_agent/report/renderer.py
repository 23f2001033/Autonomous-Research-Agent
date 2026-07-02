"""Renders a ``Report`` to Markdown or JSON."""

from __future__ import annotations

from research_agent.report.models import Report


def to_markdown(report: Report) -> str:
    lines: list[str] = []
    lines.append(f"# Research Report: {report.query}\n")
    lines.append("## Executive Summary\n")
    lines.append(report.executive_summary + "\n")

    for section in report.sections:
        lines.append(f"## {section.heading}\n")
        lines.append(section.body_markdown + "\n")

    if report.key_findings:
        lines.append("## Key Findings\n")
        lines.append("| Claim | Status | Confidence | Sources |")
        lines.append("|---|---|---|---|")
        for f in report.key_findings:
            sources = ", ".join(f"[{n}]" for n in f.citation_ns)
            lines.append(f"| {f.claim} | {f.status.value} | {f.confidence:.2f} | {sources} |")
        lines.append("")

    if report.contradictions:
        lines.append("## Contradictions Found\n")
        for c in report.contradictions:
            a_cites = ", ".join(f"[{n}]" for n in c.position_a_citation_ns)
            b_cites = ", ".join(f"[{n}]" for n in c.position_b_citation_ns)
            lines.append(f"**{c.topic}**")
            lines.append(f"- Position A {a_cites}: {c.position_a}")
            lines.append(f"- Position B {b_cites}: {c.position_b}")
            lines.append("")

    lines.append("## Citations\n")
    for cite in report.citations:
        lines.append(
            f"[{cite.n}] [{cite.title or cite.url}]({cite.url}) — {cite.domain} "
            f"(credibility: {cite.credibility_score}/100, accessed {cite.accessed_at:%Y-%m-%d})"
        )
    lines.append("")

    if report.excluded_sources:
        lines.append("## Excluded Sources (consulted but filtered out)\n")
        for ex in report.excluded_sources:
            lines.append(
                f"- {ex.title or ex.url} ({ex.url}) — score {ex.credibility_score}/100: {ex.reason}"
            )
        lines.append("")

    m = report.metadata
    lines.append("---")
    lines.append(
        f"*Generated {m.generated_at:%Y-%m-%d %H:%M UTC} in {m.duration_seconds:.1f}s, "
        f"{m.iterations} research iteration(s), {m.sources_read} sources read "
        f"({m.sources_used} used, {m.sources_excluded} excluded), model: {m.model_provider}.*"
    )

    return "\n".join(lines)


def to_json(report: Report) -> str:
    return report.model_dump_json(indent=2)
