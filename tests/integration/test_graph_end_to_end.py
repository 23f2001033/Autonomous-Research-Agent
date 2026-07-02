"""End-to-end run of the LangGraph research pipeline with every external
dependency (LLM calls, web search, page fetching, embeddings, NLI) mocked
out. This exercises the real graph wiring/routing logic deterministically,
without needing network access, Ollama, or a downloaded embedding model.
"""

from __future__ import annotations

import respx

from research_agent.agents import critic as critic_mod
from research_agent.agents import planner as planner_mod
from research_agent.agents import reader as reader_mod
from research_agent.agents import searcher as searcher_mod
from research_agent.agents.state import DraftOutput, ResearchPlan, SubQuestion
from research_agent.report.models import ClaimStatus, Section
from research_agent.retrieval import store as store_mod
from research_agent.tools.fetch import FetchedPage
from research_agent.tools.search import SearchResult
from research_agent.verification.claims import ClaimExtraction, ExtractedClaim

SOURCE_A = "https://sourcea.example/page"
SOURCE_B = "https://sourceb.example/page"


def _fake_search(query, max_results=None):
    return [
        SearchResult(title="Source A", url=SOURCE_A, snippet="A snippet"),
        SearchResult(title="Source B", url=SOURCE_B, snippet="B snippet"),
    ]


async def _fake_fetch_many(urls, concurrency=5, timeout=10.0):
    return [
        FetchedPage(u, 200, "text/html", "<html>placeholder content</html>", False) for u in urls
    ]


def _fake_extract(url, html):
    from research_agent.tools.extract import ExtractedContent

    return ExtractedContent(
        url=url,
        title=f"Title for {url}",
        author="Jane Doe",
        published_date="2024-01-01",
        text=("X is Y, as established by careful analysis. " * 100),
    )


def _fake_relevance_rating(prompt, schema, **kwargs):
    from research_agent.agents.reader import RelevanceRating

    return RelevanceRating(relevance=8)


def _fake_planner_generate(prompt, schema, **kwargs):
    return ResearchPlan(
        sub_questions=[SubQuestion(question="What is X?", search_queries=["X definition"])]
    )


def _fake_claim_extraction(sub_question, chunks):
    return ClaimExtraction(
        claims=[
            ExtractedClaim(
                text="X is Y.",
                supporting_urls=[SOURCE_A, SOURCE_B],
                contradicting_urls=[],
            )
        ]
    )


def _fake_writer_generate(prompt, schema, **kwargs):
    return DraftOutput(
        executive_summary="X is Y, corroborated by multiple independent sources [1][2].",
        sections=[
            Section(
                heading="Findings",
                body_markdown="X is Y according to multiple independent sources. [1][2]",
            )
        ],
        contradictions=[],
    )


def _fake_embed_texts(texts):
    return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


def _fake_embed_query(text):
    return [0.1, 0.2, 0.3, 0.4]


def test_full_research_run_produces_cited_report(tmp_path, monkeypatch):
    from research_agent.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "max_reflect_iterations", 1)
    monkeypatch.setattr(settings, "max_critic_iterations", 1)

    monkeypatch.setattr(planner_mod, "generate_structured", _fake_planner_generate)
    monkeypatch.setattr(searcher_mod, "search", _fake_search)
    monkeypatch.setattr(reader_mod, "fetch_many", _fake_fetch_many)
    monkeypatch.setattr(reader_mod, "extract", _fake_extract)
    monkeypatch.setattr(reader_mod, "generate_structured", _fake_relevance_rating)
    monkeypatch.setattr("research_agent.agents.verifier.extract_claims", _fake_claim_extraction)
    monkeypatch.setattr("research_agent.agents.writer.generate_structured", _fake_writer_generate)
    monkeypatch.setattr(critic_mod, "entails", lambda premise, hypothesis: True)
    monkeypatch.setattr(store_mod, "embed_texts", _fake_embed_texts)
    monkeypatch.setattr(store_mod, "embed_query", _fake_embed_query)

    from research_agent.agents.graph import run_research

    with respx.mock(assert_all_called=False):
        final_state = run_research("What is X?")

    report = final_state.get("report")
    assert report is not None
    assert report.query == "What is X?"
    assert len(report.citations) == 2
    assert {c.url for c in report.citations} == {SOURCE_A, SOURCE_B}
    assert report.metadata.sources_used == 2
    assert "[1]" in report.sections[0].body_markdown
    assert any(f.status == ClaimStatus.CORROBORATED for f in report.key_findings)
