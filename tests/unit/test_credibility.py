from research_agent.tools.credibility import is_credible, score_source
from research_agent.tools.extract import ExtractedContent


def _content(**kwargs) -> ExtractedContent:
    defaults = dict(url="https://example.com/a", title="T", text="x" * 500)
    defaults.update(kwargs)
    return ExtractedContent(**defaults)


def test_gov_domain_scores_high():
    content = _content(
        url="https://cdc.gov/report", author="A", published_date="2024-01-01", text="x" * 4000
    )
    score = score_source("https://cdc.gov/report", content)
    assert score >= 75


def test_high_trust_domain_scores_high():
    content = _content(
        url="https://www.nature.com/articles/x",
        author="A",
        published_date="2024-01-01",
        text="x" * 4000,
    )
    score = score_source("https://www.nature.com/articles/x", content)
    assert score >= 75


def test_unknown_domain_with_thin_content_scores_lower_than_high_trust():
    thin = _content(url="https://randomblog.example", text="short", author="", published_date="")
    rich = _content(
        url="https://nature.com/x", text="x" * 4000, author="A", published_date="2024-01-01"
    )
    assert score_source("https://randomblog.example", thin) < score_source(
        "https://nature.com/x", rich
    )


def test_is_credible_threshold():
    assert is_credible(50, 35) is True
    assert is_credible(20, 35) is False


def test_score_bounded_0_100():
    content = _content(text="x" * 10000, author="A", published_date="2024-01-01")
    score = score_source("https://cdc.gov/x", content)
    assert 0 <= score <= 100
