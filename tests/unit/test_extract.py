from research_agent.tools.extract import extract

SAMPLE_HTML = """
<html>
<head><title>Sample Article</title></head>
<body>
<nav>Home | About</nav>
<article>
<h1>Sample Article</h1>
<p>This is the first real paragraph of the article, containing substantive content
that should be extracted by trafilatura as the main body text of the page.</p>
<p>This is a second paragraph continuing the discussion with more detail, facts,
and analysis so the extracted text comfortably exceeds the minimum length threshold.</p>
</article>
<footer>Copyright 2024</footer>
</body>
</html>
"""


def test_extract_returns_empty_for_no_html():
    result = extract("https://example.com", "")
    assert result.is_empty


def test_extract_pulls_main_content():
    result = extract("https://example.com/article", SAMPLE_HTML)
    assert not result.is_empty
    assert "first real paragraph" in result.text


def test_extract_falls_back_on_thin_content():
    thin_html = "<html><body><p>Too short.</p></body></html>"
    result = extract("https://example.com/thin", thin_html)
    assert isinstance(result.text, str)
