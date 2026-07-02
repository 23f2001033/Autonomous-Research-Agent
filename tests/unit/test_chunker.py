from research_agent.retrieval.chunker import chunk_text


def test_chunk_text_empty():
    assert chunk_text("http://x.test", "") == []


def test_chunk_text_single_chunk_when_short():
    chunks = chunk_text("http://x.test", "one two three", chunk_size=10, overlap=2)
    assert len(chunks) == 1
    assert chunks[0].text == "one two three"
    assert chunks[0].chunk_id == "http://x.test#0"


def test_chunk_text_overlapping_windows():
    words = [f"w{i}" for i in range(25)]
    text = " ".join(words)
    chunks = chunk_text("http://x.test", text, chunk_size=10, overlap=2)

    assert len(chunks) > 1
    for i, c in enumerate(chunks):
        assert c.position == i
        assert c.source_url == "http://x.test"

    first_words = chunks[0].text.split()
    second_words = chunks[1].text.split()
    assert first_words[-2:] == second_words[:2]


def test_chunk_text_step_never_zero_or_negative():
    text = " ".join(f"w{i}" for i in range(5))
    chunks = chunk_text("http://x.test", text, chunk_size=3, overlap=10)
    assert len(chunks) >= 1
