import pytest
from pydantic import BaseModel

from research_agent.llm import structured as structured_mod


class Answer(BaseModel):
    value: int


def test_generate_structured_parses_clean_json(monkeypatch):
    monkeypatch.setattr(structured_mod, "complete", lambda *a, **k: '{"value": 42}')
    result = structured_mod.generate_structured("prompt", Answer)
    assert result.value == 42


def test_generate_structured_strips_markdown_fence(monkeypatch):
    monkeypatch.setattr(structured_mod, "complete", lambda *a, **k: '```json\n{"value": 7}\n```')
    result = structured_mod.generate_structured("prompt", Answer)
    assert result.value == 7


def test_generate_structured_repairs_after_invalid_json(monkeypatch):
    calls = {"n": 0}

    def fake_complete(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return "not json at all"
        return '{"value": 99}'

    monkeypatch.setattr(structured_mod, "complete", fake_complete)
    result = structured_mod.generate_structured("prompt", Answer, max_repair_attempts=2)
    assert result.value == 99
    assert calls["n"] == 2


def test_generate_structured_raises_after_exhausting_repairs(monkeypatch):
    monkeypatch.setattr(structured_mod, "complete", lambda *a, **k: "still not json")
    with pytest.raises(ValueError):
        structured_mod.generate_structured("prompt", Answer, max_repair_attempts=1)
