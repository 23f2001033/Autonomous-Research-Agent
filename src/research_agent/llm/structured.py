"""Structured (schema-validated) generation on top of the LLM client.

Small open-weight models frequently emit near-miss JSON (trailing commas,
markdown fences, missing fields). Rather than trust output on the first try,
we validate against a Pydantic model and, on failure, re-prompt the model
with the validation error so it can repair its own output. This keeps the
agent graph resilient without needing a hosted "JSON mode" API.
"""

from __future__ import annotations

import json
import logging
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from research_agent.llm.client import ModelTier, complete

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _extract_json(text: str) -> str:
    fenced = _JSON_FENCE_RE.search(text)
    if fenced:
        return fenced.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        list_start = text.find("[")
        if list_start != -1 and list_start < start:
            list_end = text.rfind("]")
            if list_end > list_start:
                return text[list_start : list_end + 1]
        return text[start : end + 1]
    return text


def generate_structured(
    prompt: str,
    schema: type[T],
    *,
    system: str | None = None,
    tier: ModelTier = ModelTier.SMALL,
    max_repair_attempts: int = 2,
) -> T:
    """Call the LLM and parse+validate its output against ``schema``.

    On validation failure, re-prompts with the error message asking the model
    to emit corrected JSON. Raises the last ``ValidationError`` if all repair
    attempts are exhausted.
    """
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    full_system = (
        f"{system or ''}\n\n"
        "You must respond with ONLY a single valid JSON object/array matching this "
        f"JSON Schema, and nothing else (no markdown fences, no commentary):\n{schema_json}"
    ).strip()

    messages_prompt = prompt
    last_error: ValidationError | None = None

    for attempt in range(max_repair_attempts + 1):
        raw = complete(messages_prompt, system=full_system, tier=tier)
        candidate = _extract_json(raw)
        try:
            data = json.loads(candidate)
            return schema.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc if isinstance(exc, ValidationError) else last_error
            logger.warning("Structured generation attempt %d failed: %s", attempt, exc)
            messages_prompt = (
                f"{prompt}\n\n"
                f"Your previous response was invalid: {exc}\n"
                f"Previous response was:\n{raw}\n\n"
                "Return corrected JSON only, matching the schema exactly."
            )

    raise last_error or ValueError("Structured generation failed with no parseable JSON")
