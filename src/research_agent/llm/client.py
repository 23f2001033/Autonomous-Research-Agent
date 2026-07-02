"""Provider-agnostic LLM client.

Routes calls through LiteLLM so the rest of the codebase never talks to a
specific vendor SDK. Two tiers are exposed:

- ``small``: cheap/fast model used for extraction, tagging, and other
  high-volume calls (Ollama's qwen2.5:7b by default).
- ``large``: the best available model, used for planning and synthesis
  (Ollama's llama3.1:8b locally, or Groq's llama-3.3-70b if configured /
  Ollama is unreachable).

Falling back to Groq is automatic: if a local Ollama call fails (e.g. Ollama
isn't running), and a Groq API key is present, the request is retried against
Groq once before giving up.
"""

from __future__ import annotations

import logging
from enum import Enum

import litellm
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from research_agent.config import settings

logger = logging.getLogger(__name__)

litellm.suppress_debug_info = True


class ModelTier(str, Enum):
    SMALL = "small"
    LARGE = "large"


class LLMUnavailableError(RuntimeError):
    """Raised when no configured LLM provider could serve the request."""


def _model_id(tier: ModelTier, provider: str) -> str:
    if provider == "groq":
        return f"groq/{settings.groq_model}"
    model = settings.small_model if tier is ModelTier.SMALL else settings.large_model
    return f"ollama/{model}"


@retry(
    reraise=True,
    stop=stop_after_attempt(settings.llm_max_retries),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type(
        (litellm.exceptions.APIConnectionError, litellm.exceptions.Timeout)
    ),
)
def _call(model: str, messages: list[dict], **kwargs) -> str:
    is_ollama = model.startswith("ollama/")
    if is_ollama:
        kwargs.setdefault("num_ctx", settings.ollama_num_ctx)
    response = litellm.completion(
        model=model,
        messages=messages,
        api_base=settings.ollama_base_url if is_ollama else None,
        api_key=settings.groq_api_key if model.startswith("groq/") else None,
        timeout=settings.llm_timeout_seconds,
        **kwargs,
    )
    return response.choices[0].message.content or ""


def complete(
    prompt: str, *, system: str | None = None, tier: ModelTier = ModelTier.SMALL, **kwargs
) -> str:
    """Generate text, preferring the configured provider and falling back to Groq."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    primary_model = _model_id(tier, settings.llm_provider)
    try:
        return _call(primary_model, messages, **kwargs)
    except Exception as exc:  # noqa: BLE001 - deliberately broad, we fall back below
        logger.warning("Primary LLM call failed (%s): %s", primary_model, exc)
        if settings.llm_provider != "groq" and settings.groq_api_key:
            fallback_model = _model_id(tier, "groq")
            logger.info("Falling back to %s", fallback_model)
            try:
                return _call(fallback_model, messages, **kwargs)
            except Exception as fallback_exc:  # noqa: BLE001
                raise LLMUnavailableError(
                    f"Both primary ({primary_model}) and fallback ({fallback_model}) LLM calls failed"
                ) from fallback_exc
        raise LLMUnavailableError(
            f"LLM call to {primary_model} failed and no fallback is configured"
        ) from exc
