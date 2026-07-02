"""Local embedding model wrapper (sentence-transformers, batched).

Lazily loaded and cached at module scope since loading `bge-small-en-v1.5`
(~130MB) on every call would be wasteful; a single process serves an entire
research run (and, in the API, many runs).
"""

from __future__ import annotations

from functools import lru_cache

from research_agent.config import settings


@lru_cache(maxsize=1)
def _get_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    model = _get_model()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return embeddings.tolist()


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
