"""Splits extracted page text into overlapping chunks for embedding.

Chunking is whitespace/word based (not a full tokenizer) to avoid an extra
heavyweight dependency; ``chunk_size_tokens`` is treated as a word-count
approximation, which is close enough for retrieval purposes.
"""

from __future__ import annotations

from pydantic import BaseModel

from research_agent.config import settings


class Chunk(BaseModel):
    chunk_id: str
    source_url: str
    text: str
    position: int


def chunk_text(
    url: str, text: str, chunk_size: int | None = None, overlap: int | None = None
) -> list[Chunk]:
    size = chunk_size or settings.chunk_size_tokens
    step = size - (overlap if overlap is not None else settings.chunk_overlap_tokens)
    step = max(step, 1)

    words = text.split()
    if not words:
        return []

    chunks: list[Chunk] = []
    position = 0
    start = 0
    while start < len(words):
        window = words[start : start + size]
        chunk_text_value = " ".join(window)
        chunks.append(
            Chunk(
                chunk_id=f"{url}#{position}",
                source_url=url,
                text=chunk_text_value,
                position=position,
            )
        )
        position += 1
        start += step

    return chunks
