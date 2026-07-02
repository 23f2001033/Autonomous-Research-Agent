"""ChromaDB-backed vector store, one collection per research session.

Using a fresh collection per session keeps retrieval scoped to the current
query's sources (no cross-contamination between unrelated research runs)
while still persisting to disk so a crashed run can, in principle, be
resumed.
"""

from __future__ import annotations

import uuid

import chromadb

from research_agent.config import settings
from research_agent.retrieval.chunker import Chunk
from research_agent.retrieval.embedder import embed_query, embed_texts


class SessionStore:
    def __init__(self, session_id: str | None = None):
        self.session_id = session_id or str(uuid.uuid4())
        self._client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self._collection = self._client.get_or_create_collection(
            name=f"session_{self.session_id}".replace("-", "_")
        )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        embeddings = embed_texts([c.text for c in chunks])
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[{"source_url": c.source_url, "position": c.position} for c in chunks],
        )

    def query(self, text: str, top_k: int | None = None) -> list[dict]:
        k = top_k or settings.retrieval_top_k
        if self._collection.count() == 0:
            return []
        k = min(k, self._collection.count())
        results = self._collection.query(query_embeddings=[embed_query(text)], n_results=k)
        hits = []
        for i in range(len(results["ids"][0])):
            hits.append(
                {
                    "chunk_id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "source_url": results["metadatas"][0][i]["source_url"],
                    "distance": results["distances"][0][i] if results.get("distances") else None,
                }
            )
        return hits

    def delete(self) -> None:
        self._client.delete_collection(self._collection.name)
