"""In-memory dense search with the access filter applied before ranking."""

from __future__ import annotations

import numpy as np

from rag_v1.chunking import Chunk
from rag_v1.ingest import ROLE_CAN_SEE


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1, norms)


class DenseIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        assert len(chunks) == len(vectors)
        self.chunks = chunks
        self.vectors = _normalize(vectors)
        self.access = np.array([c.access for c in chunks])

    def search(self, query_vector: np.ndarray, role: str, k: int = 20) -> list[tuple[Chunk, float]]:
        """Top-k chunks by cosine similarity among those the role may see.

        The filter runs first: chunks the role may not see are never scored,
        so they can't take a place in the top k.
        """
        allowed = np.flatnonzero(np.isin(self.access, list(ROLE_CAN_SEE.get(role, ()))))
        if allowed.size == 0:
            return []
        scores = self.vectors[allowed] @ _normalize(query_vector)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[allowed[i]], float(scores[i])) for i in order]
