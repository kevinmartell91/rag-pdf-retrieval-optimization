"""In-memory search: dense, keyword (BM25) and hybrid (reciprocal rank fusion).

Every index applies the access filter before ranking: a reader sees only the
chunks their role allows, and an unknown role sees nothing.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from rag_v1.chunking import Chunk
from rag_v1.ingest import ROLE_CAN_SEE


def allowed_access(role: str) -> set[str]:
    """Access labels a role may see; an unknown role gets the empty set."""
    return set(ROLE_CAN_SEE.get(role, ()))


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
        allowed = np.flatnonzero(np.isin(self.access, list(allowed_access(role))))
        if allowed.size == 0:
            return []
        scores = self.vectors[allowed] @ _normalize(query_vector)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunks[allowed[i]], float(scores[i])) for i in order]


def tokenize(text: str) -> list[str]:
    """Lowercase letters and digits; "SYNC-413" -> ["sync", "413"]. No stemming or stopwords."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Index:
    """Okapi BM25 over each chunk's embed text (context line included, when there is one).

    Statistics (document frequencies, average length) are computed only over
    the chunks a role may see, so restricted chunks never affect the ranking
    of anyone who can't see them.
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.terms = [Counter(tokenize(c.embed_text)) for c in chunks]
        self.lengths = [sum(t.values()) for t in self.terms]
        self._stats: dict[frozenset[str], tuple[list[int], dict[str, float], float]] = {}

    def _role_stats(self, access: frozenset[str]):
        if access not in self._stats:
            ids = [i for i, c in enumerate(self.chunks) if c.access in access]
            df = Counter(t for i in ids for t in self.terms[i])
            n = len(ids)
            idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
            avgdl = sum(self.lengths[i] for i in ids) / n if n else 0.0
            self._stats[access] = (ids, idf, avgdl)
        return self._stats[access]

    def search(self, query: str, role: str, k: int = 20) -> list[tuple[Chunk, float]]:
        """Top-k chunks by BM25 among those the role may see. Chunks sharing no term are left out."""
        access = frozenset(allowed_access(role))
        if not access:
            return []
        ids, idf, avgdl = self._role_stats(access)
        q_terms = [t for t in set(tokenize(query)) if t in idf]
        scored = []
        for i in ids:
            tf, norm = self.terms[i], self.k1 * (1 - self.b + self.b * self.lengths[i] / avgdl)
            score = sum(idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q_terms if t in tf)
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(self.chunks[i], score) for score, i in scored[:k]]


def reciprocal_rank_fusion(rankings: list[list[tuple[Chunk, float]]], k: int = 60,
                           top: int = 20) -> list[tuple[Chunk, float]]:
    """Merge ranked lists: each chunk scores the sum of 1 / (k + rank) over the lists it is in.

    Ties keep the order of the first list a chunk appears in.
    """
    scores: dict[str, float] = {}
    by_id: dict[str, Chunk] = {}
    for ranking in rankings:
        for rank, (chunk, _) in enumerate(ranking, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1 / (k + rank)
            by_id.setdefault(chunk.chunk_id, chunk)
    order = sorted(scores, key=lambda cid: -scores[cid])  # stable: first-seen order breaks ties
    return [(by_id[cid], scores[cid]) for cid in order[:top]]


class HybridIndex:
    """Dense top `depth` and BM25 top `depth`, merged with reciprocal rank fusion."""

    def __init__(self, dense: DenseIndex, bm25: BM25Index, depth: int = 20, rrf_k: int = 60):
        self.dense, self.bm25, self.depth, self.rrf_k = dense, bm25, depth, rrf_k

    def search(self, query: str, query_vector: np.ndarray, role: str,
               k: int = 20) -> list[tuple[Chunk, float]]:
        # Both lists are already filtered by role, so the fused list is too.
        return reciprocal_rank_fusion([self.dense.search(query_vector, role, self.depth),
                                       self.bm25.search(query, role, self.depth)],
                                      self.rrf_k, k)
