"""Rerank a retriever's top chunks with a local cross-encoder.

A cross-encoder reads the question and one chunk together and scores how well
the chunk answers it. That is slower than comparing two precomputed vectors,
so it only runs on the top 20 a cheap retriever already found, and keeps the
best few. It scores the same text that was embedded (context line included).
"""

from __future__ import annotations

from rag_v1.chunking import Chunk

DEFAULT_MODEL = "BAAI/bge-reranker-base"


class CrossEncoderReranker:
    def __init__(self, model: str = DEFAULT_MODEL, device: str | None = None, batch_size: int = 32):
        try:
            import torch
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # optional, large dependency
            raise SystemExit("the reranker needs the extra: uv sync --extra rerank") from exc
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model
        self.model = CrossEncoder(model, device=self.device)
        self.batch_size = batch_size

    def rerank(self, query: str, hits: list[tuple[Chunk, float]],
               keep: int = 5) -> list[tuple[Chunk, float]]:
        """The `keep` hits the cross-encoder scores highest, best first."""
        if not hits:
            return []
        scores = self.model.predict([(query, c.embed_text) for c, _ in hits],
                                    batch_size=self.batch_size, show_progress_bar=False)
        order = sorted(range(len(hits)), key=lambda i: -float(scores[i]))  # stable on ties
        return [(hits[i][0], float(scores[i])) for i in order[:keep]]
