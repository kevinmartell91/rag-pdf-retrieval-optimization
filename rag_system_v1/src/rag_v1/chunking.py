"""Baseline chunking: cut each document into fixed windows of about N words.

Deliberately naive. It ignores headings and sentence boundaries; smarter,
structure-aware chunking is a later, separately measured step.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag_v1.ingest import Document


@dataclass
class Chunk:
    chunk_id: str  # "<doc_id>::<n>"
    doc_id: str
    doc: str  # file stem, as named in the benchmark CSV
    access: str
    text: str
    start_word: int


def fixed_word_chunks(docs: list[Document], size: int = 80) -> list[Chunk]:
    """Split each document's body into consecutive windows of `size` words.

    A final window shorter than half of `size` is merged into the previous one,
    so chunks are "about" `size` words and no tiny tail chunk is left over.
    """
    chunks: list[Chunk] = []
    for d in docs:
        words = d.text.split()
        starts = list(range(0, len(words), size))
        if len(starts) > 1 and len(words) - starts[-1] < size / 2:
            starts.pop()
        for n, start in enumerate(starts):
            end = starts[n + 1] if n + 1 < len(starts) else len(words)
            chunks.append(Chunk(
                chunk_id=f"{d.doc_id}::{n}",
                doc_id=d.doc_id,
                doc=Path(d.source).stem,
                access=d.access,
                text=" ".join(words[start:end]),
                start_word=start,
            ))
    return chunks
