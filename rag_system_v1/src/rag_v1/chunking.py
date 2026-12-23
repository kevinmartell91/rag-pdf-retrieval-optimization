"""Chunking strategies, named by a short spec string stored with each run.

- "fixed-N": the baseline. Fixed windows of about N words that ignore
  headings and sentence boundaries.
- "sections": structure-aware. One chunk per section, cut at the "## "
  headings (the intro before the first heading is its own section).
- "sections+context": the same chunks, with one line naming the document and
  section put in front of each chunk before it is embedded.

The context line changes only what is embedded (`embed_text`). The chunk's
`text`, which is what gets checked against the gold passages, stays the
section body, so it can't make a chunk count as right on its own.
"""

from __future__ import annotations

import re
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
    context: str = ""  # line put in front of the text before embedding
    title: str = ""  # document title (section chunks only)
    heading: str | None = None  # section heading; None for the intro

    @property
    def embed_text(self) -> str:
        return f"{self.context}\n{self.text}" if self.context else self.text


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


def context_line(title: str, heading: str | None) -> str:
    return f"Document: {title}. Section: {heading or 'Introduction'}."


def section_chunks(docs: list[Document], with_context: bool = False) -> list[Chunk]:
    """One chunk per section. The text is the section body, without its heading line."""
    chunks: list[Chunk] = []
    for d in docs:
        start = 0
        for n, s in enumerate(d.sections):
            chunks.append(Chunk(
                chunk_id=f"{d.doc_id}::{n}",
                doc_id=d.doc_id,
                doc=Path(d.source).stem,
                access=d.access,
                text=s.text,
                start_word=start,
                context=context_line(s.title, s.heading) if with_context else "",
                title=s.title,
                heading=s.heading,
            ))
            start += len(s.text.split())
    return chunks


SPECS = ("fixed-<N>", "sections", "sections+context")


def make_chunks(docs: list[Document], spec: str) -> list[Chunk]:
    """Build chunks from a spec string. Also reads the old "fixed 80 words" form."""
    if m := re.fullmatch(r"fixed[- ](\d+)(?: words)?", spec):
        return fixed_word_chunks(docs, int(m.group(1)))
    if spec == "sections":
        return section_chunks(docs)
    if spec == "sections+context":
        return section_chunks(docs, with_context=True)
    raise ValueError(f"unknown chunking {spec!r}; expected one of {SPECS}")
