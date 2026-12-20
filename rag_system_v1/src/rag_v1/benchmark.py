"""Load the benchmark CSV and decide whether a chunk holds a gold passage."""

from __future__ import annotations

import csv
import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path

from rag_v1.ingest import PACKAGE_ROOT

DEFAULT_CSV = PACKAGE_ROOT / "data" / "pennant-benchmark.csv"


@dataclass
class Gold:
    need: int  # passages in the same group are alternatives
    doc: str
    passage: str


@dataclass
class Question:
    qid: str
    half: str
    type: str
    text: str
    golds: list[Gold] = field(default_factory=list)

    @property
    def role(self) -> str:
        """Reader role the question is asked as."""
        return "staff" if self.type == "staff only" else "public"


def load_benchmark(path: Path = DEFAULT_CSV) -> list[Question]:
    questions: dict[str, Question] = {}
    with Path(path).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            q = questions.setdefault(
                row["id"], Question(row["id"], row["half"], row["type"], row["question"]))
            if row["passage"].strip():
                q.golds.append(Gold(int(row["need"]), row["doc"].strip(), row["passage"].strip()))
    return list(questions.values())


def _words(text: str) -> list[str]:
    """Lowercased words with surrounding punctuation removed."""
    out = []
    for w in text.lower().split():
        w = re.sub(r"^\W+|\W+$", "", w)
        if w:
            out.append(w)
    return out


def coverage(chunk_text: str, passage: str) -> float:
    """Share of the passage's words found as one unbroken run inside the chunk."""
    p, c = _words(passage), _words(chunk_text)
    if not p:
        return 0.0
    m = difflib.SequenceMatcher(None, p, c, autojunk=False).find_longest_match(0, len(p), 0, len(c))
    return m.size / len(p)


def holds(chunk_doc: str, chunk_text: str, gold: Gold, threshold: float = 0.5) -> bool:
    """A chunk is right for a gold passage when it comes from the gold document
    and holds at least `threshold` of the passage."""
    return chunk_doc == gold.doc and coverage(chunk_text, gold.passage) >= threshold
