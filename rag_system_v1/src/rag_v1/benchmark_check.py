"""Check the retrieval benchmark CSV against the corpus.

For every row with a gold passage, the passage must appear word for word in
the document it names. Rows that don't are listed with the closest sentence
from that document. Also checks that document names exist, that each question
has a single type and half, and that the halves alternate, then counts
questions by type and by half.

CSV columns: id, half, type, question, need, doc, passage
"""

from __future__ import annotations

import argparse
import csv
import difflib
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from rag_v1.ingest import DEFAULT_RAW_DIR, PACKAGE_ROOT, load_corpus

DEFAULT_CSV = PACKAGE_ROOT / "data" / "pennant-benchmark.csv"
HALVES = ("tune", "held-out")


@dataclass
class Mismatch:
    line: int  # line number in the CSV file
    qid: str
    doc: str
    passage: str
    closest: str
    score: float
    note: str


def sentences(text: str) -> list[str]:
    """Split markdown into lines, then lines into sentences."""
    out = []
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if line:
            out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    return out


def closest_sentence(passage: str, text: str) -> tuple[str, float]:
    best, score = "", 0.0
    for s in sentences(text):
        r = difflib.SequenceMatcher(None, passage.lower(), s.lower()).ratio()
        if r > score:
            best, score = s, r
    return best, score


def normalize(text: str) -> str:
    return " ".join(text.split())


def check(csv_path: Path, raw_dir: Path) -> tuple[list[Mismatch], list[str], list[dict]]:
    docs = {Path(d.source).stem: d for d in load_corpus(raw_dir)}
    with Path(csv_path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    mismatches, problems = [], []
    for i, row in enumerate(rows, start=2):
        passage, doc_name = row["passage"].strip(), row["doc"].strip()
        if row["type"] == "not found":
            if passage or doc_name:
                problems.append(f"line {i} ({row['id']}): 'not found' row has a doc or passage")
            continue
        if not passage or not doc_name:
            problems.append(f"line {i} ({row['id']}): missing doc or passage")
            continue
        if doc_name not in docs:
            problems.append(f"line {i} ({row['id']}): unknown document '{doc_name}'")
            continue
        text = docs[doc_name].text
        if passage in text:
            continue
        if normalize(passage) in normalize(text):
            note = "matches only after collapsing whitespace"
        else:
            note = "not found in document"
        closest, score = closest_sentence(passage, text)
        mismatches.append(Mismatch(i, row["id"], doc_name, passage, closest, score, note))

    # One type and one half per question; halves alternate tune / held-out.
    questions: dict[str, dict] = {}
    for row in rows:
        q = questions.setdefault(row["id"], {"id": row["id"], "types": set(), "halves": set(),
                                             "question": row["question"]})
        q["types"].add(row["type"])
        q["halves"].add(row["half"])
    ordered = list(questions.values())
    for q in ordered:
        if len(q["types"]) > 1:
            problems.append(f"{q['id']}: rows disagree on type {sorted(q['types'])}")
        if len(q["halves"]) > 1 or not q["halves"] <= set(HALVES):
            problems.append(f"{q['id']}: bad or mixed half {sorted(q['halves'])}")
    # Report only where the alternation breaks (two neighbours in the same half),
    # not every question after it.
    for prev, q in zip(ordered, ordered[1:]):
        if q["halves"] == prev["halves"] and len(q["halves"]) == 1:
            problems.append(f"{prev['id']} and {q['id']} are both "
                            f"'{next(iter(q['halves']))}'; halves stop alternating here")
    if ordered and ordered[0]["halves"] != {HALVES[0]}:
        problems.append(f"{ordered[0]['id']}: first question should be '{HALVES[0]}'")
    return mismatches, problems, ordered


def report(mismatches: list[Mismatch], problems: list[str], questions: list[dict]) -> str:
    out = []
    if mismatches:
        out.append(f"{len(mismatches)} gold passage(s) not found word for word:\n")
        for m in mismatches:
            out += [
                f"line {m.line}  {m.qid}  doc={m.doc}  ({m.note})",
                f"  passage: {m.passage}",
                f"  closest: {m.closest}   [similarity {m.score:.2f}]",
                "",
            ]
    else:
        out.append("All gold passages appear word for word in their documents.\n")

    if problems:
        out.append("Other problems:")
        out += [f"  {p}" for p in problems]
        out.append("")

    def first(s: set) -> str:
        return sorted(s)[0]

    types = Counter(first(q["types"]) for q in questions)
    halves = Counter(first(q["halves"]) for q in questions)
    cross = Counter((first(q["types"]), first(q["halves"])) for q in questions)
    out.append(f"{len(questions)} questions")
    out.append(f"{'type':<14} {'tune':>5} {'held-out':>9} {'total':>6}")
    for t in sorted(types, key=lambda t: -types[t]):
        out.append(f"{t:<14} {cross[(t, 'tune')]:>5} {cross[(t, 'held-out')]:>9} {types[t]:>6}")
    out.append(f"{'total':<14} {halves['tune']:>5} {halves['held-out']:>9} {len(questions):>6}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    args = parser.parse_args(argv)
    mismatches, problems, questions = check(args.csv, args.raw_dir)
    print(report(mismatches, problems, questions))
    return 1 if mismatches or problems else 0


if __name__ == "__main__":
    sys.exit(main())
