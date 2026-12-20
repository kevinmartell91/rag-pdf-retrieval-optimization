"""Estimate corpus size in tokens: total words x 1.33.

A quick, tokenizer-free estimate (about 0.75 words per token for English
text). Used in step 2 to decide whether the corpus fits in a model's context
window or needs a search index.

Words are counted in each article's markdown body (headings included,
front matter excluded), split on whitespace.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from rag_v1.ingest import DEFAULT_RAW_DIR, ROLE_CAN_SEE, Document, load_corpus, visible_to

TOKENS_PER_WORD = 1.33


@dataclass
class Estimate:
    label: str
    documents: int
    words: int
    tokens: int


def count_words(text: str) -> int:
    return len(text.split())


def estimate(label: str, docs: list[Document], ratio: float = TOKENS_PER_WORD) -> Estimate:
    words = sum(count_words(d.text) for d in docs)
    return Estimate(label, len(docs), words, round(words * ratio))


def report(docs: list[Document], ratio: float = TOKENS_PER_WORD, per_doc: bool = False) -> str:
    rows = [estimate("all documents", docs, ratio)]
    rows += [estimate(f"visible to {role}", visible_to(docs, role), ratio) for role in ROLE_CAN_SEE]

    lines = [f"Token estimate = words x {ratio}", ""]
    lines.append(f"{'scope':<20} {'docs':>5} {'words':>7} {'tokens':>7}")
    for r in rows:
        lines.append(f"{r.label:<20} {r.documents:>5} {r.words:>7} {r.tokens:>7}")

    sizes = sorted((estimate(d.doc_id, [d], ratio) for d in docs), key=lambda e: e.tokens)
    lines += [
        "",
        f"per document: min {sizes[0].tokens}, max {sizes[-1].tokens} tokens "
        f"({sizes[-1].label}), mean {rows[0].tokens / len(docs):.0f}",
    ]
    if per_doc:
        lines.append("")
        lines += [f"{e.tokens:>6}  {e.words:>5} words  {e.label}" for e in reversed(sizes)]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--ratio", type=float, default=TOKENS_PER_WORD,
                        help="tokens per word (default: %(default)s)")
    parser.add_argument("--per-doc", action="store_true", help="also list every document")
    args = parser.parse_args(argv)
    print(report(load_corpus(args.raw_dir), args.ratio, args.per_doc))


if __name__ == "__main__":
    main()
