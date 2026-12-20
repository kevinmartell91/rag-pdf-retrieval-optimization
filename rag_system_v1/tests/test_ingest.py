from pathlib import Path

import pytest

from rag_v1.ingest import (
    DEFAULT_RAW_DIR,
    IngestError,
    load_corpus,
    read_jsonl,
    visible_to,
    write_jsonl,
)


def write(tmp: Path, name: str, text: str) -> None:
    path = tmp / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


GOOD = """---
title: "What's new"
access: public
---
# What's new

Intro line.

## First
Alpha.

## First
Beta.
"""


def test_sections_keep_headings_and_access(tmp_path):
    write(tmp_path, "kb/news.md", GOOD)
    [doc] = load_corpus(tmp_path)
    assert doc.doc_id == "kb/news"
    assert doc.title == "What's new"  # YAML quotes removed
    assert [s.section_id for s in doc.sections] == [
        "kb/news#intro",
        "kb/news#first",
        "kb/news#first-2",  # duplicate headings get unique ids
    ]
    assert doc.sections[1].heading_path == ["What's new", "First"]
    assert doc.sections[1].text == "Alpha."
    assert all(s.access == "public" for s in doc.sections)


@pytest.mark.parametrize(
    "text, message",
    [
        ("# No front matter\n", "front matter"),
        ("---\ntitle: A\naccess: secret\n---\n# A\nx\n", "access must be"),
        ("---\ntitle: A\naccess: public\n---\n# B\nx\n", "does not match title"),
        ("---\ntitle: A\naccess: public\n---\nx\n# A\n", "must start with"),
        ("---\ntitle: A\naccess: public\n---\n# A\n", "no text"),
    ],
)
def test_invalid_files_are_rejected(tmp_path, text, message):
    write(tmp_path, "bad.md", text)
    with pytest.raises(IngestError, match=message):
        load_corpus(tmp_path)


def test_public_role_never_sees_staff(tmp_path):
    write(tmp_path, "a.md", GOOD)
    write(tmp_path, "b.md", GOOD.replace("access: public", "access: staff"))
    docs = load_corpus(tmp_path)
    assert [d.doc_id for d in visible_to(docs, "public")] == ["a"]
    assert len(visible_to(docs, "staff")) == 2
    assert visible_to(docs, "unknown") == []


def test_jsonl_round_trip(tmp_path):
    write(tmp_path, "a.md", GOOD)
    docs = load_corpus(tmp_path)
    out = tmp_path / "out" / "docs.jsonl"
    write_jsonl(docs, out)
    assert read_jsonl(out) == docs


def test_real_corpus_is_valid():
    docs = load_corpus(DEFAULT_RAW_DIR)
    assert len(docs) == 47
    staff = {d.doc_id for d in docs if d.access == "staff"}
    assert staff == {d.doc_id for d in docs if Path(d.source).name.startswith("staff-")}
    assert len(staff) == 4
