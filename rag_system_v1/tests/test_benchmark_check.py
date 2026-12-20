from pathlib import Path

from rag_v1.benchmark_check import DEFAULT_CSV, check
from rag_v1.ingest import DEFAULT_RAW_DIR

DOC = """---
title: Trash
access: public
---
# Trash

## Restore
Notes stay in the Trash for 30 days on every plan. Open Trash and choose Restore.
"""

HEADER = "id,half,type,question,need,doc,passage\n"


def setup(tmp_path: Path, rows: str) -> tuple[Path, Path]:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "trash.md").write_text(DOC, encoding="utf-8")
    csv_path = tmp_path / "bench.csv"
    csv_path.write_text(HEADER + rows, encoding="utf-8")
    return csv_path, raw


def test_exact_passage_passes_and_typo_is_caught(tmp_path):
    csv_path, raw = setup(tmp_path, (
        "q1,tune,one passage,a?,1,trash,Notes stay in the Trash for 30 days\n"
        "q2,held-out,one passage,b?,1,trash,Notes stay in the trash for 31 days on every plan.\n"
    ))
    mismatches, problems, _ = check(csv_path, raw)
    assert [m.qid for m in mismatches] == ["q2"]
    assert mismatches[0].closest == "Notes stay in the Trash for 30 days on every plan."
    assert problems == []


def test_unknown_doc_and_alternation_break(tmp_path):
    csv_path, raw = setup(tmp_path, (
        "q1,tune,one passage,a?,1,nope,x\n"
        "q2,tune,not found,b?,,,\n"
    ))
    _, problems, questions = check(csv_path, raw)
    assert any("unknown document 'nope'" in p for p in problems)
    assert any("q1 and q2 are both 'tune'" in p for p in problems)
    assert len(questions) == 2


def test_real_benchmark_passages_are_verbatim():
    mismatches, _, questions = check(DEFAULT_CSV, DEFAULT_RAW_DIR)
    assert mismatches == []
    assert len(questions) == 49
