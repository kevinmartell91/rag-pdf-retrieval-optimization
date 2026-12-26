"""Report card: every setup tried, scored with the same metrics, in one table.

Each row is one saved results file with the decision made about it. Setups
are scored on the tune half, where every choice was made; the final setup's
held-out run comes last. The step 10 hand check of the answers is counted
underneath.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from rag_v1.baseline import RESULTS_DIR
from rag_v1.metrics import averages, score_run

M = "openai_text-embedding-3-small"
ROWS = [
    ("Fixed 80-word chunks, dense", f"baseline-dense-{M}-tune.json", "dropped",
     "baseline; replaced by section chunks"),
    ("Section chunks, dense", f"sections-dense-{M}-tune.json", "kept",
     "built on by the context line"),
    ("Sections + context line, dense", f"sections-context-dense-{M}-tune.json", "kept",
     "final setup"),
    ("Sections + context line, BM25", "sections-context-bm25-tune.json", "dropped",
     "misses customer wording"),
    ("Sections + context line, hybrid (RRF)", f"sections-context-hybrid-{M}-tune.json", "dropped",
     "weak BM25 hits pull dense down"),
    ("Sections + context line, dense + bge-reranker-base", f"sections-context-dense-{M}-rerank-bge-reranker-base-tune.json",
     "dropped", "no gain, +100 ms per search"),
]
FINAL_HELD_OUT = ("Final setup on the held-out half", f"sections-context-dense-{M}-held-out.json",
                  "final", "run once")
HAND_CHECK = "hand-check-gpt-4.1-mini-tune.json"
COLS = (("faithful", "Faithful"), ("citations_right", "Citations right"), ("correct", "Correct"))


def median_ms(run: dict) -> float:
    """Median time per search: retrieval plus reranking, when there is a reranker."""
    return statistics.median(sum(q["timing"].values()) for q in run["questions"])


def card_row(label: str, path: Path, decision: str, why: str) -> dict:
    run = json.loads(path.read_text(encoding="utf-8"))
    scores = score_run(run)
    halves = sorted({q["half"] for q in run["questions"]})
    return {"setup": label, "decision": decision, "why": why, "half": ", ".join(halves),
            "questions": len(scores), **averages(scores), "median_ms": median_ms(run)}


def hand_check_counts(path: Path) -> str:
    marks = json.loads(path.read_text(encoding="utf-8"))["marks"]
    n = len(marks)
    lines = [f"Hand check of {n} tune answers (step 10):", "",
             "| | Yes | No | Not marked |", "|---|---:|---:|---:|"]
    for key, label in COLS:
        yes = sum(m[key] == "yes" for m in marks)
        no = sum(m[key] == "no" for m in marks)
        lines.append(f"| {label} | {yes} | {no} | {n - yes - no} |")
    return "\n".join(lines)


def markdown(rows: list[dict]) -> str:
    lines = ["| Setup | Decision | Half | Recall@5 | Precision@5 | MRR | nDCG@5 | Median time per search |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        ms = f"{r['median_ms']:.1f} ms" if r["median_ms"] >= 1 else f"{r['median_ms']:.2f} ms"
        lines.append(f"| {r['setup']} | {r['decision']}: {r['why']} | {r['half']} ({r['questions']}) | "
                     f"{r['recall']:.3f} | {r['precision']:.3f} | {r['rr']:.3f} | {r['ndcg']:.3f} | {ms} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "report-card.md")
    args = parser.parse_args(argv)

    specs = list(ROWS)
    if (args.results_dir / FINAL_HELD_OUT[1]).exists():
        specs.append(FINAL_HELD_OUT)
    rows = [card_row(label, args.results_dir / f, d, why) for label, f, d, why in specs]
    parts = ["# Report card", "",
             "Every setup scored with the same metrics on the questions that have gold passages "
             "(k = 5). Choices were made on the tune half only; the final setup was then run "
             "once on the held-out half. Times are the median per search after the question is "
             "embedded (the embedding is one API call in every dense setup), plus reranking.", "",
             markdown(rows)]
    if (args.results_dir / HAND_CHECK).exists():
        parts += ["", hand_check_counts(args.results_dir / HAND_CHECK)]
    text = "\n".join(parts) + "\n"
    args.out.write_text(text, encoding="utf-8")
    print(text)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
