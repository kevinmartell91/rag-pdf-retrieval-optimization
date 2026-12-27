"""Diagnosis of the final setup: scores by question type, and every missed gold passage.

Reads the final setup's saved runs (tune and held-out; both keep the top 20
chunks per question) and, for each question type, reports the number of
questions, Recall@5, MRR and how many questions have every gold passage in the
top 5. Gold rows that share a `need` number are alternatives (as in Recall@5):
a question counts as having every gold passage when every need group is in the
top 5; the stricter count, every listed row, is shown next to it.

Then every gold passage missing from the top 5 is listed, with whether it is in
the top 20, the stage that lost it ("ranking" when it is in the top 20: search
found it but ranked it too low; "search" when it is not), and whether another
passage of its need group made the top 5 anyway.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from rag_v1.baseline import RESULTS_DIR
from rag_v1.metrics import K, recall_at_k, reciprocal_rank

FINAL_RUNS = ("sections-context-dense-openai_text-embedding-3-small-tune.json",
              "sections-context-dense-openai_text-embedding-3-small-held-out.json")
TYPE_ORDER = ("one passage", "two passages", "staff only", "not found")


def passage_ranks(q: dict) -> list[int | None]:
    """Best rank (in the saved top 20) of a chunk holding each gold passage; None if absent."""
    best: list[int | None] = [None] * len(q["golds"])
    for r in q["results"]:
        for i in r["golds_held"]:
            if best[i] is None or r["rank"] < best[i]:
                best[i] = r["rank"]
    return best


def misses(q: dict, k: int = K) -> list[dict]:
    """Gold passages of a question that no top-k chunk holds.

    `need_covered` is True when another passage of the same need group is in the
    top k, so the fact still reached the answer and Recall@k is not hurt.
    """
    ranks = passage_ranks(q)
    covered = {q["golds"][i]["need"] for i, r in enumerate(ranks) if r is not None and r <= k}
    out = []
    for i, (g, rank) in enumerate(zip(q["golds"], ranks)):
        if rank is not None and rank <= k:
            continue
        out.append({
            "qid": q["qid"], "half": q["half"], "type": q["type"], "question": q["question"],
            "need": g["need"], "doc": g["doc"], "passage": g["passage"],
            "rank": rank, "in_top20": rank is not None,
            "stage": "ranking" if rank is not None else "search",
            "need_covered": g["need"] in covered,
            "alternatives": [{"doc": o["doc"], "passage": o["passage"], "rank": ranks[j]}
                             for j, o in enumerate(q["golds"]) if j != i and o["need"] == g["need"]],
            "top5": [{"rank": r["rank"], "chunk_id": r["chunk_id"], "score": r["score"]}
                     for r in q["results"][:k]],
        })
    return out


def all_needs_in_top(q: dict, k: int = K) -> bool:
    return all(m["need_covered"] for m in misses(q, k))


def by_type(questions: list[dict], k: int = K) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for q in questions:
        groups[q["type"]].append(q)
    order = [t for t in TYPE_ORDER if t in groups] + sorted(set(groups) - set(TYPE_ORDER))
    rows = []
    for t in order:
        qs = groups[t]
        scored = [q for q in qs if q["golds"]]
        row = {"type": t, "questions": len(qs), "with_gold": len(scored),
               "halves": {h: sum(q["half"] == h for q in qs) for h in ("tune", "held-out")}}
        if scored:
            row["recall"] = sum(recall_at_k(q["results"], q["golds"], k) for q in scored) / len(scored)
            row["mrr"] = sum(reciprocal_rank(q["results"]) for q in scored) / len(scored)
            row["all_in_top5"] = sum(all_needs_in_top(q, k) for q in scored)
            row["every_row_in_top5"] = sum(not misses(q, k) for q in scored)
        rows.append(row)
    return rows


def diagnose(runs: list[dict], k: int = K) -> dict:
    questions = sorted((q for r in runs for q in r["questions"]), key=lambda q: q["qid"])
    scored = [q for q in questions if q["golds"]]
    total = {"type": "all", "questions": len(questions), "with_gold": len(scored),
             "recall": sum(recall_at_k(q["results"], q["golds"], k) for q in scored) / len(scored),
             "mrr": sum(reciprocal_rank(q["results"]) for q in scored) / len(scored),
             "all_in_top5": sum(all_needs_in_top(q, k) for q in scored),
             "every_row_in_top5": sum(not misses(q, k) for q in scored)}
    return {"types": by_type(questions, k), "total": total,
            "misses": [m for q in scored for m in misses(q, k)]}


def _cut(text: str, n: int = 90) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def markdown(d: dict) -> str:
    lines = ["# Diagnosis of the final setup", "",
             "Sections + context line, dense search with text-embedding-3-small, no reranker. "
             f"All {d['total']['questions']} benchmark questions (tune and held-out), from the "
             "saved runs, which keep the top 20 per question. Gold rows that share a need "
             "number are alternatives (the same fact in two places): “every need group” is what "
             "Recall@5 counts, “every listed row” is the stricter count.", "",
             "| Type | Questions | Recall@5 | MRR | Every need group in top 5 | Every listed row in top 5 |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in d["types"] + [d["total"]]:
        name = "**All**" if r["type"] == "all" else r["type"]
        if "recall" in r:
            lines.append(f"| {name} | {r['questions']} | {r['recall']:.3f} | {r['mrr']:.3f} | "
                         f"{r['all_in_top5']}/{r['with_gold']} | {r['every_row_in_top5']}/{r['with_gold']} |")
        else:
            lines.append(f"| {name} | {r['questions']} | n/a | n/a | n/a | n/a |")
    ms = d["misses"]
    qs = sorted({m["qid"] for m in ms})
    lines += ["", f"## Gold passages missing from the top 5 ({len(ms)} passages, {len(qs)} questions)", ""]
    if not ms:
        lines.append("None: every gold passage is in the top 5.")
    else:
        lines += ["| Question | Type | Half | Missing passage | In top 20? | Lost at | Need group still in top 5? |",
                  "|---|---|---|---|---|---|---|"]
        for m in ms:
            where = f"yes, rank {m['rank']}" if m["in_top20"] else "no"
            covered = "yes, via another row" if m["need_covered"] else "**no: fact missing**"
            lines.append(f"| {m['qid']} {_cut(m['question'], 70)} | {m['type']} | {m['half']} | "
                         f"{m['doc']}: “{_cut(m['passage'])}” | {where} | {m['stage']} | {covered} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "diagnosis.md")
    args = parser.parse_args(argv)
    runs = [json.loads((args.results_dir / f).read_text(encoding="utf-8")) for f in FINAL_RUNS]
    d = diagnose(runs)
    text = markdown(d)
    args.out.write_text(text, encoding="utf-8")
    args.out.with_suffix(".json").write_text(json.dumps(d, indent=1, ensure_ascii=False),
                                             encoding="utf-8")
    print(text)
    print(f"saved -> {args.out} and {args.out.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
