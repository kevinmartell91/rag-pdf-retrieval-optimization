"""Dense search over chunks: embeddings, top-20 per question.

The chunking is chosen with --chunking (default "fixed-80", the step 4
baseline; "sections" and "sections+context" are the step 6 changes).

For each benchmark question of the chosen half (tune by default; held-out is
run once, at the end), search as the question's role (staff-only questions as
`staff`, all others as `public`), keep the 20 most similar chunks, and mark
which ones hold at least half of a gold passage. Saves the full results and
prints how many gold passages are in the top 5 and the rank of the first
right chunk.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from rag_v1.benchmark import DEFAULT_CSV, Question, holds, load_benchmark
from rag_v1.chunking import Chunk, make_chunks
from rag_v1.embeddings import Embedder, OpenAICompatibleEmbedder
from rag_v1.ingest import DEFAULT_RAW_DIR, PACKAGE_ROOT, load_corpus
from rag_v1.search import DenseIndex

RESULTS_DIR = PACKAGE_ROOT / "results"


def evaluate(questions: list[Question], chunks: list[Chunk], embedder: Embedder,
             top_k: int = 20, cutoff: int = 5, threshold: float = 0.5) -> list[dict]:
    index = DenseIndex(chunks, embedder.embed([c.embed_text for c in chunks]))
    qvecs = embedder.embed([q.text for q in questions])

    out = []
    for q, qvec in zip(questions, qvecs):
        hits = index.search(qvec, q.role, top_k)
        results = []
        for rank, (chunk, score) in enumerate(hits, start=1):
            right = [i for i, g in enumerate(q.golds) if holds(chunk.doc, chunk.text, g, threshold)]
            results.append({"rank": rank, "chunk_id": chunk.chunk_id, "doc": chunk.doc,
                            "access": chunk.access, "score": round(score, 4), "golds_held": right})
        found_top = {i for r in results[:cutoff] for i in r["golds_held"]}
        first_right = next((r["rank"] for r in results if r["golds_held"]), None)
        row = {
            "qid": q.qid, "half": q.half, "type": q.type, "role": q.role, "question": q.text,
            "golds": [asdict(g) for g in q.golds],
            f"golds_in_top{cutoff}": len(found_top),
            "first_right_rank": first_right,
            "results": results,
        }
        if q.role == "staff":
            # The same question asked by a customer must never see a staff chunk.
            public_hits = index.search(qvec, "public", top_k)
            row["public_role_staff_chunks"] = sum(c.access == "staff" for c, _ in public_hits)
        out.append(row)
    return out


def results_table(rows: list[dict], cutoff: int = 5) -> str:
    lines = [f"{'id':<4} {'type':<13} {'gold in top ' + str(cutoff):>13} {'first right':>11}  question"]
    for r in rows:
        if not r["golds"]:
            gold, first = "n/a", "n/a"
        else:
            gold = f"{r[f'golds_in_top{cutoff}']}/{len(r['golds'])}"
            first = str(r["first_right_rank"]) if r["first_right_rank"] else f">{len(r['results'])}"
        q = r["question"] if len(r["question"]) <= 60 else r["question"][:57] + "..."
        lines.append(f"{r['qid']:<4} {r['type']:<13} {gold:>13} {first:>11}  {q}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True, help="embedding model name")
    parser.add_argument("--api-key-env", required=True, help="env var holding the API key")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (default: OpenAI)")
    parser.add_argument("--env-file", type=Path, default=PACKAGE_ROOT.parent / ".env")
    parser.add_argument("--chunking", default="fixed-80",
                        help='"fixed-N", "sections" or "sections+context" (default: fixed-80)')
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--half", choices=["tune", "held-out", "all"], default="tune",
                        help="questions to run (default: tune; run held-out once, at the end)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.env_file.exists():
        from dotenv import load_dotenv
        load_dotenv(args.env_file)

    chunks = make_chunks(load_corpus(args.raw_dir), args.chunking)
    questions = [q for q in load_benchmark(args.csv) if args.half in ("all", q.half)]
    embedder = OpenAICompatibleEmbedder(args.model, args.api_key_env, args.base_url)
    rows = evaluate(questions, chunks, embedder, args.top_k)

    setup = "baseline" if args.chunking == "fixed-80" else args.chunking.replace("+", "-")
    out = args.out or RESULTS_DIR / f"{setup}-dense-{args.model.replace('/', '_')}-{args.half}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "run": {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "model": args.model, "base_url": args.base_url,
                "chunking": args.chunking, "chunks": len(chunks),
                "half": args.half, "top_k": args.top_k, "right_if_holds": "at least half of a gold passage"},
        "questions": rows,
    }, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"{len(chunks)} chunks, {len(questions)} questions, {embedder.calls} embedding API call(s)")
    print(results_table(rows))
    leaks = sum(r.get("public_role_staff_chunks", 0) for r in rows)
    print(f"\nstaff chunks returned to the public role: {leaks}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
