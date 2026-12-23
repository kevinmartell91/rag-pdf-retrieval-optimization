"""Search over chunks and keep the top 20 per question: dense, keyword or hybrid.

The chunking is chosen with --chunking (default "fixed-80", the step 4
baseline; "sections" and "sections+context" are the step 6 changes), the
retriever with --retriever (dense, bm25, or hybrid: both merged with
reciprocal rank fusion). With --rerank MODEL, a local cross-encoder rescores
the top 20 and only its best --keep (default 5) are kept.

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
import statistics
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from rag_v1.benchmark import DEFAULT_CSV, Question, holds, load_benchmark
from rag_v1.chunking import Chunk, make_chunks
from rag_v1.embeddings import Embedder, OpenAICompatibleEmbedder
from rag_v1.ingest import DEFAULT_RAW_DIR, PACKAGE_ROOT, load_corpus
from rag_v1.search import BM25Index, DenseIndex, HybridIndex

RESULTS_DIR = PACKAGE_ROOT / "results"


RETRIEVERS = ("dense", "bm25", "hybrid")


def make_search(retriever: str, chunks: list[Chunk], questions: list[Question],
                embedder: Embedder | None):
    """Return search(question_index, role, k) for the chosen retriever."""
    if retriever not in RETRIEVERS:
        raise ValueError(f"unknown retriever {retriever!r}; expected one of {RETRIEVERS}")
    texts = [q.text for q in questions]
    if retriever == "bm25":
        bm25 = BM25Index(chunks)
        return lambda i, role, k: bm25.search(texts[i], role, k)
    dense = DenseIndex(chunks, embedder.embed([c.embed_text for c in chunks]))
    qvecs = embedder.embed(texts)
    if retriever == "dense":
        return lambda i, role, k: dense.search(qvecs[i], role, k)
    hybrid = HybridIndex(dense, BM25Index(chunks), depth=20)
    return lambda i, role, k: hybrid.search(texts[i], qvecs[i], role, k)


def evaluate(questions: list[Question], chunks: list[Chunk], embedder: Embedder | None,
             top_k: int = 20, cutoff: int = 5, threshold: float = 0.5,
             retriever: str = "dense", reranker=None, keep: int = 5) -> list[dict]:
    """Search every question; with a reranker, rescore the top_k and keep the best `keep`.

    Each row records how long the search and the rerank took, in milliseconds.
    Query embeddings are computed (or read from the cache) before timing starts,
    so the timings measure ranking, not the embedding API.
    """
    search = make_search(retriever, chunks, questions, embedder)
    if reranker is not None and questions:  # warm up the GPU so the first question isn't penalized
        reranker.rerank(questions[0].text, search(0, questions[0].role, top_k), keep)

    out = []
    for qi, q in enumerate(questions):
        t0 = time.perf_counter()
        hits = search(qi, q.role, top_k)
        t1 = time.perf_counter()
        timing = {"search_ms": round((t1 - t0) * 1000, 3)}
        before = hits
        if reranker is not None:
            hits = reranker.rerank(q.text, hits, keep)
            timing["rerank_ms"] = round((time.perf_counter() - t1) * 1000, 3)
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
            "timing": timing,
        }
        if reranker is not None:
            # Which need groups the reranker had to work with: any found in the top_k it was given?
            needs = {g.need for g in q.golds}
            held = {q.golds[i].need for c, _ in before for i, g in enumerate(q.golds)
                    if holds(c.doc, c.text, g, threshold)}
            row[f"all_golds_in_top{top_k}_before_rerank"] = bool(needs) and needs <= held
        if q.role == "staff":
            # The same question asked by a customer must never see a staff chunk.
            public_hits = search(qi, "public", top_k)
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
    parser.add_argument("--retriever", choices=RETRIEVERS, default="dense")
    parser.add_argument("--model", help="embedding model name (dense and hybrid)")
    parser.add_argument("--api-key-env", help="env var holding the API key (dense and hybrid)")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (default: OpenAI)")
    parser.add_argument("--env-file", type=Path, default=PACKAGE_ROOT.parent / ".env")
    parser.add_argument("--chunking", default="fixed-80",
                        help='"fixed-N", "sections" or "sections+context" (default: fixed-80)')
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--rerank", metavar="MODEL", default=None,
                        help="cross-encoder to rerank the top-k with, e.g. BAAI/bge-reranker-base")
    parser.add_argument("--keep", type=int, default=5, help="chunks kept after reranking")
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
    embedder = None
    if args.retriever != "bm25":
        if not (args.model and args.api_key_env):
            parser.error("--model and --api-key-env are required for dense and hybrid")
        embedder = OpenAICompatibleEmbedder(args.model, args.api_key_env, args.base_url)
    reranker = None
    if args.rerank:
        from rag_v1.rerank import CrossEncoderReranker
        reranker = CrossEncoderReranker(args.rerank)
    rows = evaluate(questions, chunks, embedder, args.top_k, retriever=args.retriever,
                    reranker=reranker, keep=args.keep)

    setup = "baseline" if args.chunking == "fixed-80" else args.chunking.replace("+", "-")
    model_part = "" if args.retriever == "bm25" else "-" + args.model.replace("/", "_")
    rerank_part = f"-rerank-{args.rerank.split('/')[-1]}" if args.rerank else ""
    out = args.out or RESULTS_DIR / f"{setup}-{args.retriever}{model_part}{rerank_part}-{args.half}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "run": {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "retriever": args.retriever,
                "reranker": {"model": args.rerank, "device": reranker.device,
                             "keep": args.keep} if reranker else None,
                "model": args.model if embedder else None,
                "base_url": args.base_url if embedder else None,
                "chunking": args.chunking, "chunks": len(chunks),
                "half": args.half, "top_k": args.top_k, "right_if_holds": "at least half of a gold passage"},
        "questions": rows,
    }, indent=1, ensure_ascii=False), encoding="utf-8")

    calls = embedder.calls if embedder else 0
    print(f"{len(chunks)} chunks, {len(questions)} questions, {calls} embedding API call(s)")
    print(results_table(rows))
    leaks = sum(r.get("public_role_staff_chunks", 0) for r in rows)
    print(f"\nstaff chunks returned to the public role: {leaks}")
    for key in ("search_ms", "rerank_ms"):
        times = [r["timing"][key] for r in rows if key in r["timing"]]
        if times:
            print(f"median {key}: {statistics.median(times):.2f}")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
