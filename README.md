# RAG Pipeline for PDF documents: Retrieval Optimization

An **evaluation-first** RAG pipeline. I built the benchmark and the metrics before tuning anything. Then I changed one stage at a time, re-ran the same eval after every change, and kept a change only when the numbers said it helped. Every decision below is backed by a saved results file.

The current pipeline, [`rag_system_v1/`](rag_system_v1/), answers questions over a 47-article help center (43 public articles, 4 staff-only) with access control, citations and a "not found" answer.

## At a glance

| | |
|---|---|
| **Final setup** | Section chunks plus a context line, dense search (`text-embedding-3-small`), top 5 passages, `gpt-4.1-mini` with a cite-or-say-not-found prompt ([config](rag_system_v1/config/final.yaml)) |
| **Held-out retrieval** | Recall@5 0.976, MRR 0.914, nDCG@5 0.880 (tune half: 1.000 / 0.932 / 0.912) |
| **Gain over the baseline** | tune nDCG@5 0.851 → 0.912 from chunking changes alone |
| **Answers** | 3/3 not-found questions answered with the exact not-found sentence; 10/10 hand-checked answers faithful |
| **Access control** | Filter applied before ranking in every retriever; 0 staff chunks reached the public role |
| **Engineering** | Python 3.12, uv, numpy, OpenAI-compatible APIs (OpenRouter), local GPU cross-encoder, 42 pytest tests with no API calls |

## Methodology: measure first, then change one thing

1. **Benchmark before code.** 49 questions with gold passages, checked word for word against the source. They cover four types: one passage, two passages (multi-hop), staff-only and not-found. The questions are split into a **tune** half and a **held-out** half. Every choice was made on tune; the held-out half was run once, at the end.
2. **Fixed metrics.** Recall@5, Precision@5, MRR and nDCG@5. A chunk counts as right when it holds at least half of a gold passage. The same scorer runs on every setup.
3. **Baseline.** Fixed 80-word chunks with dense search. This is the number everything else must beat.
4. **One change per run.** Each change touches one stage, is re-scored on the same questions, and is kept or dropped. The scorer also lists the questions that moved, so a better average can't hide new failures.
5. **Report card, then diagnosis.** All setups go in one table, plus a held-out row. Then the final setup is broken down by question type and by the stage where each miss happens.

## Results: every setup tried ([report card](rag_system_v1/results/report-card.md))

| Stage | Change | Recall@5 | MRR | nDCG@5 | Decision |
|---|---|---:|---:|---:|---|
| — | Fixed 80-word chunks, dense (baseline) | 0.955 | 0.879 | 0.851 | replaced |
| Pre-retrieval | Section chunks (cut at headings) | 0.977 | 0.909 | 0.881 | **kept** |
| Pre-retrieval | + context line ("Document: … Section: …") | **1.000** | **0.932** | **0.912** | **kept (final)** |
| Retrieval | BM25 keyword search | 0.864 | 0.732 | 0.698 | dropped: misses customer wording |
| Retrieval | Hybrid dense + BM25 (RRF) | 0.955 | 0.842 | 0.804 | dropped: weak BM25 hits pull dense down |
| Post-retrieval | bge-reranker-base on the top 20 | 0.977 | 0.932 | 0.900 | dropped: no gain, +100 ms per search |
| **Held-out** | **Final setup, run once** | 0.976 | 0.914 | 0.880 | small drop from tune, as expected |

Tune half, 22 questions with gold passages; held-out half, 21.

## Why one change at a time matters

- **Attribution.** When a single stage changes, any movement in the scores belongs to that stage. If chunking and search changed together, I couldn't tell which one helped and which one hurt.
- **Hidden regressions.** Section chunks raised the average, but q01, q33 and q37 got worse. Showing the questions that moved puts that trade-off in view instead of burying it in a mean.
- **Popular is not the same as better.** Hybrid search and reranking are standard advice, and both lost here. The runs show why: on the tune half every gold passage was already in the dense top 20 (and top 5), so a reranker had nothing to recover. BM25 failed on vocabulary mismatch ("receipts" vs "invoices").
- **Honest generalization.** Tuning only on one half and running the other half once keeps the final number from being overfit.

## Debugging: where the pipeline fails ([diagnosis](rag_system_v1/results/diagnosis.md))

The final setup, scored on all 49 questions (both halves) and broken down by question type:

| Type | Questions | Recall@5 | MRR | Every fact in top 5 |
|---|---:|---:|---:|---:|
| One passage | 31 | 1.000 | 0.952 | 31/31 |
| Two passages | 8 | 0.938 | 0.938 | 7/8 |
| Staff only | 4 | 1.000 | 0.675 | 4/4 |
| Not found | 6 | — | — | no gold passages |

Each missing passage is tagged with the stage that lost it:

- **Search** means the passage is not in the top 20.
- **Ranking** means it is in the top 20 but below rank 5.

Only one question (q16, a two-hop question about SSO) loses a fact, and it is lost at ranking (rank 7). Staff-only questions find every passage but rank it lower. Those two findings point to the next experiments: a stage-specific fix for multi-hop ranking and for staff content, measured the same way.

A hand check of 10 answers found 10/10 faithful but only 5/10 with fully correct citations. The model sometimes ends with one combined citation instead of citing every sentence. That makes the prompt the next stage to change.

## Repository

```
rag_system_v1/   current pipeline: ingestion → benchmark → metrics → tuning → report card → diagnosis
  data/          help-center articles and the 49-question benchmark (CSV)
  src/rag_v1/    ingest, chunking, search (dense / BM25 / hybrid), rerank, metrics, answer, report, diagnose
  results/       every saved run, the report card and the diagnosis
  config/        final.yaml: the chosen configuration
rag_system_v0/   first version: PDF parsing, chunker and embedding grid search over an annual report
LiteLLM_proxy_server/  optional LLM gateway (LiteLLM, Postgres, Prometheus)
```

Step-by-step details and commands are in [`rag_system_v1/README.md`](rag_system_v1/README.md).

## Run it

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env                    # add OPENROUTER_API_KEY
cd rag_system_v1 && uv sync
uv run pytest                           # 42 tests, no API calls
uv run rag-report                       # rebuild the report card from the saved runs
uv run rag-diagnose                     # scores by question type and every missed passage
uv run rag-baseline --chunking sections+context --model openai/text-embedding-3-small \
  --api-key-env OPENROUTER_API_KEY --base-url https://openrouter.ai/api/v1   # re-run retrieval (tune half)
```

`rag_system_v1` started in December 2026. `rag_system_v0` dates from September 2025 to January 2026: a PDF pipeline with Unstructured parsing, fixed, sentence and semantic chunkers, and LanceDB, run against a 100+ page annual report.
