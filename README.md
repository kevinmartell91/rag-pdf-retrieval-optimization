# RAG Pipeline for PDF documents: Retrieval Optimization

A retrieval-augmented generation (RAG) pipeline for PDF documents. It tries different ways to parse, chunk and embed a document, then measures which setup retrieves the right passages best.

The test document is a public company annual report (Peako Ltd, FY2022, 100+ pages of text and tables).

## Status

Started September 2025, paused January 2026, resumed December 2026.

What exists today:

- **Parsing:** PDF → structured elements with the Unstructured API (`src/pdf_processors/unstructured/`)
- **Chunking:** fixed size (with overlap), sentence-based and semantic chunkers (`src/chunkers/chunker_system.py`)
- **Embeddings:** OpenAI `text-embedding-3-small`, `text-embedding-3-large`, `text-embedding-ada-002`
- **Vector store:** one LanceDB table per configuration, with a retriever manager that reuses existing ones (`src/vector_db_processors/`, `src/retrievers/`)
- **Combination search:** builds a retriever for every configuration in `src/combo_parameters.py` (`src/detect_best_combo_parameter.py`)
- **LLM gateway:** a LiteLLM proxy with Postgres and Prometheus (`LiteLLM_proxy_server/`)

## rag_system_v1 (in progress)

The roadmap below is being built in [`rag_system_v1/`](rag_system_v1/) on a 47-article markdown help center (43 public, 4 staff-only).

- [x] Step 1: ingestion: validated markdown, heading-aware sections, access labels on every section
- [x] Step 2: strategy: search index with the access filter inside the search ([why](rag_system_v1/docs/02-retrieval-strategy.md))
- [x] Step 3: benchmark: 49 questions, four types, tune / held-out halves, checked word for word
- [x] Step 4: dense baseline: 80-word chunks, `text-embedding-3-small`, top 20 per question
- [x] Step 5: metrics: Recall@5, Precision@5, MRR, nDCG@5
- [x] Step 6: section chunks and a context line, scored one change at a time (tune nDCG@5 0.851 → 0.912)
- [x] Step 7: BM25 and hybrid search (RRF), access filter before ranking in every retriever; dense stays best on tune
- [x] Step 8: local cross-encoder reranker (bge-reranker-base, GPU) on the dense top 20, keep 5; no gain on tune, +147 ms per search
- [x] Step 9: grounded answers: top 5 passages, cite-or-say-not-found prompt, `gpt-4.1-mini` at temperature 0 (tune: 3/3 not-found exact)
- [x] Step 10: hand check of 10 answers: faithful 10/10, citations right 5/10, correct 9/10 (1 not marked)
- [x] Step 11: [report card](rag_system_v1/results/report-card.md) and [final configuration](rag_system_v1/config/final.yaml); held-out nDCG@5 0.880 (tune 0.912)
- [x] Step 12: [diagnosis](rag_system_v1/results/diagnosis.md) by question type; 1 of 43 questions loses a fact (q16, ranking)

## Roadmap

1. Collect documents, keeping headings and marking restricted pages
2. Decide between long context, agentic search and a search index, and record why
3. Retrieval benchmark: questions with gold passages, four question types, a tune half and a held-out half
4. Dense-search baseline index
5. Metrics: Recall@5, Precision@5, MRR, nDCG@5 (logged to Braintrust)
6. Pre-retrieval: structure-aware chunking and a context line, one change at a time
7. Retrieval: BM25 and hybrid search with reciprocal rank fusion
8. Post-retrieval: a reranker on the top 20
9. Grounded prompt: answers cite their passages or say "not found"
10. Manual review of answers for faithfulness, groundedness and correctness
11. Report card with held-out results
12. Diagnosis by stage and by question type

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env          # fill in your API keys
cd rag_system_v0
uv sync                       # add --extra local-models for local tokenizer/semantic models
uv run python main.py         # build a retriever for each configuration
```

Optional LiteLLM proxy (also set `POSTGRES_PASSWORD` in `.env`):

```bash
cd LiteLLM_proxy_server
docker compose --env-file ../.env up -d
```

Generated artifacts (parsed JSON, chunks, LanceDB tables) are written under `rag_system_v0/data/` and are not committed.

## Project layout

```
.
├── LiteLLM_proxy_server/      # LiteLLM + Postgres + Prometheus
├── rag_system_v1/             # current pipeline: ingestion → benchmark → optimization
└── rag_system_v0/
    ├── main.py                # entry point
    ├── data/pdf_files/        # source PDF
    └── src/
        ├── pdf_processors/    # Unstructured parsing
        ├── chunkers/          # fixed / sentence / semantic chunking
        ├── embedding_processors/
        ├── vector_db_processors/  # LanceDB retriever
        ├── retrievers/        # retriever storage, CLI
        ├── combo_parameters.py
        └── detect_best_combo_parameter.py
```
