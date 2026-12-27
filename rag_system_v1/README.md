# rag_system_v1

The second version of the pipeline. It works on a markdown help center for a notes app, Pennant, which has 47 articles. Each stage of the roadmap in the [project README](../README.md) is built and measured here, one step at a time.

## Data

`data/raw/pennant-help-center/*.md`: one article per file, collected and checked by hand. Each file has:

```markdown
---
title: Working offline
access: public        # or: staff (restricted, internal-only)
---
# Working offline
...
## Section heading
...
```

43 articles are `public` and 4 are `staff` (`staff-*.md`: runbooks, refund exceptions, outage credits, escalation). Together they have 172 `##` sections and about 7.1k words.

## Step 1: ingestion

The sources are already markdown, so there is no parsing step. `rag_v1.ingest`:

- **Validates** every file: it needs a header block with `title` and an `access` of `public` or `staff`, and the body must start with a single `# ` heading equal to the title. It reports every invalid file at once instead of stopping at the first.
- **Keeps headings:** it splits each article on its `## ` headings. Every section has a stable id (`<doc>#<slug>`) and a heading path (`[article title, section heading]`), for structure-aware chunking and citations later.
- **Marks restricted pages:** every section inherits its article's `access` label. `visible_to(docs, role)` filters before retrieval, so the `public` role never sees `staff` content.

```bash
uv sync
uv run rag-ingest      # -> data/processed/documents.jsonl
uv run pytest
```

## Step 2: retrieval strategy

Decision: **a search index with the access filter inside the search**. Permissions, latency and audit trail all apply; scale does not, at about 9.5k tokens. See [docs/02-retrieval-strategy.md](docs/02-retrieval-strategy.md).

```bash
uv run rag-tokens            # corpus size: words x 1.33, per role
uv run rag-tokens --per-doc  # plus every document
```

## Step 3: retrieval benchmark

`data/pennant-benchmark.csv`: 49 questions written the way users write: loose words, half sentences, pasted error codes. Each question has one row per gold passage, copied word for word from the document it names.

- **Columns:** `id, half, type, question, need, doc, passage`. `need` groups the passages: a two-passage question needs one passage from group 1 and one from group 2, and rows in the same group are alternatives.
- **Types:** one passage (31), two passages (8), not found (6), and staff only (4). Staff-only questions are asked by a support agent. With the `staff` role they must find their gold passages; with the `public` role, no staff page may appear in the results.
- **Halves:** questions alternate `tune` / `held-out` (25 / 24). Tune the pipeline on `tune` only, and report `held-out` once at the end.

```bash
uv run rag-check-benchmark   # passages word for word, doc names, halves, counts
```

## Step 4: dense baseline

The documents are cut into fixed windows of about 80 words (90 chunks; headings and sentences are ignored on purpose). Chunks and questions are embedded with `text-embedding-3-small` via OpenRouter, and the 20 most similar chunks are kept per question. The access filter runs before ranking: staff-only questions are asked as `staff`, all others as `public`. A chunk is right when it comes from the gold document and holds at least half of a gold passage.

```bash
uv run rag-baseline --model openai/text-embedding-3-small \
  --api-key-env OPENROUTER_API_KEY --base-url https://openrouter.ai/api/v1
```

Only the tune half is run by default (`--half tune`). The held-out half is run once, at the end, so its results never steer a tuning choice.

Results: [`results/baseline-dense-openai_text-embedding-3-small-tune.json`](results/). Embeddings are cached in `data/cache/` (not committed).

## Step 5: retrieval metrics

`rag-metrics` scores a saved results file for every question with gold passages (k = 5):

- **Recall@5:** share of gold passages found in the top 5. Rows with the same `need` are alternatives, so a group counts once.
- **Precision@5:** right chunks in the top 5, divided by 5.
- **MRR:** 1 / rank of the first right chunk (0 if none in the top 20).
- **nDCG@5:** gain 1 per right chunk, discounted by log2(rank + 1), divided by the best possible ordering of the right chunks the role can see.

```bash
uv run rag-metrics results/baseline-dense-openai_text-embedding-3-small-tune.json
```

Dense baseline, tune half (22 questions with gold passages):

| Recall@5 | Precision@5 | MRR | nDCG@5 |
|---:|---:|---:|---:|
| 0.955 | 0.255 | 0.879 | 0.851 |

## Step 6: pre-retrieval chunking

Two changes, made one at a time and scored on the tune half with the same metrics. The held-out half is not run.

1. **Sections:** documents are cut at their `##` headings, one chunk per section (216 chunks of 5–70 words, against 90 fixed chunks). The intro before the first heading is its own section.
2. **Sections + context line:** the same chunks, with one line naming the document and section put in front of each before it is embedded, e.g. `Document: The Pennant API. Section: Rate limits.` The line changes only what is embedded; a chunk is still judged right on its own text.

```bash
uv run rag-baseline --model openai/text-embedding-3-small --api-key-env OPENROUTER_API_KEY \
  --base-url https://openrouter.ai/api/v1 --chunking sections          # or sections+context
uv run rag-compare results/<before>.json results/<after>.json        # averages + questions that moved
```

Tune half, 22 questions with gold passages:

| Setup | Recall@5 | Precision@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| Fixed 80 words (step 4) | 0.955 | 0.255 | 0.879 | 0.851 |
| Sections | 0.977 | 0.264 | 0.909 | 0.881 |
| Sections + context line | **1.000** | **0.282** | **0.932** | **0.912** |

- **Sections:** 11 questions moved. Eight got better (q19, q21, q23 and q39 now rank the answer first), but q01, q33 and q37 got worse. Short sections lose the words around them, so a neighboring section of the same article can outrank the right one.
- **Context line:** 7 questions moved, with 5 better. q15 reaches full recall, which completes Recall@5 on the tune half, and q33 is back to rank 1. q27 and q39 slipped: for q27 a "Working with guests › Invite a guest" section now outranks "Getting started › Invite your team".

## Step 7: keyword and hybrid search

Two retrievers are added on top of the best setup so far (sections + context line). Both are scored on the tune half.

- **Keyword (BM25):** Okapi BM25 (k1 = 1.5, b = 0.75) over the same text that is embedded, context line included. Tokens are lowercase letters and digits, with no stemming or stopwords.
- **Hybrid:** the dense top 20 and the BM25 top 20, merged with reciprocal rank fusion. A chunk scores the sum of 1 / (60 + rank) over the lists it appears in.
- **Access:** every retriever filters before ranking. BM25 even computes its term statistics only over the chunks the role may see, so staff pages can't shift a customer's ranking. An unknown role gets nothing.

```bash
uv run rag-baseline --chunking sections+context --retriever bm25          # no API calls
uv run rag-baseline --chunking sections+context --retriever hybrid \
  --model openai/text-embedding-3-small --api-key-env OPENROUTER_API_KEY --base-url https://openrouter.ai/api/v1
uv run rag-compare <dense>.json <bm25>.json <hybrid>.json                 # differences: first vs last
```

Tune half, 22 questions with gold passages:

| Retriever | Recall@5 | Precision@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| Dense | **1.000** | **0.282** | **0.932** | **0.912** |
| BM25 | 0.864 | 0.218 | 0.732 | 0.698 |
| Hybrid (RRF) | 0.955 | 0.245 | 0.842 | 0.804 |

Hybrid search doesn't help on this corpus. Of the 11 questions where hybrid and dense differ, hybrid wins 2 (q27 moves to rank 1, and q17), mixes on q01, and loses 8. The questions are written in customer words, such as "receipts" for invoices and "on the plane" for offline. Short questions also lean on words like "why", "my" and "how", which are rare in a help center and so score high. BM25 misses those, and fusion pulls weak keyword hits into the dense top 5. Dense stays the setup to beat.

## Step 8: reranker

The reranker is a local cross-encoder, [`BAAI/bge-reranker-base`](https://huggingface.co/BAAI/bge-reranker-base), running on the GPU (an RTX 4060 laptop GPU, fp32). It is added to the best setup so far: dense search with sections and the context line. For each question it scores the question against each of the dense top 20 chunks, the same text that was embedded, and keeps the 5 highest. With only 5 kept, MRR looks at those 5.

```bash
uv sync --extra rerank      # torch + sentence-transformers (large)
uv run rag-baseline --chunking sections+context --rerank BAAI/bge-reranker-base \
  --model openai/text-embedding-3-small --api-key-env OPENROUTER_API_KEY --base-url https://openrouter.ai/api/v1
```

Tune half, 22 questions with gold passages:

| Setup | Recall@5 | Precision@5 | MRR | nDCG@5 | Median time per search |
|---|---:|---:|---:|---:|---:|
| Dense | **1.000** | **0.282** | 0.932 | **0.912** | 0.7 ms |
| Dense + reranker | 0.977 | 0.273 | 0.932 | 0.900 | 147 ms (0.7 search + 147 rerank) |

The times exclude embedding the question, which is one API call either way.

- **All 22 questions had every gold passage in the dense top 20,** so the reranker always had what it needed. Dense already had every gold passage in its top 5, so the reranker could only reorder.
- **Better:** q01 and q13 now rank the right chunk first, and q37 is perfect.
- **Worse:** for q15, the "change plan" section drops out of the top 5. For q31 ("old receipts"), "Restore a deleted note" outranks the Invoices section. The scores are low throughout (below 0.07), so this small reranker is unsure on these customer phrasings.
- **Verdict:** no gain on the tune half, at about 200× the search time. Dense without the reranker stays the setup to beat.

## Step 9: grounded answers

Each tune question is answered with the best setup so far: section chunks with the context line, dense search, top 5. The 5 chunks are numbered, each with its document title and section, and put into the grounded prompt in [`prompts/grounded.txt`](prompts/grounded.txt). The prompt tells the model to:

- use only the numbered passages;
- cite one after each sentence, like [2];
- reply exactly "I couldn't find that in the Pennant help center." when the passages don't answer.

Customers' questions are introduced as coming from "Pennant customers". Staff-only questions come from "Pennant support agents".

```bash
uv run rag-answer --chat-model openai/gpt-4.1-mini     # OpenRouter, temperature 0, tune half
```

Each answer is saved with the exact passages it was given, plus its token usage and latency: [`results/answers-sections-context-dense-gpt-4.1-mini-tune.json`](results/).

Tune half, 25 answers, about 10k tokens in all:

- **Not-found questions:** 3 of 3 got exactly the not-found sentence (q41, q43, q45).
- **Questions that do have an answer:** none got the not-found sentence, and every one cites at least one passage.

## Step 10: hand check

Ten tune answers were read sentence by sentence against the five passages each was given: the five two-passage questions, three one-passage questions and two not-found questions. Each answer was marked yes or no for faithful, citations right and correct. The marks and notes are in [`results/hand-check-gpt-4.1-mini-tune.json`](results/hand-check-gpt-4.1-mini-tune.json).

| | Yes | No | Not marked |
|---|---:|---:|---:|
| Faithful | 10 | 0 | 0 |
| Citations right | 5 | 5 | 0 |
| Correct | 9 | 0 | 1 (q37) |

No answer added anything from outside the passages. Every citation problem is the same one: supported sentences left without a citation, often with a single combined citation at the end (q01, q13, q15, q17, q37).

## Step 11: report card

```bash
uv run rag-report        # writes results/report-card.md
```

Every setup tried, scored on the tune half, with the decision. The final setup is run once on the held-out half and added as the last row:

| Setup | Decision | Half | Recall@5 | Precision@5 | MRR | nDCG@5 | Median time per search |
|---|---|---|---:|---:|---:|---:|---:|
| Fixed 80-word chunks, dense | dropped | tune (22) | 0.955 | 0.255 | 0.879 | 0.851 | 0.05 ms |
| Section chunks, dense | kept | tune (22) | 0.977 | 0.264 | 0.909 | 0.881 | 0.07 ms |
| Sections + context line, dense | **kept: final** | tune (22) | **1.000** | **0.282** | **0.932** | **0.912** | 0.07 ms |
| Sections + context line, BM25 | dropped | tune (22) | 0.864 | 0.218 | 0.732 | 0.698 | 0.30 ms |
| Sections + context line, hybrid (RRF) | dropped | tune (22) | 0.955 | 0.245 | 0.842 | 0.804 | 0.30 ms |
| Sections + context line, dense + bge-reranker-base | dropped | tune (22) | 0.977 | 0.273 | 0.932 | 0.900 | 100.6 ms |
| **Final setup on the held-out half** | final | held-out (21) | 0.976 | 0.238 | 0.914 | 0.880 | 0.08 ms |

Times are the median per search after the question has been embedded, plus reranking where there is one. On the held-out half the final setup scores a little below tune (nDCG@5 0.880 vs 0.912), the usual cost of having made every choice on tune. No staff chunk reached the public role.

The final configuration is in [`config/final.yaml`](config/final.yaml): chunking, embedding model, search, reranker, access filter, answer model and grounded prompt.

## Step 12: diagnosis by question type

```bash
uv run rag-diagnose      # writes results/diagnosis.md and results/diagnosis.json
```

The final setup on all 49 questions (tune and held-out), read from the saved runs, which keep the top 20 per question:

| Type | Questions | Recall@5 | MRR | Every need group in top 5 | Every listed row in top 5 |
|---|---:|---:|---:|---:|---:|
| one passage | 31 | 1.000 | 0.952 | 31/31 | 29/31 |
| two passages | 8 | 0.938 | 0.938 | 7/8 | 5/8 |
| staff only | 4 | 1.000 | 0.675 | 4/4 | 4/4 |
| not found | 6 | n/a | n/a | n/a | n/a |
| **All** | 49 | 0.988 | 0.923 | 42/43 | 38/43 |

Six gold passages miss the top 5, in five questions. Only q16 loses a fact: "SSO is available on the Team plan" sits at rank 7 (lost at ranking) and its alternative in plans-and-pricing is not in the top 20 (lost at search). The other four are alternatives whose need group is already covered (q08, q15, q17, q18). Staff-only questions find every passage but rank them lower (q46 at rank 5, q48 at rank 2).
