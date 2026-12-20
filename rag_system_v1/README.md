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
