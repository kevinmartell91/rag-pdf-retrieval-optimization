# Step 2: Long context, agentic search, or a search index?

**Decision:** a search index, with the access filter applied inside the search.

## Corpus size

Measured with `uv run rag-tokens` (words × 1.33):

| Scope | Docs | Words | Est. tokens |
|---|---:|---:|---:|
| All documents | 47 | 7,137 | 9,492 |
| Visible to the public role | 43 | 6,678 | 8,882 |
| Visible to the staff role | 47 | 7,137 | 9,492 |

The largest article is about 280 tokens and the average is about 200.

## The five reasons

| Reason | Applies? | Pennant |
|---|---|---|
| Permissions | **Yes** | 4 pages are for the support team only: refund exceptions, outage credits, the 2FA lockout runbook and the bug escalation guide. |
| Freshness | A little | A release-notes page is added with each release (3 so far: Sep, Oct and Nov 2026). |
| Scale | No | About 9.5k tokens, which fits in one prompt many times over. |
| Latency | **Yes** | Customers ask in a chat window and expect an answer in seconds. |
| Audit trail | **Yes** | Support wants every answer to link to the help page it used. |

## Why a search index

- **Scale doesn't decide it.** For the 43 public pages alone, long context with prompt caching would work today and would be a fair first version.
- **Permissions rule out long context.** With everything in the prompt, the staff text would sit in every customer's conversation. A separate public-only prompt would work today, but it puts access control in prompt assembly instead of in retrieval, and that doesn't scale to more roles.
- **The filter runs inside the search, before anything is ranked**, so a staff page can never reach a customer's results. The filter isn't applied to the results afterwards, so a top-k cut-off can't lose public results to staff pages and nothing can leak through.
- **Latency rules out agentic search.** Several rounds of tool calls per question is too slow for a chat window. A single index lookup is fast and predictable.
- **Audit trail:** the index returns section ids (`<doc>#<section>`) from ingestion, so every answer can cite and link to the page it used.
- **Freshness:** a new release-notes page is one more document to index. There's no need to rebuild a prompt.

## Requirements for the next steps

1. Every indexed chunk carries its `access` label from ingestion.
2. Every search takes the reader's role and filters by access before ranking.
3. Every result carries `doc_id` and `section_id` for citations.
4. The benchmark (step 3) includes staff-only questions. They must return nothing for the public role.
