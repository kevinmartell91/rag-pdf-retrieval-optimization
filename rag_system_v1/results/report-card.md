# Report card

Every setup scored with the same metrics on the questions that have gold passages (k = 5). Choices were made on the tune half only; the final setup was then run once on the held-out half. Times are the median per search after the question is embedded (the embedding is one API call in every dense setup), plus reranking.

| Setup | Decision | Half | Recall@5 | Precision@5 | MRR | nDCG@5 | Median time per search |
|---|---|---|---:|---:|---:|---:|---:|
| Fixed 80-word chunks, dense | dropped: baseline; replaced by section chunks | tune (22) | 0.955 | 0.255 | 0.879 | 0.851 | 0.05 ms |
| Section chunks, dense | kept: built on by the context line | tune (22) | 0.977 | 0.264 | 0.909 | 0.881 | 0.07 ms |
| Sections + context line, dense | kept: final setup | tune (22) | 1.000 | 0.282 | 0.932 | 0.912 | 0.07 ms |
| Sections + context line, BM25 | dropped: misses customer wording | tune (22) | 0.864 | 0.218 | 0.732 | 0.698 | 0.30 ms |
| Sections + context line, hybrid (RRF) | dropped: weak BM25 hits pull dense down | tune (22) | 0.955 | 0.245 | 0.842 | 0.804 | 0.30 ms |
| Sections + context line, dense + bge-reranker-base | dropped: no gain, +100 ms per search | tune (22) | 0.977 | 0.273 | 0.932 | 0.900 | 100.6 ms |
| Final setup on the held-out half | final: run once | held-out (21) | 0.976 | 0.238 | 0.914 | 0.880 | 0.08 ms |

Hand check of 10 tune answers (step 10):

| | Yes | No | Not marked |
|---|---:|---:|---:|
| Faithful | 10 | 0 | 0 |
| Citations right | 5 | 5 | 0 |
| Correct | 9 | 0 | 1 |
