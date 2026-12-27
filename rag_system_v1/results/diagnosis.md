# Diagnosis of the final setup

Sections + context line, dense search with text-embedding-3-small, no reranker. All 49 benchmark questions (tune and held-out), from the saved runs, which keep the top 20 per question. Gold rows that share a need number are alternatives (the same fact in two places): “every need group” is what Recall@5 counts, “every listed row” is the stricter count.

| Type | Questions | Recall@5 | MRR | Every need group in top 5 | Every listed row in top 5 |
|---|---:|---:|---:|---:|---:|
| one passage | 31 | 1.000 | 0.952 | 31/31 | 29/31 |
| two passages | 8 | 0.938 | 0.938 | 7/8 | 5/8 |
| staff only | 4 | 1.000 | 0.675 | 4/4 | 4/4 |
| not found | 6 | n/a | n/a | n/a | n/a |
| **All** | 49 | 0.988 | 0.923 | 42/43 | 38/43 |

## Gold passages missing from the top 5 (6 passages, 5 questions)

| Question | Type | Half | Missing passage | In top 20? | Lost at | Need group still in top 5? |
|---|---|---|---|---|---|---|
| q08 Can a client of ours look at our project notes without being able to … | one passage | held-out | guests: “Open the note or folder, choose Share, and enter the person's email address. Choose Can e…” | no | search | yes, via another row |
| q15 We're downgrading from Team to Plus. Can we still restore a version o… | two passages | tune | plans-and-pricing: “100 GB of storage, files up to 250 MB, 90 days of version history, up to 5 guests, and ac…” | no | search | yes, via another row |
| q16 Our Okta admin removed someone. How soon do they lose access to Penna… | two passages | held-out | single-sign-on: “SSO is available on the Team plan.” | yes, rank 7 | ranking | **no: fact missing** |
| q16 Our Okta admin removed someone. How soon do they lose access to Penna… | two passages | held-out | plans-and-pricing: “up to 50 guests, single sign-on (SSO), password-protected public links” | no | search | **no: fact missing** |
| q17 What happens to our workspace if we move to the Free plan? | two passages | tune | guests: “The Free plan does not include guests.” | yes, rank 10 | ranking | yes, via another row |
| q18 What does Cmd+Shift+H do? | one passage | held-out | version-history: “Open the note, choose ••• → Version history (or press Cmd+Shift+H)” | yes, rank 11 | ranking | yes, via another row |
