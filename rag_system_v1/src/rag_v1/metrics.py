"""Retrieval metrics from a saved results file: Recall@5, Precision@5, MRR, nDCG@5.

Computed for every question that has gold passages (not-found questions have
nothing to retrieve and are skipped). Definitions, with k = 5:

- Recall@k: share of the question's gold passages found in the top k. Gold
  rows that share a `need` number are alternatives, so a need group counts
  as found when any one of its passages is held by a top-k chunk.
- Precision@k: right chunks in the top k, divided by k. A chunk is right when
  it holds at least half of any gold passage.
- MRR: 1 / rank of the first right chunk in the top 20; 0 if there is none.
- nDCG@k: DCG of the top k (gain 1 for a right chunk, discounted by
  log2(rank + 1)), divided by the best possible DCG: every right chunk the
  role can see in the corpus ranked first, up to k of them.

A question is perfect when Recall@k, MRR and nDCG@k are all 1. Precision@k is
reported but left out of "perfect": with only one or two right chunks in the
whole corpus, no ranking can make it reach 1.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

from rag_v1.benchmark import Gold, holds
from rag_v1.chunking import make_chunks
from rag_v1.ingest import DEFAULT_RAW_DIR, ROLE_CAN_SEE, load_corpus

K = 5


@dataclass
class Scores:
    qid: str
    type: str
    question: str
    recall: float
    precision: float
    rr: float
    ndcg: float
    right_in_corpus: int

    @property
    def perfect(self) -> bool:
        return self.recall == 1 and self.rr == 1 and self.ndcg == 1


def recall_at_k(results: list[dict], golds: list[dict], k: int = K) -> float:
    needs = {g["need"] for g in golds}
    found = {golds[i]["need"] for r in results[:k] for i in r["golds_held"]}
    return len(found & needs) / len(needs)


def precision_at_k(results: list[dict], k: int = K) -> float:
    return sum(bool(r["golds_held"]) for r in results[:k]) / k


def reciprocal_rank(results: list[dict]) -> float:
    return next((1 / r["rank"] for r in results if r["golds_held"]), 0.0)


def ndcg_at_k(results: list[dict], right_in_corpus: int, k: int = K) -> float:
    dcg = sum(1 / math.log2(r["rank"] + 1) for r in results[:k] if r["golds_held"])
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, right_in_corpus) + 1))
    return dcg / ideal if ideal else 0.0


def score_run(run: dict, raw_dir: Path = DEFAULT_RAW_DIR, k: int = K) -> list[Scores]:
    chunks = make_chunks(load_corpus(raw_dir), run["run"]["chunking"])
    scores = []
    for q in run["questions"]:
        if not q["golds"]:
            continue
        golds = [Gold(**g) for g in q["golds"]]
        visible = ROLE_CAN_SEE[q["role"]]
        right_in_corpus = sum(
            any(holds(c.doc, c.text, g) for g in golds) for c in chunks if c.access in visible)
        res = q["results"]
        scores.append(Scores(q["qid"], q["type"], q["question"],
                             recall_at_k(res, q["golds"], k), precision_at_k(res, k),
                             reciprocal_rank(res), ndcg_at_k(res, right_in_corpus, k),
                             right_in_corpus))
    return scores


def report(scores: list[Scores], k: int = K) -> str:
    n = len(scores)
    mean = lambda f: sum(f(s) for s in scores) / n  # noqa: E731
    lines = [
        f"{n} questions with gold passages",
        f"Recall@{k}    {mean(lambda s: s.recall):.3f}",
        f"Precision@{k} {mean(lambda s: s.precision):.3f}",
        f"MRR          {mean(lambda s: s.rr):.3f}",
        f"nDCG@{k}      {mean(lambda s: s.ndcg):.3f}",
        "",
    ]
    imperfect = [s for s in scores if not s.perfect]
    lines.append(f"{len(imperfect)} not perfect (Recall@{k}, MRR or nDCG@{k} below 1):")
    lines.append(f"{'id':<4} {'type':<13} {'R@5':>5} {'P@5':>5} {'RR':>5} {'nDCG':>5} "
                 f"{'right':>5}  question")
    for s in imperfect:
        q = s.question if len(s.question) <= 55 else s.question[:52] + "..."
        lines.append(f"{s.qid:<4} {s.type:<13} {s.recall:>5.2f} {s.precision:>5.2f} "
                     f"{s.rr:>5.2f} {s.ndcg:>5.2f} {s.right_in_corpus:>5}  {q}")
    lines.append("\n'right' = right chunks the role can see in the whole corpus "
                 f"(the most Precision@{k} can count).")
    return "\n".join(lines)


METRICS = (("recall", f"Recall@{K}"), ("precision", f"Precision@{K}"),
           ("rr", "MRR"), ("ndcg", f"nDCG@{K}"))


def averages(scores: list[Scores]) -> dict[str, float]:
    return {m: sum(getattr(s, m) for s in scores) / len(scores) for m, _ in METRICS}


def compare(runs: list[tuple[str, list[Scores]]]) -> str:
    """The four averages of every run side by side, then every question whose
    scores differ between the first run and the last."""
    w = max(len(n) for n, _ in runs) + 2
    lines = [f"{'':<{w}}" + "".join(f"{label:>13}" for _, label in METRICS)]
    avgs = [averages(sc) for _, sc in runs]
    for (name, _), avg in zip(runs, avgs):
        lines.append(f"{name:<{w}}" + "".join(f"{avg[m]:>13.3f}" for m, _ in METRICS))
    (first, before), (last, after) = runs[0], runs[-1]
    lines.append(f"{'last - first':<{w}}"
                 + "".join(f"{avgs[-1][m] - avgs[0][m]:>+13.3f}" for m, _ in METRICS))

    old = {s.qid: s for s in before}
    moved = [(old[s.qid], s) for s in after
             if s.qid in old and any(abs(getattr(s, m) - getattr(old[s.qid], m)) > 1e-9
                                     for m, _ in METRICS)]
    lines += ["", f"{len(moved)} question(s) differ ({first} -> {last}):"]
    lines.append(f"{'id':<4} {'':<6} " + " ".join(f"{label:>13}" for _, label in METRICS)
                 + f" {'right':>7}  question")
    for x, y in moved:
        verdict = ("better" if all(getattr(y, m) >= getattr(x, m) for m, _ in METRICS) else
                   "worse" if all(getattr(y, m) <= getattr(x, m) for m, _ in METRICS) else "mixed")
        cells = " ".join(f"{getattr(x, m):.2f}->{getattr(y, m):.2f}".rjust(13) for m, _ in METRICS)
        q = y.question if len(y.question) <= 45 else y.question[:42] + "..."
        lines.append(f"{y.qid:<4} {verdict:<6} {cells} {f'{x.right_in_corpus}->{y.right_in_corpus}':>7}  {q}")
    return "\n".join(lines)


def run_name(run: dict) -> str:
    name = f"{run['run']['chunking']} {run['run'].get('retriever', 'dense')}"
    if rr := run["run"].get("reranker"):
        name += f" + {rr['model'].split('/')[-1]}"
    return name


def compare_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare results files on the four metrics; questions that differ "
                    "are listed between the first file and the last.")
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    args = parser.parse_args(argv)
    if len(args.results) < 2:
        parser.error("give at least two results files")
    loaded = [json.loads(p.read_text(encoding="utf-8")) for p in args.results]
    halves = [frozenset(q["half"] for q in r["questions"]) for r in loaded]
    if len(set(halves)) > 1:
        raise SystemExit(f"the runs cover different halves: {[sorted(h) for h in halves]}")
    runs = [(run_name(r), score_run(r, args.raw_dir)) for r in loaded]
    print(f"half: {', '.join(sorted(halves[0]))}, {len(runs[-1][1])} questions with gold passages\n")
    print(compare(runs))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("results", type=Path, help="results JSON written by rag-baseline")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    args = parser.parse_args(argv)
    run = json.loads(args.results.read_text(encoding="utf-8"))
    halves = {q["half"] for q in run["questions"]}
    print(f"{args.results.name}  (half: {', '.join(sorted(halves))})\n")
    print(report(score_run(run, args.raw_dir)))


if __name__ == "__main__":
    main()
