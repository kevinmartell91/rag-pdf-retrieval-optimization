import math

import pytest

from rag_v1.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank


def res(*held):
    """Results list; each argument is the golds_held list at that rank."""
    return [{"rank": i, "golds_held": list(h)} for i, h in enumerate(held, start=1)]


GOLDS = [{"need": 1}, {"need": 2}, {"need": 2}]  # need 2 has two alternatives


def test_recall_counts_need_groups_not_rows():
    assert recall_at_k(res([0], [], [2], [], []), GOLDS) == 1.0  # alternative 2 covers need 2
    assert recall_at_k(res([0], [], [], [], [], [1]), GOLDS) == 0.5  # need 2 only at rank 6


def test_precision_and_rr():
    r = res([], [0], [], [1], [], [])
    assert precision_at_k(r) == 2 / 5
    assert reciprocal_rank(r) == 1 / 2
    assert reciprocal_rank(res([], [], [])) == 0.0


def test_ndcg():
    assert ndcg_at_k(res([0], [], [], [], []), right_in_corpus=1) == 1.0
    assert ndcg_at_k(res([], [], [0], [], []), right_in_corpus=1) == pytest.approx(1 / math.log2(4))
    both = 1 + 1 / math.log2(3)
    assert ndcg_at_k(res([0], [], [], [], []), right_in_corpus=2) == pytest.approx(1 / both)
    assert ndcg_at_k(res([], [], [], [], []), right_in_corpus=0) == 0.0


def test_compare_lists_only_questions_that_moved():
    from rag_v1.metrics import Scores, compare
    a = [Scores("q1", "one passage", "a?", 1, 0.2, 1, 1, 1), Scores("q2", "one passage", "b?", 1, 0.2, 0.5, 0.63, 1)]
    b = [Scores("q1", "one passage", "a?", 1, 0.2, 1, 1, 1), Scores("q2", "one passage", "b?", 1, 0.2, 1, 1, 1)]
    out = compare([("before", a), ("after", b)])
    assert "1 question(s) differ" in out and "q2   better" in out and "q1 " not in out.split("differ")[1]
