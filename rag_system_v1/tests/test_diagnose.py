from rag_v1.diagnose import diagnose, main, misses


def q(qid, type_, golds, held_by_rank, half="tune"):
    """held_by_rank: list (rank 1..n) of the gold indexes each chunk holds."""
    return {"qid": qid, "half": half, "type": type_, "question": qid, "role": "public",
            "golds": [{"need": n, "doc": d, "passage": d + " text"} for n, d in golds],
            "results": [{"rank": r, "chunk_id": f"c{r}", "score": 1 - r / 100, "golds_held": h}
                        for r, h in enumerate(held_by_rank, start=1)]}


def test_missing_passages_get_their_top20_rank_and_stage():
    two = q("q1", "two passages", [(1, "a"), (2, "b"), (2, "c")],
            [[0], [], [], [], [], [], [1]])  # need 2: b at rank 7, c not in the top 20
    ms = misses(two)
    assert [(m["doc"], m["rank"], m["stage"], m["need_covered"]) for m in ms] == [
        ("b", 7, "ranking", False), ("c", None, "search", False)]


def test_alternative_in_top5_covers_the_need():
    one = q("q2", "one passage", [(1, "a"), (1, "b")], [[1], [], [], [], [], [], [], [], [], [], [0]])
    (m,) = misses(one)
    assert m["doc"] == "a" and m["rank"] == 11 and m["need_covered"]


def test_scores_by_type():
    runs = [{"questions": [
        q("q1", "one passage", [(1, "a")], [[], [0]]),
        q("q2", "two passages", [(1, "a"), (2, "b")], [[0], [], [], [], [], [1]]),
        q("q3", "not found", [], [[]]),
    ]}]
    d = diagnose(runs)
    t = {r["type"]: r for r in d["types"]}
    assert t["one passage"]["recall"] == 1 and t["one passage"]["mrr"] == 0.5
    assert t["two passages"]["recall"] == 0.5 and t["two passages"]["all_in_top5"] == 0
    assert "recall" not in t["not found"] and t["not found"]["questions"] == 1
    assert d["total"]["questions"] == 3 and d["total"]["with_gold"] == 2
    assert [m["qid"] for m in d["misses"]] == ["q2"]


def test_cli_on_the_saved_runs(tmp_path):
    out = tmp_path / "diag.md"
    main(["--out", str(out)])
    text = out.read_text()
    assert "| **All** | 49 |" in text and (tmp_path / "diag.json").exists()
