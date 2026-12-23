import numpy as np

from rag_v1.baseline import evaluate
from rag_v1.benchmark import DEFAULT_CSV, Gold, Question, coverage, holds, load_benchmark
from rag_v1.chunking import Chunk, fixed_word_chunks, make_chunks
from rag_v1.ingest import DEFAULT_RAW_DIR, Document, load_corpus
from rag_v1.search import DenseIndex


def test_chunks_are_about_n_words_and_cover_everything():
    docs = load_corpus(DEFAULT_RAW_DIR)
    chunks = fixed_word_chunks(docs, 80)
    assert all(40 <= len(c.text.split()) < 120 or c.start_word == 0 for c in chunks)
    assert sum(len(c.text.split()) for c in chunks) == sum(len(d.text.split()) for d in docs)


def test_short_tail_is_merged():
    d = Document("kb/a", "A", "public", "kb/a.md", " ".join(f"w{i}" for i in range(100)))
    chunks = fixed_word_chunks([d], 80)
    assert len(chunks) == 1 and len(chunks[0].text.split()) == 100


def test_half_a_passage_counts_as_right():
    passage = "Notes stay in the Trash for 30 days on every plan."  # 11 words
    assert coverage("... Notes stay in the Trash for 30", passage) == 7 / 11
    assert coverage("Trash for 30 days", passage) == 4 / 11
    g = Gold(1, "trash", passage)
    assert holds("trash", "x Notes stay in the Trash for 30 y", g)
    assert not holds("other-doc", "Notes stay in the Trash for 30 days on every plan.", g)


def test_filter_runs_before_ranking():
    chunks = [Chunk(f"d{i}::0", f"d{i}", f"d{i}", acc, "t", 0)
              for i, acc in enumerate(["staff", "staff", "public"])]
    vecs = np.array([[1, 0], [0.9, 0.1], [0, 1]], dtype=np.float32)
    index = DenseIndex(chunks, vecs)
    public = index.search(np.array([1, 0]), "public", k=2)
    assert [c.access for c, _ in public] == ["public"]
    assert [c.chunk_id for c, _ in index.search(np.array([1, 0]), "staff", k=2)] == ["d0::0", "d1::0"]


class FakeEmbedder:
    """Bag-of-words hashing embedder: no API calls."""
    model = "fake"

    def embed(self, texts):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w) % 256] += 1
        return out


def test_evaluate_end_to_end_without_api():
    chunks = fixed_word_chunks(load_corpus(DEFAULT_RAW_DIR), 80)
    questions = load_benchmark(DEFAULT_CSV)
    rows = evaluate(questions, chunks, FakeEmbedder())
    assert len(rows) == 49 and all(len(r["results"]) == 20 for r in rows)
    assert all(r.get("public_role_staff_chunks", 0) == 0 for r in rows)
    for r in rows:
        if r["role"] == "public":
            assert all(x["access"] == "public" for x in r["results"])


def test_section_chunks_follow_headings():
    docs = load_corpus(DEFAULT_RAW_DIR)
    chunks = make_chunks(docs, "sections")
    sections = [s for d in docs for s in d.sections]
    assert [c.text for c in chunks] == [s.text for s in sections]
    assert all(c.embed_text == c.text for c in chunks)
    assert make_chunks(docs, "fixed 80 words") == make_chunks(docs, "fixed-80")  # old run files


def test_context_line_only_changes_what_is_embedded():
    docs = load_corpus(DEFAULT_RAW_DIR)
    plain, ctx = make_chunks(docs, "sections"), make_chunks(docs, "sections+context")
    assert [c.text for c in plain] == [c.text for c in ctx]
    first = ctx[0]
    assert first.embed_text == f"Document: {docs[0].title}. Section: Introduction.\n{first.text}"
    named = next(c for c in ctx if "Change your email address" in c.context)
    assert named.context == "Document: Account settings. Section: Change your email address."


def test_bm25_and_hybrid_end_to_end_without_api():
    chunks = make_chunks(load_corpus(DEFAULT_RAW_DIR), "sections+context")
    questions = load_benchmark(DEFAULT_CSV)
    for retriever, embedder in (("bm25", None), ("hybrid", FakeEmbedder())):
        rows = evaluate(questions, chunks, embedder, retriever=retriever)
        assert all(r.get("public_role_staff_chunks", 0) == 0 for r in rows)
        assert all(x["access"] == "public" for r in rows if r["role"] == "public" for x in r["results"])


class ReverseReranker:
    """Stand-in reranker: scores the last hit highest. No model download."""
    device = "cpu"

    def rerank(self, query, hits, keep=5):
        return [(c, float(i)) for i, (c, _) in reversed(list(enumerate(hits)))][:keep]


def test_rerank_keeps_the_best_of_the_top_20_and_records_timing():
    chunks = make_chunks(load_corpus(DEFAULT_RAW_DIR), "sections+context")
    questions = [q for q in load_benchmark(DEFAULT_CSV) if q.half == "tune"]
    plain = evaluate(questions, chunks, FakeEmbedder())
    reranked = evaluate(questions, chunks, FakeEmbedder(), reranker=ReverseReranker(), keep=5)
    for p, r in zip(plain, reranked):
        assert [x["chunk_id"] for x in r["results"]] == [x["chunk_id"] for x in p["results"][::-1][:5]]
        assert set(r["timing"]) == {"search_ms", "rerank_ms"} and "rerank_ms" not in p["timing"]
        if p["golds"]:
            needs = {g["need"] for g in p["golds"]}
            held = {p["golds"][i]["need"] for x in p["results"] for i in x["golds_held"]}
            assert r["all_golds_in_top20_before_rerank"] == (needs <= held)
