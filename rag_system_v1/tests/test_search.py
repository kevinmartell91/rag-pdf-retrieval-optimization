from rag_v1.chunking import Chunk, make_chunks
from rag_v1.ingest import DEFAULT_RAW_DIR, load_corpus
from rag_v1.search import BM25Index, reciprocal_rank_fusion, tokenize


def chunk(i, access, text):
    return Chunk(f"d{i}::0", f"d{i}", f"d{i}", access, text, 0)


CHUNKS = [chunk(0, "staff", "refund exception approval refund"),
          chunk(1, "public", "refund policy for yearly plans"),
          chunk(2, "public", "export your notes")]


def test_tokenize_splits_codes():
    assert tokenize("App says SYNC-413!") == ["app", "says", "sync", "413"]


def test_bm25_filters_before_ranking_and_unknown_role_sees_nothing():
    bm25 = BM25Index(CHUNKS)
    assert [c.chunk_id for c, _ in bm25.search("refund exception", "public")] == ["d1::0"]
    assert [c.chunk_id for c, _ in bm25.search("refund exception", "staff")][0] == "d0::0"
    assert bm25.search("refund", "guest") == [] and bm25.search("refund", "") == []


def test_bm25_leaves_out_chunks_with_no_shared_term():
    assert [c.chunk_id for c, _ in BM25Index(CHUNKS).search("export", "staff")] == ["d2::0"]


def test_rrf_rewards_chunks_in_both_lists():
    a, b, c = CHUNKS
    fused = reciprocal_rank_fusion([[(a, 0), (b, 0)], [(c, 0), (b, 0)]], k=60)
    assert [x.chunk_id for x, _ in fused] == ["d1::0", "d0::0", "d2::0"]
    assert fused[0][1] == 2 / 62


def test_no_staff_chunk_reaches_public_on_the_real_corpus():
    chunks = make_chunks(load_corpus(DEFAULT_RAW_DIR), "sections+context")
    bm25 = BM25Index(chunks)
    hits = bm25.search("refund exception escalation staff internal", "public", 50)
    assert hits and all(c.access == "public" for c, _ in hits)
