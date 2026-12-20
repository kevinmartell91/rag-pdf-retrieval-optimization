from rag_v1.ingest import DEFAULT_RAW_DIR, Document, load_corpus
from rag_v1.token_estimate import estimate, report


def doc(doc_id: str, access: str, words: int) -> Document:
    return Document(doc_id=doc_id, title=doc_id, access=access, source=f"{doc_id}.md",
                    text=" ".join(["word"] * words))


def test_tokens_are_words_times_ratio():
    e = estimate("x", [doc("a", "public", 100), doc("b", "staff", 50)])
    assert (e.documents, e.words, e.tokens) == (2, 150, round(150 * 1.33))


def test_report_splits_by_role():
    docs = [doc("a", "public", 300), doc("b", "staff", 100)]
    out = report(docs)
    assert "visible to public        1     300     399" in out
    assert "visible to staff         2     400     532" in out


def test_real_corpus_words():
    docs = load_corpus(DEFAULT_RAW_DIR)
    assert estimate("all", docs).words == 7137
