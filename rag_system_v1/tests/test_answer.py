from rag_v1.answer import (DEFAULT_PROMPT, answer_all, build_prompt, is_exact_not_found,
                           not_found_report, not_found_sentence)
from rag_v1.baseline import make_search
from rag_v1.benchmark import DEFAULT_CSV, load_benchmark
from rag_v1.chunking import make_chunks
from rag_v1.ingest import DEFAULT_RAW_DIR, load_corpus

TEMPLATE = DEFAULT_PROMPT.read_text(encoding="utf-8")
SENTENCE = "I couldn't find that in the Pennant help center."


def test_prompt_has_the_not_found_sentence_and_numbered_passages():
    assert not_found_sentence(TEMPLATE) == SENTENCE
    chunks = make_chunks(load_corpus(DEFAULT_RAW_DIR), "sections+context")[:2]
    prompt = build_prompt(TEMPLATE, "public", chunks)
    assert "Pennant customers" in prompt and "{" not in prompt
    assert f"[1] {chunks[0].title} > Introduction\n{chunks[0].text}" in prompt
    assert f"[2] {chunks[1].title} > {chunks[1].heading}\n{chunks[1].text}" in prompt
    assert "Pennant support agents" in build_prompt(TEMPLATE, "staff", chunks)


def test_exact_not_found():
    assert is_exact_not_found(f' "{SENTENCE}"\n', SENTENCE)
    assert not is_exact_not_found(SENTENCE + " [1]", SENTENCE)
    assert not is_exact_not_found("Sorry, " + SENTENCE, SENTENCE)


class EchoChat:
    """Says not-found unless the question is about the Trash. No API calls."""
    def answer(self, system, question):
        text = "Notes stay 30 days [1]." if "deleted" in question else SENTENCE
        return {"answer": text, "latency_ms": 0, "usage": None}


def test_answers_keep_their_passages_and_report_counts():
    from test_baseline import FakeEmbedder
    chunks = make_chunks(load_corpus(DEFAULT_RAW_DIR), "sections+context")
    questions = [q for q in load_benchmark(DEFAULT_CSV) if q.half == "tune"]
    search = make_search("dense", chunks, questions, FakeEmbedder())
    rows = answer_all(questions, chunks, search, EchoChat(), TEMPLATE)
    assert len(rows) == 25 and all(len(r["passages"]) == 5 for r in rows)
    assert all(p["access"] == "public" for r in rows if r["role"] == "public" for p in r["passages"])
    report = not_found_report(rows, SENTENCE)
    assert report.startswith("not-found questions: 3 of 3 got exactly")
