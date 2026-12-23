"""Write a grounded answer for each benchmark question with the best retrieval setup.

Retrieval: section chunks with a context line, dense search, top 5 (step 6;
hybrid search and the reranker did not beat it). The 5 chunks are numbered and
put, with their document title and section, into the grounded prompt in
prompts/grounded.txt. The chat model is called at temperature 0. Each saved
answer keeps the exact passages it was given, so it can be checked by hand.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from rag_v1.baseline import RESULTS_DIR, make_search
from rag_v1.benchmark import DEFAULT_CSV, Question, load_benchmark
from rag_v1.chunking import Chunk, make_chunks
from rag_v1.embeddings import OpenAICompatibleEmbedder
from rag_v1.ingest import DEFAULT_RAW_DIR, PACKAGE_ROOT, load_corpus

DEFAULT_PROMPT = PACKAGE_ROOT / "prompts" / "grounded.txt"
# Who is asking, by search role. Staff-only questions come from support agents.
WHO = {"public": "Pennant customers", "staff": "Pennant support agents"}


def not_found_sentence(template: str) -> str:
    m = re.search(r'reply exactly: "([^"]+)"', template)
    if not m:
        raise ValueError('the prompt must contain: reply exactly: "<not-found sentence>"')
    return m.group(1)


def format_passages(chunks: list[Chunk]) -> str:
    """[n] Document title > Section, then the section text."""
    blocks = []
    for n, c in enumerate(chunks, start=1):
        section = c.heading or "Introduction"
        blocks.append(f"[{n}] {c.title} > {section}\n{c.text}")
    return "\n\n".join(blocks)


def build_prompt(template: str, role: str, chunks: list[Chunk]) -> str:
    return template.format(who=WHO[role], passages=format_passages(chunks))


def is_exact_not_found(answer: str, sentence: str) -> bool:
    """Exactly the sentence; surrounding whitespace and wrapping quotes aside."""
    return answer.strip().strip('"').strip() == sentence


class ChatModel:
    def __init__(self, model: str, api_key_env: str, base_url: str | None, temperature: float = 0.0):
        from openai import OpenAI

        key = os.environ.get(api_key_env)
        if not key:
            raise SystemExit(f"{api_key_env} is not set (load it from .env first)")
        self.model, self.temperature = model, temperature
        self.client = OpenAI(api_key=key, base_url=base_url)

    def answer(self, system: str, question: str) -> dict:
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.model, temperature=self.temperature,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": question}])
        usage = resp.usage
        return {"answer": resp.choices[0].message.content or "",
                "latency_ms": round((time.perf_counter() - t0) * 1000),
                "usage": {"prompt_tokens": usage.prompt_tokens,
                          "completion_tokens": usage.completion_tokens} if usage else None}


def answer_all(questions: list[Question], chunks: list[Chunk], search, chat, template: str,
               k: int = 5) -> list[dict]:
    rows = []
    for qi, q in enumerate(questions):
        hits = [c for c, _ in search(qi, q.role, k)]
        out = chat.answer(build_prompt(template, q.role, hits), q.text)
        rows.append({
            "qid": q.qid, "half": q.half, "type": q.type, "role": q.role, "question": q.text,
            "gold_docs": sorted({g.doc for g in q.golds}),
            "passages": [{"n": n, "chunk_id": c.chunk_id, "doc": c.doc, "title": c.title,
                          "section": c.heading or "Introduction", "access": c.access, "text": c.text}
                         for n, c in enumerate(hits, start=1)],
            **out,
        })
    return rows


def not_found_report(rows: list[dict], sentence: str) -> str:
    nf = [r for r in rows if r["type"] == "not found"]
    exact = [r for r in nf if is_exact_not_found(r["answer"], sentence)]
    lines = [f'not-found questions: {len(exact)} of {len(nf)} got exactly "{sentence}"']
    for r in nf:
        if r not in exact:
            lines.append(f"  {r['qid']} {r['question']}\n    -> {r['answer']}")
    wrong = [r for r in rows if r["type"] != "not found" and is_exact_not_found(r["answer"], sentence)]
    lines.append(f"questions with an answer that got the not-found sentence: {len(wrong)}")
    for r in wrong:
        lines.append(f"  {r['qid']} {r['question']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--chat-model", required=True, help="e.g. openai/gpt-4.1-mini")
    parser.add_argument("--chat-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--embed-model", default="openai/text-embedding-3-small")
    parser.add_argument("--embed-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--chunking", default="sections+context")
    parser.add_argument("--k", type=int, default=5, help="passages per question")
    parser.add_argument("--prompt", type=Path, default=DEFAULT_PROMPT)
    parser.add_argument("--env-file", type=Path, default=PACKAGE_ROOT.parent / ".env")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--half", choices=["tune", "held-out", "all"], default="tune",
                        help="questions to answer (default: tune; held-out once, at the end)")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.env_file.exists():
        from dotenv import load_dotenv
        load_dotenv(args.env_file)

    template = args.prompt.read_text(encoding="utf-8")
    sentence = not_found_sentence(template)
    chunks = make_chunks(load_corpus(args.raw_dir), args.chunking)
    questions = [q for q in load_benchmark(args.csv) if args.half in ("all", q.half)]
    embedder = OpenAICompatibleEmbedder(args.embed_model, args.embed_key_env, args.base_url)
    search = make_search("dense", chunks, questions, embedder)
    chat = ChatModel(args.chat_model, args.chat_key_env, args.base_url)
    rows = answer_all(questions, chunks, search, chat, template, args.k)

    setup = args.chunking.replace("+", "-")
    out = args.out or RESULTS_DIR / f"answers-{setup}-dense-{args.chat_model.split('/')[-1]}-{args.half}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "run": {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "chat_model": args.chat_model, "temperature": 0.0, "base_url": args.base_url,
                "embed_model": args.embed_model, "chunking": args.chunking, "retriever": "dense",
                "passages": args.k, "half": args.half,
                "prompt_file": args.prompt.relative_to(PACKAGE_ROOT).as_posix()
                if args.prompt.is_relative_to(PACKAGE_ROOT) else str(args.prompt),
                "prompt_template": template, "not_found_sentence": sentence},
        "answers": rows,
    }, indent=1, ensure_ascii=False), encoding="utf-8")

    tokens = sum((r["usage"] or {}).get("prompt_tokens", 0) + (r["usage"] or {}).get("completion_tokens", 0)
                 for r in rows)
    print(f"{len(rows)} answers from {args.chat_model} ({tokens} tokens), {embedder.calls} embedding call(s)")
    print(not_found_report(rows, sentence))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
