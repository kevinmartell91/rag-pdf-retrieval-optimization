"""Embeddings through any OpenAI-compatible API (OpenAI, OpenRouter, a LiteLLM proxy).

Vectors are cached on disk by (model, text), so re-running the benchmark
does not pay for the same embeddings twice.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Protocol

import numpy as np

from rag_v1.ingest import PACKAGE_ROOT

CACHE_DIR = PACKAGE_ROOT / "data" / "cache"


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


class OpenAICompatibleEmbedder:
    def __init__(self, model: str, api_key_env: str, base_url: str | None = None,
                 batch_size: int = 100, cache_dir: Path = CACHE_DIR):
        from openai import OpenAI

        key = os.environ.get(api_key_env)
        if not key:
            raise SystemExit(f"{api_key_env} is not set (load it from .env first)")
        self.model = model
        self.client = OpenAI(api_key=key, base_url=base_url)
        self.batch_size = batch_size
        safe = model.replace("/", "_")
        self.cache_path = Path(cache_dir) / f"embeddings-{safe}.jsonl"
        self.cache = self._load_cache()
        self.calls = 0  # API requests made in this run

    def _load_cache(self) -> dict[str, list[float]]:
        cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.open(encoding="utf-8"):
                row = json.loads(line)
                cache[row["key"]] = row["vector"]
        return cache

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model}\n{text}".encode()).hexdigest()

    def embed(self, texts: list[str]) -> np.ndarray:
        missing = list(dict.fromkeys(t for t in texts if self._key(t) not in self.cache))
        if missing:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                for i in range(0, len(missing), self.batch_size):
                    batch = missing[i:i + self.batch_size]
                    resp = self.client.embeddings.create(model=self.model, input=batch)
                    self.calls += 1
                    for text, item in zip(batch, resp.data):
                        key = self._key(text)
                        self.cache[key] = item.embedding
                        f.write(json.dumps({"key": key, "vector": item.embedding}) + "\n")
        return np.array([self.cache[self._key(t)] for t in texts], dtype=np.float32)
