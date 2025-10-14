from ast import mod
import json
from typing import List, Dict, Any
import aiofiles  # Required for async file I/O


class ChunkerSystem:

    def __init__(self):
        # self.input_directory = "../data/chunks/ouput/"
        self.output_directory = "../data/chunks/output/"

    def _load_document_as_text(self, file_path):
        data = None

        # read file
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # concatenate document into a string
        full_text = ""
        for elm in data:
            full_text += elm.get("text", "") + "\n"

        return full_text

    async def save(self, chunks: List[Any], cfg: Any) -> None:

        filename = ("_").join([str(v) for v in cfg.values()])
        filename = self.output_directory + filename + ".json"
        print("filename => ", filename)
        async with aiofiles.open(filename, "w") as f:
            await f.write(json.dumps(chunks, indent=4))

    async def chunk_pdf(self, file_path, chunk_size, overlap) -> list[str]:

        # concatenate document into a string
        full_text = self._load_document_as_text(file_path)

        # chunking
        chunks = []
        start = 0
        id = 0
        while start < len(full_text):
            end = start + chunk_size
            chunks.append({f"{id}": full_text[start:end]})
            start += chunk_size - overlap
            id += 1

        return chunks

    async def chunk_pdf_by_sentence(self, file_path, max_sentence: int) -> list[str]:

        # concatenate document into a string
        full_text = self._load_document_as_text(file_path)

        # chunking
        chunks = []
        chunk = ""
        id = 0
        for i, sentence in enumerate(full_text.split(". "), 1):
            chunk += f" {sentence}."
            if i % max_sentence == 0:
                chunks.append({f"{id}": chunk})
                chunk = ""
                id += 1
        return chunks

    async def chuck_pdf_semantic(self, file_path, cfg: Any) -> list[str]:

        import nltk

        nltk.download("punkt")  # Only needed once to download the tokenizer model
        nltk.download("punkt_tab")
        from nltk.tokenize import sent_tokenize

        from transformers import AutoTokenizer
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity

        max_tokens = int(cfg["max_tokens"])
        full_text = self._load_document_as_text(file_path)
        sentences = sent_tokenize(full_text)

        model = SentenceTransformer("all-MiniLM-L6-v2")
        tokenizer = AutoTokenizer.from_pretrained(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        embeddings = model.encode(sentences)

        # group sentence based on similiarties
        chunks = []
        current_chunk = [sentences[0]]
        current_token_count = len(
            tokenizer.encode(sentences[0], add_special_tokens=False)
        )
        idx = 0
        for i in range(1, len(sentences)):
            sim = cosine_similarity([embeddings[i]], [embeddings[i - 1]])[0][0]
            sentence_token_count = len(
                tokenizer.encode(sentences[i], add_special_tokens=False)
            )
            if sim >= 0.70 and sentence_token_count + current_token_count >= max_tokens:
                print(f"{i} - sim", sim)
                current_chunk.append(sentences[i])
            else:
                chunks.append({f"{idx}": (" ".join(current_chunk))})
                current_chunk = [sentences[i]]
                current_token_count = sentence_token_count
                idx += 1

        chunks.append({f"{idx}": (" ".join(current_chunk))})

        return chunks

    async def chuck_pdf_semantic_openai(self, file_path, cfg: Any) -> list[str]:
        """
        Semantic chunking using OpenAI embedding models and tokenizer.
        Same input parameters, behavior, and output as chuck_pdf_semantic but uses only OpenAI.
        """
        from openai import OpenAI
        import os
        import numpy as np

        max_tokens = int(cfg["max_tokens"])
        embedding_model = cfg["embedding_model"]

        # Initialize OpenAI client
        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY"),
        )

        full_text = self._load_document_as_text(file_path)

        # Simple sentence splitting using period as delimiter
        sentences = [s.strip() for s in full_text.split(".") if s.strip()]
        sentences = [s + "." if not s.endswith(".") else s for s in sentences]

        def cosine_similarity(a, b):
            """Calculate cosine similarity between two vectors"""
            dot_product = np.dot(a, b)
            norm_a = np.linalg.norm(a)
            norm_b = np.linalg.norm(b)
            if norm_a == 0 or norm_b == 0:
                return 0
            return dot_product / (norm_a * norm_b)

        def count_tokens_openai(text):
            """Count tokens using OpenAI's tiktoken"""
            try:
                import tiktoken

                # Use the encoding for the embedding model
                if "text-embedding-3" in embedding_model:
                    encoding = tiktoken.get_encoding("cl100k_base")
                elif "text-embedding-ada" in embedding_model:
                    encoding = tiktoken.get_encoding("cl100k_base")
                else:
                    encoding = tiktoken.get_encoding("cl100k_base")  # Default
                return len(encoding.encode(text))
            except ImportError:
                # Fallback: rough estimation (4 chars per token)
                return len(text) // 4

        # Get embeddings from OpenAI
        embeddings = []
        batch_size = 100  # Process sentences in batches to avoid API limits

        for i in range(0, len(sentences), batch_size):
            batch_sentences = sentences[i : i + batch_size]

            try:
                response = client.embeddings.create(
                    model=embedding_model,
                    input=batch_sentences,
                    encoding_format="float",
                )

                batch_embeddings = [data.embedding for data in response.data]
                embeddings.extend(batch_embeddings)

            except Exception as e:
                print(f"Error getting embeddings for batch {i//batch_size + 1}: {e}")
                # Fallback: use zero embeddings for this batch
                batch_embeddings = [
                    [0.0] * 1536 for _ in batch_sentences
                ]  # Default embedding size
                embeddings.extend(batch_embeddings)

        embeddings = np.array(embeddings)

        # Group sentences based on similarities
        chunks = []
        current_chunk = [sentences[0]]
        current_token_count = count_tokens_openai(sentences[0])
        idx = 0

        for i in range(1, len(sentences)):
            sim = cosine_similarity(embeddings[i], embeddings[i - 1])
            sentence_token_count = count_tokens_openai(sentences[i])

            if sim >= 0.70 and sentence_token_count + current_token_count <= max_tokens:
                print(f"Sentence {i} - similarity: {sim:.3f}")
                current_chunk.append(sentences[i])
                current_token_count += sentence_token_count
            else:
                chunks.append({f"{idx}": (" ".join(current_chunk))})
                current_chunk = [sentences[i]]
                current_token_count = sentence_token_count
                idx += 1

        chunks.append({f"{idx}": (" ".join(current_chunk))})

        return chunks

    def semantic_chunk_with_similarity():

        import openai
        import tiktoken
        import numpy as np
        from sklearn.metrics.pairwise import cosine_similarity
        from unstructured.partition.auto import partition
        import lancedb
        import pandas as pd

        # CONFIG
        MAX_TOKENS = 300
        SIMILARITY_THRESHOLD = 0.85
        EMBEDDING_MODEL = "text-embedding-ada-002"

        # Tokenizer
        tokenizer = tiktoken.encoding_for_model("gpt-3.5-turbo")

        def embed_texts(texts):
            response = openai.Embedding.create(input=texts, model=EMBEDDING_MODEL)
            return [data["embedding"] for data in response["data"]]

        def semantic_chunk_with_similarity(file_path):
            elements = partition(filename=file_path)
            blocks = [el.text.strip() for el in elements if el.text and el.text.strip()]
            embeddings = embed_texts(blocks)

            chunks = []
            current_chunk = [blocks[0]]
            current_tokens = len(tokenizer.encode(blocks[0]))

            for i in range(1, len(blocks)):
                sim = cosine_similarity([embeddings[i]], [embeddings[i - 1]])[0][0]
                block_tokens = len(tokenizer.encode(blocks[i]))

                if (
                    sim >= SIMILARITY_THRESHOLD
                    and current_tokens + block_tokens <= MAX_TOKENS
                ):
                    current_chunk.append(blocks[i])
                    current_tokens += block_tokens
                else:
                    chunks.append(" ".join(current_chunk))
                    current_chunk = [blocks[i]]
                    current_tokens = block_tokens

            if current_chunk:
                chunks.append(" ".join(current_chunk))

            chunk_embeddings = embed_texts(chunks)

            return [
                {
                    "chunk_id": f"chunk_{i}",
                    "text": chunk,
                    "tokens": len(tokenizer.encode(chunk)),
                    "embedding": chunk_embeddings[i],
                }
                for i, chunk in enumerate(chunks)
            ]

        def index_chunks_lancedb(chunks, db_path="rag_index"):
            db = lancedb.connect(db_path)
            schema = {
                "chunk_id": str,
                "text": str,
                "tokens": int,
                "embedding": lancedb.vector(1536),  # Ada-002 has 1536 dimensions
            }

            data = pd.DataFrame(chunks)
            table = db.create_table(
                "semantic_chunks", data=data, schema=schema, mode="overwrite"
            )
            return table

        def query_lancedb(table, query_text, top_k=5):
            query_embedding = embed_texts([query_text])[0]
            results = table.search(query_embedding).limit(top_k).to_df()
            return results

    async def generate_chunks(self, doc_path: str, cfg: Any):

        chunks = None
        # # Chunking stage -> based on chunker type
        # if cfg["chunker"] == "fixed_size":
        #     chunks = await self.chunk_pdf(doc_path, cfg["chunk_size"], cfg["overlap"])

        # elif cfg["chunker"] == "sentence":
        # chunks = await self.chunk_pdf_by_sentence(doc_path, int(cfg["max_sentences"]))

        if cfg["chunker"] == "semantic":
            # Use OpenAI embeddings for semantic chunking if embedding model is OpenAI
            embedding_model = cfg.get("embedding_model", "")
            if "text-embedding" in embedding_model:
                chunks = await self.chuck_pdf_semantic_openai(doc_path, cfg)
            else:
                # Fallback to sentence-transformers based semantic chunking
                chunks = await self.chuck_pdf_semantic(doc_path, cfg)

        else:
            pass

        if chunks is not None:
            # print(json.dumps(chunks, indent=4))
            await self.save(chunks, cfg)
            return chunks

        return None
