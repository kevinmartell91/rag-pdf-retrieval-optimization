"""
Why These Combos?
- Each embedding model appears exactly three times to ensure fair representation.
- Chunk sizes and overlaps are mixed to reflect both low and high granularity setups.
- This spread allows testing performance across lightweight and heavyweight configurations.
"""

combo_dict = [
    {
        "parser": "unstructured",
        "embedding_model": "text-embedding-3-small",
        "chunker": "fixed_size",
        "chunk_size": 512,
        "overlap": 64,
    },
    {
        "parser": "unstructured",
        "embedding_model": "text-embedding-3-small",
        "chunker": "fixed_size",
        "chunk_size": 256,
        "overlap": 32,
    },
    {
        "parser": "unstructured",
        "embedding_model": "text-embedding-3-small",
        "chunker": "sentence",
        "max_sentences": 3,
    },
    {
        "parser": "unstructured",
        "embedding_model": "text-embedding-3-large",
        "chunker": "semantic",
        "max_tokens": 300,
    },
    {
        "parser": "unstructured",
        "embedding_model": "text-embedding-3-large",
        "chunker": "fixed_size",
        "chunk_size": 512,
        "overlap": 64,
    },
    {
        "parser": "unstructured",
        "embedding_model": "text-embedding-3-large",
        "chunker": "fixed_size",
        "chunk_size": 256,
        "overlap": 32,
    },
    {
        "parser": "unstructured",
        "embedding_model": "text-embedding-ada-002",
        "chunker": "sentence",
        "max_sentences": 3,
    },
    {
        "parser": "unstructured",
        "embedding_model": "text-embedding-ada-002",
        "chunker": "semantic",
        "max_tokens": 300,
    },
    {
        "parser": "unstructured",
        "embedding_model": "text-embedding-ada-002",
        "chunker": "fixed_size",
        "chunk_size": 512,
        "overlap": 64,
    },
    {
        "parser": "unstructured",
        "embedding_model": "text-embedding-ada-002",
        "chunker": "fixed_size",
        "chunk_size": 256,
        "overlap": 32,
    },
    {
        "parser": "unstructured",
        "embedding_model": "text-embedding-ada-002",
        "chunker": "sentence",
        "max_sentences": 3,
    },
    {
        "parser": "unstructured",
        "embedding_model": "text-embedding-ada-002",
        "chunker": "semantic",
        "max_tokens": 300,
    },
]
