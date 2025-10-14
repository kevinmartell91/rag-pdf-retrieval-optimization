# Retriever Storage System

This document explains how to store and manage retrievers in your RAG system.

## Overview

The retriever storage system allows you to:

- **Store retrievers** with their configurations and metadata
- **Load existing retrievers** instead of recreating them
- **List and manage** all stored retrievers
- **Search and query** stored retrievers

## Components

### 1. Enhanced RAGRetriever Class (`vector_db_processors/lance_db.py`)

The `RAGRetriever` class has been enhanced to:

- Check for existing tables before creating new ones
- Load existing tables automatically
- Provide metadata about the retriever

### 2. RetrieverManager Class (`retrievers/retriever_manager.py`)

The `RetrieverManager` class provides methods to:

- Store retrievers with metadata
- Load existing retrievers
- List all stored retrievers
- Find retrievers by configuration
- Delete retrievers
- Get retriever information

### 3. Command Line Interface (`retrievers/retriever_cli.py`)

A CLI tool for managing retrievers from the command line.

## Usage Examples

### Basic Usage in Your Pipeline

```python
from retrievers.retriever_manager import RetrieverManager
from vector_db_processors.lance_db import RAGRetriever

# Initialize the manager
retriever_manager = RetrieverManager()

# Your configuration
config = {
    "parser": "unstructured",
    "embedding_model": "text-embedding-3-small",
    "chunker": "semantic",
    "max_tokens": 300,
}

# Create or load retriever
table_name = "_".join([str(v) for v in config.values()])

# Check if retriever already exists
existing_retriever = retriever_manager.get_retriever_by_config(config)
if existing_retriever:
    print("Using existing retriever")
    retriever = existing_retriever
else:
    print("Creating new retriever")
    retriever = RAGRetriever(
        model_provider="openai",
        model_name=config["embedding_model"],
        table_name=table_name,
    )
    retriever.add_texts(your_chunks)

    # Store the retriever
    retriever_manager.store_retriever(
        retriever=retriever,
        config=config,
        description="Semantic chunking with small embeddings"
    )

# Use the retriever
results = retriever.search("your query", top_k=5)
```

### Using the Command Line Interface

```bash
# List all stored retrievers
python retrievers/retriever_cli.py list

# Get information about a specific retriever
python retrievers/retriever_cli.py info unstructured_text-embedding-3-small_semantic_300

# Search using a retriever
python retrievers/retriever_cli.py search unstructured_text-embedding-3-small_semantic_300 "machine learning"

# Delete a retriever (with confirmation)
python retrievers/retriever_cli.py delete unstructured_text-embedding-3-small_semantic_300
```

### Programmatic Management

```python
from retrievers.retriever_manager import RetrieverManager

manager = RetrieverManager()

# List all retrievers
retrievers = manager.list_retrievers()
for retriever in retrievers:
    print(f"Table: {retriever['table_name']}")
    print(f"Description: {retriever['description']}")
    print(f"Rows: {retriever['table_info']['num_rows']}")

# Load a specific retriever
retriever = manager.load_retriever("your_table_name")

# Search with the loaded retriever
results = retriever.search("your query", top_k=5)
```

## Storage Locations

- **Vector Database**: `../data/vectordb/` (LanceDB tables)
- **Metadata**: `../data/retriever_metadata.json` (retriever configurations and info)

## Integration with Your Pipeline

Your `detect_best_combo_parameter.py` has been updated to:

1. Initialize a `RetrieverManager`
2. Check for existing retrievers before creating new ones
3. Store new retrievers with metadata
4. Reuse existing retrievers when possible

## Benefits

1. **Performance**: Avoid recreating retrievers that already exist
2. **Persistence**: Retrievers survive across pipeline runs
3. **Organization**: Track and manage multiple retriever configurations
4. **Efficiency**: Reuse embeddings and vector stores
5. **Experimentation**: Compare different retriever configurations easily

## File Structure

```
rag_system_v0/src/
├── vector_db_processors/
│   └── lance_db.py              # Enhanced RAGRetriever class
├── retrievers/
│   ├── retriever_manager.py     # RetrieverManager class
│   ├── retriever_cli.py         # Command line interface
│   ├── example_retriever_usage.py  # Usage examples
│   └── README_retriever_storage.md  # This documentation
└── detect_best_combo_parameter.py  # Updated pipeline
```

## Next Steps

1. Run your pipeline to start storing retrievers
2. Use the CLI to explore stored retrievers
3. Modify your evaluation pipeline to load existing retrievers
4. Experiment with different configurations and compare results
