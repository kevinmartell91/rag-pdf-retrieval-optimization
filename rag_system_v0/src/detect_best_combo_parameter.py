import json
import os
import asyncio
from typing import Dict, Any, List
from pdf_processors.unstructured.custom_procesor import (
    UnstructuredProcessor,
)
from chunkers.chunker_system import ChunkerSystem
from vector_db_processors.lance_db import RAGRetriever
from retrievers.retriever_manager import RetrieverManager

# from embedding_processors.openai_embeddings import OpenAIEmbeddingSystem
from combo_parameters import combo_dict as combo_configuration


def build_lancedb(chunks, cfg: any, retriever_manager: RetrieverManager = None):
    """
    Build or load a LanceDB retriever for the given configuration.
    If retriever_manager is provided, it will check for existing retrievers first.
    """
    table_name = "_".join([str(v) for v in cfg.values()])

    # Check if retriever already exists
    if retriever_manager:
        existing_retriever = retriever_manager.get_retriever_by_config(cfg)
        if existing_retriever:
            print(f"Using existing retriever: {table_name}")
            return existing_retriever

    # Create new retriever
    retriever = RAGRetriever(
        model_provider="openai",
        model_name=cfg["embedding_model"],
        table_name=table_name,
    )
    retriever.add_texts(chunks)

    # Store the retriever if manager is provided
    if retriever_manager:
        retriever_manager.store_retriever(
            retriever=retriever,
            config=cfg,
            description=f"Retriever for {cfg['chunker']} chunking with {cfg['embedding_model']}",
        )

    return retriever


def test_retriever(retriever: RAGRetriever):
    print("=== Loading an Existing Retriever ===")

    # Load the retriever we just stored
    # loaded_retriever = retriever_manager.load_retriever(table_name)
    table_name = "unstructured_text-embedding-3-large_semantic_300.lance"
    if retriever:
        print(f"Successfully loaded retriever: {table_name}")

        # Test searching with the loaded retriever
        results = retriever.search("machine learning", top_k=10)
        print(f"Search results: {len(results)} documents found")
        if not results.empty:
            print("Top result:", results.iloc[0]["text"][:100] + "...")


def evaluate_rag(retriever, questions):
    pass


async def rag_system_pipeline():

    # Initialize processors
    pdf_processor = UnstructuredProcessor()
    chunker = ChunkerSystem()
    retriever_manager = RetrieverManager()
    # embedder = chunker.embedder()

    # ETL stage -> extracting text from pdf
    # doc_path = await pdf_processor.process_files(cfg["parser"])
    doc_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "data",
        "pdf_to_text",
        "unstructured_105688726e097505beef4934896193ac51295037.json",
    )

    # Findinf the best hyper paremeters
    # Grid search from combo configuration
    for cfg in combo_configuration:
        if cfg["chunker"] == "semantic":
            print("cfg => ", cfg)

            chunks = await chunker.generate_chunks(doc_path, cfg)
            retriever = build_lancedb(chunks, cfg, retriever_manager)
            test_retriever(retriever)
            # eval_metrics = evaluate_rag(retriever, questions)
            # log_metrics(chunk_size, overlap, eval_metrics)


# Run the async function
if __name__ == "__main__":
    asyncio.run(rag_system_pipeline())
