"""
Example script showing how to use the retriever storage system.
This demonstrates how to store, load, and manage retrievers.
"""

import asyncio
from retriever_manager import RetrieverManager
from vector_db_processors.lance_db import RAGRetriever


async def example_usage():
    """Example of how to use the retriever storage system"""

    # Initialize the retriever manager
    retriever_manager = RetrieverManager()

    # Example configuration
    config = {
        "parser": "unstructured",
        "embedding_model": "text-embedding-3-small",
        "chunker": "semantic",
        "max_tokens": 300,
    }

    # Example chunks (in real usage, these would come from your chunking process)
    example_chunks = [
        "This is an example document chunk about machine learning.",
        "Another chunk discussing natural language processing techniques.",
        "A third chunk covering deep learning architectures.",
    ]

    print("=== Creating and Storing a Retriever ===")

    # Create a new retriever
    retriever = RAGRetriever(
        model_provider="openai",
        model_name=config["embedding_model"],
        table_name="_".join([str(v) for v in config.values()]),
    )

    # Add texts to the retriever
    retriever.add_texts(example_chunks)

    # Store the retriever with metadata
    table_name = retriever_manager.store_retriever(
        retriever=retriever,
        config=config,
        description="Example retriever for semantic chunking with small embeddings",
    )

    print(f"Stored retriever with table name: {table_name}")

    print("\n=== Listing All Stored Retrievers ===")

    # List all stored retrievers
    stored_retrievers = retriever_manager.list_retrievers()
    for retriever_info in stored_retrievers:
        print(f"Table: {retriever_info['table_name']}")
        print(f"  Description: {retriever_info['description']}")
        print(f"  Created: {retriever_info['created_at']}")
        print(f"  Config: {retriever_info['config']}")
        print()

    print("=== Loading an Existing Retriever ===")

    # Load the retriever we just stored
    loaded_retriever = retriever_manager.load_retriever(table_name)
    if loaded_retriever:
        print(f"Successfully loaded retriever: {table_name}")

        # Test searching with the loaded retriever
        results = loaded_retriever.search("machine learning", top_k=2)
        print(f"Search results: {len(results)} documents found")
        if not results.empty:
            print("Top result:", results.iloc[0]["text"][:100] + "...")

    print("\n=== Finding Retriever by Configuration ===")

    # Find a retriever by configuration
    found_retriever = retriever_manager.get_retriever_by_config(config)
    if found_retriever:
        print(f"Found retriever by config: {found_retriever.table_name}")
    else:
        print("No retriever found for this configuration")

    print("\n=== Getting Retriever Information ===")

    # Get detailed information about a retriever
    retriever_info = retriever_manager.get_retriever_info(table_name)
    if retriever_info:
        print(f"Retriever info for {table_name}:")
        print(f"  Number of rows: {retriever_info['table_info']['num_rows']}")
        print(f"  Schema: {retriever_info['table_info']['schema']}")


def demonstrate_retriever_management():
    """Demonstrate basic retriever management operations"""

    retriever_manager = RetrieverManager()

    print("=== Retriever Management Demo ===")

    # List all existing retrievers
    print("Existing retrievers:")
    retrievers = retriever_manager.list_retrievers()
    if retrievers:
        for retriever in retrievers:
            print(f"  - {retriever['table_name']}: {retriever['description']}")
    else:
        print("  No retrievers found")

    # Show how to delete a retriever (commented out to avoid accidental deletion)
    # retriever_manager.delete_retriever("table_name_here")


if __name__ == "__main__":
    print("Running retriever storage example...")
    asyncio.run(example_usage())
    print("\n" + "=" * 50 + "\n")
    demonstrate_retriever_management()
