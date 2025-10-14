#!/usr/bin/env python3
"""
Command-line interface for managing stored retrievers.
Usage examples:
    python retriever_cli.py list
    python retriever_cli.py info <table_name>
    python retriever_cli.py delete <table_name>
    python retriever_cli.py search <table_name> <query>
"""

import sys
import argparse
from retriever_manager import RetrieverManager


def list_retrievers():
    """List all stored retrievers"""
    manager = RetrieverManager()
    retrievers = manager.list_retrievers()

    if not retrievers:
        print("No retrievers found.")
        return

    print(f"Found {len(retrievers)} stored retrievers:")
    print("-" * 80)

    for retriever in retrievers:
        print(f"Table Name: {retriever['table_name']}")
        print(f"Description: {retriever['description']}")
        print(f"Created: {retriever['created_at']}")
        print(f"Rows: {retriever['table_info']['num_rows']}")
        print(f"Config: {retriever['config']}")
        print("-" * 80)


def show_info(table_name):
    """Show detailed information about a specific retriever"""
    manager = RetrieverManager()
    info = manager.get_retriever_info(table_name)

    if not info:
        print(f"Retriever '{table_name}' not found.")
        return

    print(f"Retriever Information: {table_name}")
    print("=" * 50)
    print(f"Description: {info['description']}")
    print(f"Created: {info['created_at']}")
    print(f"Number of rows: {info['table_info']['num_rows']}")
    print(f"Schema: {info['table_info']['schema']}")
    print(f"Configuration: {info['config']}")


def delete_retriever(table_name):
    """Delete a specific retriever"""
    manager = RetrieverManager()

    # Confirm deletion
    confirm = input(
        f"Are you sure you want to delete retriever '{table_name}'? (y/N): "
    )
    if confirm.lower() != "y":
        print("Deletion cancelled.")
        return

    success = manager.delete_retriever(table_name)
    if success:
        print(f"Successfully deleted retriever: {table_name}")
    else:
        print(f"Failed to delete retriever: {table_name}")


def search_retriever(table_name, query, top_k=5):
    """Search using a specific retriever"""
    manager = RetrieverManager()
    retriever = manager.load_retriever(table_name)

    if not retriever:
        print(f"Retriever '{table_name}' not found or could not be loaded.")
        return

    print(f"Searching '{query}' in retriever '{table_name}'...")
    print("=" * 50)

    results = retriever.search(query, top_k=top_k)

    if results.empty:
        print("No results found.")
        return

    print(f"Found {len(results)} results:")
    print("-" * 50)

    for i, (idx, row) in enumerate(results.iterrows(), 1):
        print(f"{i}. Score: {row.get('_distance', 'N/A')}")
        print(f"   Text: {row['text'][:200]}...")
        print()


def main():
    parser = argparse.ArgumentParser(description="Manage stored retrievers")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # List command
    subparsers.add_parser("list", help="List all stored retrievers")

    # Info command
    info_parser = subparsers.add_parser(
        "info", help="Show information about a retriever"
    )
    info_parser.add_argument("table_name", help="Name of the table/retriever")

    # Delete command
    delete_parser = subparsers.add_parser("delete", help="Delete a retriever")
    delete_parser.add_argument(
        "table_name", help="Name of the table/retriever to delete"
    )

    # Search command
    search_parser = subparsers.add_parser("search", help="Search using a retriever")
    search_parser.add_argument("table_name", help="Name of the table/retriever")
    search_parser.add_argument("query", help="Search query")
    search_parser.add_argument(
        "--top-k", type=int, default=5, help="Number of results to return"
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    try:
        if args.command == "list":
            list_retrievers()
        elif args.command == "info":
            show_info(args.table_name)
        elif args.command == "delete":
            delete_retriever(args.table_name)
        elif args.command == "search":
            search_retriever(args.table_name, args.query, args.top_k)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
