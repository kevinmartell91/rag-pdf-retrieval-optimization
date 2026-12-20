"""Entry point: run the chunking/embedding combo search over the parsed PDF.

Usage (from rag_system_v0/):
    uv run python main.py
"""

import asyncio
import os
import sys

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")


def main():
    # Pipeline modules use imports and data paths relative to src/.
    sys.path.insert(0, SRC_DIR)
    os.chdir(SRC_DIR)

    from detect_best_combo_parameter import rag_system_pipeline

    asyncio.run(rag_system_pipeline())


if __name__ == "__main__":
    main()
