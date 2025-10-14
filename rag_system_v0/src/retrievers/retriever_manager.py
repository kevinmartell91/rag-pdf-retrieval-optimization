import json
import os
from typing import Dict, List, Optional
from datetime import datetime
import lancedb
from vector_db_processors.lance_db import RAGRetriever


class RetrieverManager:
    """
    Manages storage and retrieval of RAG retrievers.
    Provides methods to save, load, and list stored retrievers.
    """

    def __init__(
        self,
        db_path: str = "../data/vectordb/",
        metadata_path: str = "../data/retriever_metadata.json",
    ):
        self.db_path = db_path
        self.metadata_path = metadata_path
        self.metadata = self._load_metadata()

    def _load_metadata(self) -> Dict:
        """Load retriever metadata from file"""
        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, "r") as f:
                return json.load(f)
        return {}

    def _save_metadata(self):
        """Save retriever metadata to file"""
        os.makedirs(os.path.dirname(self.metadata_path), exist_ok=True)
        with open(self.metadata_path, "w") as f:
            json.dump(self.metadata, f, indent=4)

    def store_retriever(
        self, retriever: RAGRetriever, config: Dict, description: str = ""
    ):
        """
        Store a retriever with its configuration and metadata

        Args:
            retriever: The RAGRetriever instance to store
            config: Configuration used to create the retriever
            description: Optional description of the retriever
        """
        table_name = retriever.table_name

        # Store metadata
        self.metadata[table_name] = {
            "config": config,
            "description": description,
            # "table_info": retriever.get_table_info(),
            "created_at": datetime.now().isoformat(),
        }
        self._save_metadata()

        print(f"Stored retriever: {table_name}")
        return table_name

    def load_retriever(self, table_name: str) -> Optional[RAGRetriever]:
        """
        Load a stored retriever by table name

        Args:
            table_name: Name of the table to load

        Returns:
            RAGRetriever instance or None if not found
        """
        if table_name not in self.metadata:
            print(f"Retriever metadata not found for: {table_name}")
            return None

        config = self.metadata[table_name]["config"]

        try:
            retriever = RAGRetriever.load_retriever(
                table_name=table_name,
                model_provider=config.get("model_provider", "openai"),
                model_name=config["embedding_model"],
                db_path=self.db_path,
            )
            print(f"Loaded retriever: {table_name}")
            return retriever
        except Exception as e:
            print(f"Error loading retriever {table_name}: {e}")
            return None

    def list_retrievers(self) -> List[Dict]:
        """
        List all stored retrievers with their metadata

        Returns:
            List of retriever metadata dictionaries
        """
        return [
            {"table_name": table_name, **metadata}
            for table_name, metadata in self.metadata.items()
        ]

    def get_retriever_by_config(self, config: Dict) -> Optional[RAGRetriever]:
        """
        Find and load a retriever by configuration parameters

        Args:
            config: Configuration dictionary to match

        Returns:
            RAGRetriever instance or None if not found
        """
        # Create the same table name that would be generated
        expected_table_name = "_".join([str(v) for v in config.values()])

        for table_name, metadata in self.metadata.items():
            if metadata["config"] == config or table_name == expected_table_name:
                return self.load_retriever(table_name)

        return None

    def delete_retriever(self, table_name: str) -> bool:
        """
        Delete a stored retriever

        Args:
            table_name: Name of the table to delete

        Returns:
            True if successful, False otherwise
        """
        try:
            # Remove from database
            db = lancedb.connect(self.db_path)
            if table_name in db.table_names():
                db.drop_table(table_name)

            # Remove from metadata
            if table_name in self.metadata:
                del self.metadata[table_name]
                self._save_metadata()

            print(f"Deleted retriever: {table_name}")
            return True
        except Exception as e:
            print(f"Error deleting retriever {table_name}: {e}")
            return False

    def get_retriever_info(self, table_name: str) -> Optional[Dict]:
        """
        Get information about a stored retriever

        Args:
            table_name: Name of the table

        Returns:
            Metadata dictionary or None if not found
        """
        return self.metadata.get(table_name)
