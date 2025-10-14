from lancedb.embeddings import get_registry
from lancedb.pydantic import LanceModel, Vector
import lancedb
import os


class RAGRetriever:
    def __init__(
        self,
        model_provider: str,
        model_name: str,
        db_path: str = "../data/vectordb/",
        table_name: str = "rag_table",
    ):
        # Create embedding function
        registry = get_registry()
        # Bridge env vars -> LanceDB registry var once per process
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            registry.set_var("OPENAI_API_KEY", api_key)

        # Use LanceDB variable syntax for sensitive keys
        # Prefer OPENAI_API_KEY; ensure it is set in env or via registry.set_var
        self.embedding_func = registry.get(model_provider).create(
            name=model_name, api_key="$var:OPENAI_API_KEY"
        )

        # Define schema
        class RAGSchema(LanceModel):
            text: str = self.embedding_func.SourceField()
            vector: Vector(self.embedding_func.ndims()) = (
                self.embedding_func.VectorField()
            )

        self.schema = RAGSchema
        self.db = lancedb.connect(db_path)
        self.table_name = table_name

        # Check if table exists, if not create it
        if table_name in self.db.table_names():
            self.table = self.db.open_table(table_name)
            print(f"Loaded existing table: {table_name}")
        else:
            self.table = self.db.create_table(table_name, schema=self.schema)
            print(f"Created new table: {table_name}")

    def add_texts(self, texts):
        """Add texts to the table, normalizing inputs from chunkers.

        Accepts a list where each element can be:
        - a plain string
        - a dict like {"id": "text"} (first value is used)
        """
        normalized_records = []
        for item in texts:
            if isinstance(item, dict):
                # Use the first value from the dict (text content)
                try:
                    text_value = next(iter(item.values()))
                except StopIteration:
                    text_value = ""
            else:
                text_value = str(item) if item is not None else ""
            normalized_records.append({"text": text_value})

        if normalized_records:
            self.table.add(normalized_records)

    def get_retriever(self):
        return self.table

    def search(self, query: str, top_k: int = 5):
        return self.table.search(query).limit(top_k).to_pandas()

    def get_table_info(self):
        """Get information about the current table"""
        return {
            "table_name": self.table_name,
            "num_rows": len(self.table),
            # "schema": (
            #     self.schema.__annotations__
            #     if hasattr(self.schema, "__annotations__")
            #     else None
            # ),
        }

    @classmethod
    def list_stored_retrievers(cls, db_path: str = "../data/vectordb/"):
        """List all stored retrievers in the database"""
        try:
            db = lancedb.connect(db_path)
            return db.table_names()
        except Exception as e:
            print(f"Error listing retrievers: {e}")
            return []

    @classmethod
    def load_retriever(
        cls,
        table_name: str,
        model_provider: str,
        model_name: str,
        db_path: str = "../data/vectordb/",
    ):
        """Load an existing retriever by table name"""
        retriever = cls(model_provider, model_name, db_path, table_name)
        return retriever
