from ast import mod
import json
import os
from typing import List, Dict, Any
from openai import OpenAI
import aiofiles  # Required for async file I/O

# Try to load from .env file if it exists
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass  # dotenv not installed, that's fine


client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY") or "your_openrouter_api_key_here",
)


class OpenAIEmbeddingSystem:

    def __init__(self):
        # self.input_directory = "../data/chunks/ouput/"
        self.output_directory = "../data/chunks/output/"

    def embedder(self, model, input):

        response = client.embeddings.create(
            model=model,
            input=input,
            encoding_format="float",
        )

        return response.data.embedding
