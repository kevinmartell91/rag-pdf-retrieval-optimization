import os
from pickle import TRUE

import unstructured_client
from unstructured_client.models import shared


# Try to load from .env file if it exists
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass  # dotenv not installed, that's fine


client = unstructured_client.UnstructuredClient(
    api_key_auth=os.getenv("UNSTRUCTURED_API_KEY")
)


def get_client():
    return client
