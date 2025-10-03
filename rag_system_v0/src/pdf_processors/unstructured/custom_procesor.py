import asyncio
import random
import os
import json
import dotenv

import unstructured_client
from unstructured_client.models import shared, errors, operations

from pdf_processors.unstructured.client import get_client

# Initialize the client with your API key
client = get_client()


class UnstructuredProcessor:

    def __init__(self):
        self.input_directory = "../data/pdf_files/"
        self.output_directory = "../data/pdf_to_text/"

    # Define an asynchronous function to partition the file
    async def partition_file_via_api(self, filename):
        params = shared.PartitionParameters(
            files={
                "content": open(filename, "rb"),
                "fileName": os.path.basename(filename),  # <-- Correct key name
            },
            strategy=shared.Strategy.AUTO,
            model_provider="openai",
            languages=["eng"],
            pdf_infer_table_structure=True,
            split_pdf=True,
            split_pdf_page_per_file=True,
            split_pdf_concurrency_level=15,
            chunking_strategy="by_title",  # or "basic", "by_page", "by_similarity"
            max_characters=1000,  # hard limit per chunk
            new_after_n_chars=800,  # soft limit to start a new chunk
            overlap=100,  # number of overlapping characters between chunks
            multipage_sections=True,  # only for "by_title"
            combine_text_under_n_chars=500,  # combine small sections
            similarity_threshold=0.6,  # only for "by_similarity"
        )

        # Wrap it inside PartitionRequest
        req = operations.PartitionRequest(partition_parameters=params)

        res = await client.general.partition_async(request=req)
        print("type(res)", type(res.elements))
        print(json.dumps(res.elements, indent=2))
        return res.elements

    async def process_file_and_save_result(self, filename: str, parser: str) -> str:
        """Returns output file names as .json files"""
        print("filename", filename)
        elements = await self.partition_file_via_api(filename)

        if elements:
            results_name = f"{parser}_{os.path.basename(filename).replace(".pdf",".json")}"
            output_filename = os.path.join(self.output_directory, results_name)

            with open(output_filename, "w") as f:
                json.dump(elements, f, indent=4)

            return output_filename

    def load_filenames_in_directory(self):
        filenames = []
        for root, _, files in os.walk(self.input_directory):
            for file in files:
                if not file.endswith(".json"):
                    filenames.append(os.path.join(root, file))

        return filenames

    async def process_files(self, parser):

        filenames = self.load_filenames_in_directory()
        print("filenames => ", filenames)

        os.makedirs(self.output_directory, exist_ok=True)

        tasks = []

        for filename in filenames:
            tasks.append(self.process_file_and_save_result(filename, parser))

        results = await asyncio.gather(*tasks)

        return results[0]  # fixed to process one pdf


# Run the async function
if __name__ == "__main__":
    input_dir = "../data/pdf_files/"
    output_dir = "../data/pdf_files/output/"
    asyncio.run(
        UnstructuredProcessor().process_files(
            input_directory=input_dir, output_directory=output_dir
        )
    )
