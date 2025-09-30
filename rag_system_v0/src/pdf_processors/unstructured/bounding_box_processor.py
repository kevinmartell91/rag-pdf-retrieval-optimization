import asyncio
import os
import json
from pickle import TRUE
import unstructured_client
from unstructured_client.models import shared

from client import client, get_client


client = get_client()


class UnstructuredBoundingBoxProcessor:

    async def call_api(filename, input_dir, output_dir):
        req_HI_RES = {
            "partition_parameters": {
                "files": {
                    "content": open(filename, "rb"),
                    "file_name": os.path.basename(filename),
                },
                "strategy": shared.Strategy.HI_RES,
                "coordinates": True,
                "split_pdf_page": True,
                "split_pdf_allow_failed": True,
                "split_pdf_concurrency_level": 15,
            }
        }

        req_openai_VLM = {
            "partition_parameters": {
                "files": {
                    "content": open(filename, "rb"),
                    "file_name": os.path.basename(filename),
                },
                "strategy": shared.Strategy.VLM,
                "vlm_model": "gpt-4o",
                "vlm_model_provider": "openai",
                "languages": ["eng"],
                "split_pdf_page": True,  # If True, splits the PDF file into smaller chunks of pages.
                "split_pdf_allow_failed": True,  # If True, the partitioning continues even if some pages fail.
                "split_pdf_concurrency_level": 15,  # Set the number of concurrent request to the maximum value: 15.
            }
        }

        try:
            res = await client.general.partition_async(request=req_HI_RES)
            element_dicts = [element for element in res.elements]
            json_elements = json.dumps(element_dicts, indent=2)

            # Create the output directory structure.
            relative_path = os.path.relpath(os.path.dirname(filename), input_dir)
            output_subdir = os.path.join(output_dir, relative_path)
            os.makedirs(output_subdir, exist_ok=True)

            # Write the output file.
            output_filename = os.path.join(
                output_subdir, os.path.basename(filename) + ".json"
            )
            with open(output_filename, "w") as file:
                file.write(json_elements)

        except Exception as e:
            print(f"Error processing {filename}: {e}")

    async def process_files(input_directory, output_directory):
        tasks = []

        for root, _, files in os.walk(input_directory):
            for file in files:
                print("processing: ", file)
                if not file.endswith(".json"):
                    full_path = os.path.join(root, file)
                    tasks.append(call_api(full_path, input_directory, output_directory))

        await asyncio.gather(*tasks)


if __name__ == "__main__":
    input_dir = "../data/pdf_files/"
    output_dir = "../data/pdf_files/output/"
    asyncio.run(
        UnstructuredBoundingBoxProcessor().process_files(
            input_directory=input_dir, output_directory=output_dir
        )
    )
