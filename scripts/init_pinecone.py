"""Initialize the Pinecone Serverless index using application settings."""

from __future__ import annotations

import sys
import time

from pinecone import Pinecone, ServerlessSpec

from finsight.config import settings


def init_pinecone(
    *,
    api_key: str | None = None,
    index_name: str | None = None,
    dimension: int | None = None,
    cloud: str = "aws",
    region: str = "us-east-1",
) -> str:
    """Create the configured Pinecone serverless index if it does not exist."""
    resolved_api_key = api_key if api_key is not None else settings.pinecone_api_key
    resolved_index = index_name or settings.pinecone_index_name
    resolved_dim = dimension if dimension is not None else settings.embedding_dimension

    if not resolved_api_key or resolved_api_key == "your_pinecone_api_key_here":
        raise ValueError("PINECONE_API_KEY is not configured in .env")

    print("Connecting to Pinecone...")
    pc = Pinecone(api_key=resolved_api_key)
    existing_indexes = [info["name"] for info in pc.list_indexes()]

    if resolved_index not in existing_indexes:
        print(f"Creating Serverless Index '{resolved_index}' with dimension {resolved_dim}...")
        pc.create_index(
            name=resolved_index,
            dimension=resolved_dim,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
        print("Waiting for index to be ready...")
        while not pc.describe_index(resolved_index).status["ready"]:
            time.sleep(1)
        print(f"Index '{resolved_index}' created successfully (dim={resolved_dim})!")
    else:
        print(f"Index '{resolved_index}' already exists.")

    return resolved_index


if __name__ == "__main__":
    try:
        init_pinecone()
    except ValueError as exc:
        print(f"Error: {exc}")
        sys.exit(1)
