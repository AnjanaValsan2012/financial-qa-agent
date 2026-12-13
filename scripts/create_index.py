"""Create or validate the agreed Pinecone document index."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pinecone import Index, Pinecone, SchemaBuilder
from pinecone.models.indexes import IndexModel

import config


def create_client() -> Pinecone:
    if not config.PINECONE_API_KEY.strip():
        raise ValueError("Set PINECONE_API_KEY in the local .env file before continuing.")
    return Pinecone(api_key=config.PINECONE_API_KEY)


def build_schema() -> dict:
    return (
        SchemaBuilder()
        .add_string_field("chunk_text", full_text_search={"language": "en"})
        .add_dense_vector_field(
            "embedding", dimension=config.EMBEDDING_DIMENSIONS, metric="cosine"
        )
        .build()
    )


def validate_schema(description: IndexModel) -> None:
    fields = description.schema.to_dict()["fields"]
    text = fields.get("chunk_text", {})
    vector = fields.get("embedding", {})
    if (
        set(fields) != {"chunk_text", "embedding"}
        or text.get("type") != "string"
        or not text.get("full_text_search")
        or text["full_text_search"].get("language") != "en"
        or text.get("embed") is not None
        or text.get("sparse_embed") is not None
        or text.get("store_text") is False
        or vector.get("type") != "dense_vector"
        or vector.get("dimension") != config.EMBEDDING_DIMENSIONS
        or vector.get("metric") != "cosine"
    ):
        raise ValueError(
            "Existing index schema does not match the approved text/vector schema. "
            "No index was changed; resolve the mismatch before ingestion."
        )


def connect_index(client: Pinecone) -> Index:
    description = client.indexes.describe(config.PINECONE_INDEX)
    validate_schema(description)
    deadline = time.monotonic() + config.INDEX_WAIT_SECONDS
    while not description.status.ready:
        if time.monotonic() >= deadline:
            raise TimeoutError("Pinecone index did not become ready before the deadline.")
        print("Waiting for Pinecone index readiness...", flush=True)
        time.sleep(config.INDEX_POLL_SECONDS)
        description = client.indexes.describe(config.PINECONE_INDEX)
    return client.index(host=description.host)


def main() -> None:
    client = create_client()
    if client.indexes.exists(name=config.PINECONE_INDEX):
        print(f"Index {config.PINECONE_INDEX} already exists; validating without changes.")
    else:
        print(f"Creating document index {config.PINECONE_INDEX}...", flush=True)
        client.indexes.create(
            name=config.PINECONE_INDEX,
            schema=build_schema(),
            deployment={
                "deployment_type": "managed",
                "cloud": config.PINECONE_CLOUD,
                "region": config.PINECONE_REGION,
            },
            timeout=config.INDEX_WAIT_SECONDS,
        )
    index = connect_index(client)
    print(f"PASS: {config.PINECONE_INDEX} is ready with the approved document schema.")
    print(f"Text: BM25; vector: {config.EMBEDDING_DIMENSIONS} dimensions, cosine.")
    index.close()


if __name__ == "__main__":
    main()
