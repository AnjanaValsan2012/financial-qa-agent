"""Embed final chunks, upsert Pinecone documents, and check counts/searches."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.embeddings import Embeddings
from pinecone import Index
from pinecone.errors.exceptions import NotFoundError

import config
from scripts.chunk import load_transcripts
from scripts.create_index import connect_index, create_client
from src.llm import create_embeddings


def load_chunks(namespace: str, transcripts: dict[str, dict]) -> list[dict]:
    path = config.CHUNK_PATHS[namespace]
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if not records:
        raise ValueError(f"{namespace}: no chunks to ingest.")
    seen = set()
    indices: dict[str, list[int]] = {}
    for record in records:
        metadata = record["metadata"]
        transcript_id = metadata["transcript_id"]
        transcript = transcripts[transcript_id]
        index = metadata["chunk_index"]
        if (
            metadata["strategy"] != namespace
            or type(index) is not int
            or index < 0
            or record["id"] != f"{transcript_id}#chunk_{index:03d}"
            or record["id"] in seen
            or not isinstance(record["text"], str)
            or not record["text"].strip()
            or any(metadata[key] != transcript[key] for key in ("symbol", "year", "quarter"))
            or metadata["date"] != transcript["date"][:10]
        ):
            raise ValueError(f"{namespace}: invalid or duplicate chunk {record['id']}.")
        seen.add(record["id"])
        indices.setdefault(transcript_id, []).append(index)
    if set(indices) != set(transcripts) or any(
        values != list(range(len(values))) for values in indices.values()
    ):
        raise ValueError(f"{namespace}: missing transcripts or non-contiguous chunk indices.")
    return records


def wait_for_count(index: Index, namespace: str, expected: int) -> None:
    deadline = time.monotonic() + config.INDEX_WAIT_SECONDS
    while True:
        try:
            actual = index.describe_namespace(name=namespace).record_count
        except NotFoundError:
            actual = 0
        if actual == expected:
            print(f"PASS: {namespace} document count = {actual}.", flush=True)
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"{namespace}: expected {expected} documents, found {actual}. "
                "Check partial ingestion or stale records; --reset explicitly clears "
                "the selected namespaces before re-ingestion."
            )
        print(f"Waiting for {namespace} indexing: {actual}/{expected}...", flush=True)
        time.sleep(config.INDEX_POLL_SECONDS)


def make_documents(records: list[dict], vectors: list[list[float]]) -> list[dict]:
    if len(records) != len(vectors):
        raise ValueError("Azure embedding count does not match the requested chunk count.")
    documents = []
    for record, vector in zip(records, vectors):
        if (
            len(vector) != config.EMBEDDING_DIMENSIONS
            or not all(math.isfinite(value) for value in vector)
            or not any(vector)
        ):
            raise ValueError(f"Invalid embedding for {record['id']}.")
        documents.append({
            "_id": record["id"],
            "chunk_text": record["text"],
            "embedding": vector,
            **record["metadata"],
        })
    return documents


def ingest_namespace(
    index: Index, embeddings: Embeddings, namespace: str,
    records: list[dict], reset: bool = False,
) -> None:
    try:
        existing = index.describe_namespace(name=namespace).record_count
    except NotFoundError:
        existing = 0
    if reset and existing:
        print(f"Clearing only selected namespace {namespace} (--reset)...", flush=True)
        index.documents.delete(namespace=namespace, delete_all=True)
        wait_for_count(index, namespace, 0)
    elif existing:
        expected_ids = {record["id"] for record in records}
        existing_ids = {document.id for document in index.documents.list(namespace=namespace)}
        if existing_ids - expected_ids:
            raise ValueError(
                f"{namespace}: stale IDs exist. Re-run with --reset only if you intend "
                "to clear and rebuild this namespace."
            )
        print(f"{namespace}: upserting over {existing} existing documents.", flush=True)

    for start in range(0, len(records), config.INGEST_BATCH_SIZE):
        batch = records[start:start + config.INGEST_BATCH_SIZE]
        vectors = embeddings.embed_documents([record["text"] for record in batch])
        documents = make_documents(batch, vectors)
        result = index.documents.batch_upsert(
            namespace=namespace,
            documents=documents,
            batch_size=config.INGEST_BATCH_SIZE,
            max_concurrency=1,
            show_progress=False,
        )
        if result.failed_item_count or result.successful_item_count != len(documents):
            raise RuntimeError(
                f"{namespace}: Pinecone accepted {result.successful_item_count}/"
                f"{len(documents)} documents; {result.failed_item_count} failed. "
                f"Batch errors: {result.errors}"
            )
        print(
            f"{namespace}: embedded and uploaded {start + len(batch)}/{len(records)}.",
            flush=True,
        )
    wait_for_count(index, namespace, len(records))


def check_stored_sample(index: Index, namespace: str, record: dict) -> None:
    response = index.documents.fetch(
        namespace=namespace, ids=[record["id"]],
        include_fields=["chunk_text", "embedding", "transcript_id", "strategy"],
    )
    if set(response.documents) != {record["id"]}:
        raise ValueError(f"{namespace}: sample document was not returned by fetch.")
    document = response.documents[record["id"]]
    if (
        document.id != record["id"]
        or document.chunk_text != record["text"]
        or document.transcript_id != record["metadata"]["transcript_id"]
        or document.strategy != namespace
        or len(document.embedding) != config.EMBEDDING_DIMENSIONS
    ):
        raise ValueError(f"{namespace}: stored sample text, metadata or vector is incorrect.")
    print(f"PASS: fetched {document.id}; text/metadata and vector length match.", flush=True)


def check_searches(index: Index, namespaces: tuple[str, ...], embeddings: Embeddings) -> None:
    query = "What special charge related to the FDIC reduced JPMorgan's Q4 2023 earnings?"
    vector = embeddings.embed_query(query)
    for namespace in namespaces:
        for mode, clause in (
            ("BM25", {"type": "text", "fields": ["chunk_text"], "query": "FDIC special assessment"}),
            ("dense", {"type": "dense_vector", "fields": ["embedding"], "values": vector}),
        ):
            response = index.documents.search(
                namespace=namespace, score_by=[clause], top_k=5,
                include_fields=["transcript_id", "symbol", "chunk_text"],
            )
            if not response.matches or not any(
                match.symbol == "JPM" for match in response.matches
            ):
                raise ValueError(f"{namespace}: {mode} smoke search did not return JPM chunks.")
            print(f"PASS: {namespace} {mode} search:", flush=True)
            for match in response.matches:
                print(f"  {match.id} | {match.transcript_id} | score={match.score:g}")
        filtered = index.documents.search(
            namespace=namespace,
            score_by=[{"type": "text", "fields": ["chunk_text"], "query": "FDIC special assessment"}],
            top_k=3,
            include_fields=["symbol", "year", "quarter"],
            filter={"symbol": {"$eq": "JPM"}, "year": {"$eq": 2023}, "quarter": {"$eq": 4}},
        )
        if not filtered.matches or any(
            (match.symbol, match.year, match.quarter) != ("JPM", 2023, 4)
            for match in filtered.matches
        ):
            raise ValueError(f"{namespace}: metadata filter smoke check failed.")
        print(f"PASS: {namespace} ticker/fiscal-year/quarter metadata filters.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--namespace", choices=tuple(config.CHUNK_PATHS))
    parser.add_argument(
        "--reset", action="store_true",
        help="Explicitly clear each selected namespace before re-ingestion.",
    )
    parser.add_argument(
        "--check-only", action="store_true",
        help="Verify existing documents and searches without re-embedding chunks.",
    )
    args = parser.parse_args()
    if args.reset and args.check_only:
        parser.error("--reset cannot be combined with --check-only.")
    namespaces = (args.namespace,) if args.namespace else tuple(config.CHUNK_PATHS)
    transcripts = {record["transcript_id"]: record for record in load_transcripts()}
    chunks = {namespace: load_chunks(namespace, transcripts) for namespace in namespaces}
    index = connect_index(create_client())
    embeddings = create_embeddings()
    try:
        for namespace, records in chunks.items():
            if args.check_only:
                wait_for_count(index, namespace, len(records))
            else:
                ingest_namespace(index, embeddings, namespace, records, args.reset)
            check_stored_sample(index, namespace, records[0])
        check_searches(index, namespaces, embeddings)
        print("PASS: Phase 4 counts, sample documents, and search checks complete.")
    finally:
        index.close()


if __name__ == "__main__":
    main()
