"""Refresh the standalone demo page with verified, read-only Pinecone examples."""

import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from scripts.create_index import build_schema, connect_index, create_client
from src.chunking import token_count
from src.graph import build_graph
from src.llm import create_chat_model, create_embeddings


def main() -> None:
    page = config.DOCS_DIR / "demo-talking-points.html"
    html = page.read_text(encoding="utf-8")
    marker = r'(<script id="demo-data" type="application/json">).*?(</script>)'
    if len(re.findall(marker, html, flags=re.DOTALL)) != 1:
        raise ValueError("The demo page must contain exactly one data script.")
    question = "What is Apple's quarterly revenue for FY23Q1?"
    client = create_client()
    index = connect_index(client)
    try:
        examples = []
        fields = [
            "chunk_text", "embedding", "transcript_id", "symbol", "year",
            "quarter", "date", "chunk_index", "strategy",
        ]
        for namespace, path in config.CHUNK_PATHS.items():
            rows = [
                json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            row = next(
                row for row in rows
                if row["metadata"]["transcript_id"] == "AAPL_2023_Q1"
                and "117.2" in row["text"]
            )
            response = index.documents.fetch(
                namespace=namespace, ids=[row["id"]], include_fields=fields,
            )
            if set(response.documents) != {row["id"]}:
                raise ValueError(f"{namespace}: requested example was not fetched.")
            document = response.documents[row["id"]].to_dict()
            expected = {"_id": row["id"], "chunk_text": row["text"], **row["metadata"]}
            if (
                set(document) != set(expected) | {"embedding"}
                or any(document[key] != value for key, value in expected.items())
                or len(document["embedding"]) != config.EMBEDDING_DIMENSIONS
                or not all(math.isfinite(value) for value in document["embedding"])
                or not any(document["embedding"])
            ):
                raise ValueError(f"{namespace}: stored record does not match the local example.")
            examples.append({
                "namespace": namespace, "tokens": token_count(row["text"]),
                "characters": len(row["text"]), "document": document,
            })

        embeddings = create_embeddings()
        graph = build_graph(
            index, embeddings, create_chat_model(),
            namespace=config.FIXED_NAMESPACE, mode="dense",
            backend="pinecone", client=client,
        )
        state = graph.invoke({"question": question}, interrupt_after=["understand"])
        expected_filters = {
            "symbol": {"$eq": "AAPL"}, "year": {"$eq": 2023}, "quarter": {"$eq": 1},
        }
        if state["filters"] != expected_filters:
            raise ValueError("Understand returned unexpected source-call filters for the demo.")
        vector = embeddings.embed_query(question)
        if (
            len(vector) != config.EMBEDDING_DIMENSIONS
            or not all(math.isfinite(value) for value in vector)
            or not any(vector)
        ):
            raise ValueError("The demo question embedding is invalid.")
        data = {
            "verified_at": datetime.now(timezone.utc).isoformat(),
            "index_name": config.PINECONE_INDEX,
            "schema": build_schema(),
            "examples": examples,
            "question": question,
            "understand_output": {
                key: value["$eq"] for key, value in state["filters"].items()
            },
            "retriever_input": {
                "query": question, "namespace": config.FIXED_NAMESPACE,
                "mode": "dense", "k": config.RETRIEVAL_K, "filters": state["filters"],
            },
            "search_request": {
                "namespace": config.FIXED_NAMESPACE,
                "score_by": [{"type": "dense_vector", "fields": ["embedding"], "values": vector}],
                "top_k": config.RETRIEVAL_K, "filter": state["filters"],
                "include_fields": [field for field in fields if field != "embedding"],
            },
        }
    finally:
        index.close()
    serialized = json.dumps(data, ensure_ascii=True).replace("<", r"\u003c")
    html = re.sub(
        marker, lambda match: match[1] + serialized + match[2],
        html, count=1, flags=re.DOTALL,
    )
    page.write_text(html, encoding="utf-8", newline="\n")
    print(
        f"Refreshed {page.name}: two verified stored records and a real question "
        f"embedding ({len(vector)} dimensions). No search, upsert, or answer generation."
    )


if __name__ == "__main__":
    main()
