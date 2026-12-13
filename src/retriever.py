"""LangChain retrieval over one Pinecone document-index namespace."""

import argparse
import math
from typing import Any, Literal

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pinecone import Index
from pydantic import Field

import config


def reciprocal_rank_fusion(
    rankings: list[list[Document]], k: int, rrf_k: int,
) -> list[Document]:
    scores: dict[str, float] = {}
    documents: dict[str, Document] = {}
    for ranking in rankings:
        seen = set()
        for rank, document in enumerate(ranking, start=1):
            chunk_id = document.metadata["id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            documents.setdefault(chunk_id, document)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (rrf_k + rank)
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [
        Document(
            id=chunk_id,
            page_content=documents[chunk_id].page_content,
            metadata={
                **documents[chunk_id].metadata,
                "retrieval_score": scores[chunk_id],
                "score_type": "rrf",
            },
        )
        for chunk_id in ordered[:k]
    ]


class PineconeHybridRetriever(BaseRetriever):
    index: Index
    embeddings: Embeddings | None = None
    namespace: str = Field(min_length=1)
    mode: Literal["dense", "bm25", "hybrid"] = config.RETRIEVAL_MODE
    k: int = Field(default=config.RETRIEVAL_K, gt=0)
    rrf_k: int = Field(default=config.RRF_K, gt=0)
    filters: dict[str, Any] | None = None

    def _search(self, clause: dict[str, Any], score_type: str) -> list[Document]:
        response = self.index.documents.search(
            namespace=self.namespace,
            score_by=[clause],
            top_k=self.k,
            filter=self.filters,
            include_fields=[
                "chunk_text", "transcript_id", "symbol", "year",
                "quarter", "date", "chunk_index", "strategy",
            ],
        )
        documents = []
        for match in response.matches:
            fields = match.to_dict()
            text = fields.pop("chunk_text")
            chunk_id = fields.pop("_id")
            score = fields.pop("_score")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Pinecone returned empty chunk text for {chunk_id}.")
            documents.append(Document(
                id=chunk_id,
                page_content=text,
                metadata={
                    **fields, "id": chunk_id, "namespace": self.namespace,
                    "retrieval_score": score, "score_type": score_type,
                },
            ))
        return documents

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        if not query.strip():
            raise ValueError("Retrieval requires a non-empty question.")
        rankings = []
        if self.mode in ("dense", "hybrid"):
            if self.embeddings is None:
                raise ValueError("Dense and hybrid retrieval require an embeddings client.")
            vector = self.embeddings.embed_query(query)
            if (
                len(vector) != config.EMBEDDING_DIMENSIONS
                or not all(math.isfinite(value) for value in vector)
                or not any(vector)
            ):
                raise ValueError("Question embedding has invalid dimensions or values.")
            rankings.append(self._search(
                {"type": "dense_vector", "fields": ["embedding"], "values": vector},
                "cosine",
            ))
        if self.mode in ("bm25", "hybrid"):
            rankings.append(self._search(
                {"type": "text", "fields": ["chunk_text"], "query": query}, "bm25",
            ))
        if self.mode == "hybrid":
            return reciprocal_rank_fusion(rankings, self.k, self.rrf_k)
        return rankings[0][:self.k]


def main() -> None:
    from scripts.create_index import connect_index, create_client
    from src.llm import create_embeddings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--namespace", choices=tuple(config.CHUNK_PATHS))
    parser.add_argument("--mode", choices=("dense", "bm25", "hybrid"))
    parser.add_argument(
        "--filters", type=json_filter, help='Pinecone JSON filter, e.g. {"symbol":{"$eq":"AAPL"}}',
    )
    args = parser.parse_args()
    if not args.question and args.filters is not None:
        parser.error("--filters requires a question; the sample checks use their own filters.")

    samples = [
        ("What was Apple's revenue in Q4 fiscal 2024?", "AAPL", 2024, 4, "94.9"),
        ("What was NVIDIA's total revenue in Q4 fiscal 2024?", "NVDA", 2024, 4, "22.1"),
        ("How large was JPMorgan's FDIC special assessment in Q4 2023?", "JPM", 2023, 4, "2.9"),
    ]
    namespaces = (args.namespace,) if args.namespace else tuple(config.CHUNK_PATHS)
    modes = (args.mode,) if args.mode else ("dense", "bm25", "hybrid")
    embeddings = create_embeddings() if any(mode != "bm25" for mode in modes) else None
    index = connect_index(create_client())
    try:
        checks = samples if not args.question else [(args.question, None, None, None, None)]
        for question, symbol, year, quarter, answer in checks:
            filters = args.filters if args.question else {
                "symbol": {"$eq": symbol}, "year": {"$eq": year}, "quarter": {"$eq": quarter},
            }
            print(f"\nQuestion: {question}", flush=True)
            for namespace in namespaces:
                for mode in modes:
                    retriever = PineconeHybridRetriever(
                        index=index, embeddings=embeddings, namespace=namespace,
                        mode=mode, filters=filters,
                    )
                    documents = retriever.invoke(question)
                    print(f"  {namespace} / {mode}: {len(documents)} candidates", flush=True)
                    for document in documents[:5]:
                        contains = answer in document.page_content if answer is not None else "n/a"
                        print(
                            f"    {document.id} | {document.metadata['transcript_id']} | "
                            f"answer_in_text={contains}", flush=True,
                        )
                    if not args.question:
                        expected_id = f"{symbol}_{year}_Q{quarter}"
                        if not documents or any(
                            document.metadata["transcript_id"] != expected_id
                            for document in documents
                        ):
                            raise ValueError(f"{namespace}/{mode}: sample metadata filtering failed.")
                        if not any(answer in document.page_content for document in documents[:5]):
                            raise ValueError(f"{namespace}/{mode}: expected answer absent from top five.")
        if not args.question:
            print("\nPASS: three sample questions across selected namespaces and modes.")
    finally:
        index.close()


def json_filter(value: str) -> dict[str, Any]:
    import json

    try:
        result = json.loads(value)
    except json.JSONDecodeError as error:
        raise argparse.ArgumentTypeError("Filters must be valid JSON.") from error
    if not isinstance(result, dict):
        raise argparse.ArgumentTypeError("Filters must be a JSON object.")
    return result


if __name__ == "__main__":
    main()
