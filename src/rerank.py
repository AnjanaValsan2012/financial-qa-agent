"""Rerank retrieved passages without changing their text or source metadata."""

import argparse
import math
from functools import lru_cache
from typing import Literal

from langchain_core.documents import Document
from pinecone import Pinecone

import config


@lru_cache(maxsize=1)
def local_reranker():
    from FlagEmbedding import FlagReranker

    return FlagReranker(
        config.LOCAL_RERANK_MODEL, use_fp16=False, devices="cpu",
    )


def rerank(
    query: str, docs: list[Document], top_n: int = config.RERANK_TOP_N,
    backend: Literal["pinecone", "local"] = config.RERANK_BACKEND,
    *, client: Pinecone | None = None,
    score_cache: dict[tuple[str, str], float] | None = None,
) -> list[Document]:
    if not query.strip():
        raise ValueError("Reranking requires a non-empty question.")
    if top_n < 1:
        raise ValueError("Reranking top_n must be positive.")
    if backend not in ("pinecone", "local"):
        raise ValueError("Reranking backend must be pinecone or local.")
    if any(not doc.page_content.strip() for doc in docs):
        raise ValueError("Reranking requires non-empty passage text.")
    if not docs:
        return []
    count = min(top_n, len(docs))

    if backend == "pinecone":
        if client is None:
            if not config.PINECONE_API_KEY.strip():
                raise ValueError("Set PINECONE_API_KEY in the local .env file.")
            client = Pinecone(api_key=config.PINECONE_API_KEY)
        result = client.inference.rerank(
            model=config.RERANK_MODEL,
            query=query,
            documents=[doc.page_content for doc in docs],
            top_n=count,
            return_documents=False,
            parameters={"truncate": "END"},
        )
        if result.model != config.RERANK_MODEL:
            raise ValueError(
                f"Pinecone served reranker {result.model}, expected {config.RERANK_MODEL}."
            )
        ranked = [(item.index, item.score) for item in result.data]
        model = result.model
    else:
        model = config.LOCAL_RERANK_MODEL
        cache = score_cache if score_cache is not None else {}
        pairs = [(query, doc.page_content) for doc in docs]
        missing = list(dict.fromkeys(pair for pair in pairs if pair not in cache))
        if missing:
            values = local_reranker().compute_score(
                [[question, text] for question, text in missing],
                batch_size=config.LOCAL_RERANK_BATCH_SIZE,
                max_length=config.RERANK_MAX_TOKENS,
                normalize=True,
            )
            if isinstance(values, (float, int)):
                values = [values]
            if len(values) != len(missing) or not all(math.isfinite(score) for score in values):
                raise ValueError("Local reranker returned an invalid score count or values.")
            cache.update(zip(missing, values))
        scores = [cache[pair] for pair in pairs]
        ranked = sorted(enumerate(scores), key=lambda item: (-item[1], item[0]))[:count]

    if (
        len(ranked) != count
        or len({index for index, _ in ranked}) != count
        or any(
            type(index) is not int or not 0 <= index < len(docs) or not math.isfinite(score)
            for index, score in ranked
        )
    ):
        raise ValueError("Reranker returned invalid, duplicate, or missing result indices/scores.")
    return [
        Document(
            id=docs[index].id,
            page_content=docs[index].page_content,
            metadata={
                **docs[index].metadata, "rerank_score": float(score),
                "rerank_backend": backend, "rerank_model": model,
            },
        )
        for index, score in ranked
    ]


def main() -> None:
    from scripts.create_index import connect_index, create_client
    from src.llm import create_embeddings
    from src.retriever import PineconeHybridRetriever

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=("pinecone", "local", "both"), default="both",
    )
    parser.add_argument("--namespace", choices=tuple(config.CHUNK_PATHS), default=config.SEMANTIC_NAMESPACE)
    args = parser.parse_args()
    question = "What was Apple's revenue in Q4 fiscal 2024?"
    index = connect_index(create_client())
    try:
        docs = PineconeHybridRetriever(
            index=index, embeddings=create_embeddings(), namespace=args.namespace,
            mode="hybrid",
            filters={"symbol": {"$eq": "AAPL"}, "year": {"$eq": 2024}, "quarter": {"$eq": 4}},
        ).invoke(question)
        print(f"Before reranking ({len(docs)} candidates):", flush=True)
        for rank, doc in enumerate(docs, start=1):
            print(f"  {rank}. {doc.id} | answer_in_text={'94.9' in doc.page_content}")
        backends = ("pinecone", "local") if args.backend == "both" else (args.backend,)
        for backend in backends:
            print(f"\nRunning {backend} reranker...", flush=True)
            ranked = rerank(question, docs, backend=backend)
            if len(ranked) != config.RERANK_TOP_N:
                raise ValueError(f"{backend}: expected {config.RERANK_TOP_N} documents.")
            print(f"After {backend} reranking:", flush=True)
            for rank, doc in enumerate(ranked, start=1):
                print(
                    f"  {rank}. {doc.id} | score={doc.metadata['rerank_score']:.6f} | "
                    f"answer_in_text={'94.9' in doc.page_content}", flush=True,
                )
        print("\nPASS: selected reranking backends returned the requested top documents.")
    finally:
        index.close()


if __name__ == "__main__":
    main()
