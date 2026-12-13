import unittest
from unittest.mock import Mock

from langchain_core.embeddings import Embeddings
from pinecone import Index
from pinecone.models.documents import SearchDocumentsResponse
from pydantic import ValidationError

from src.retriever import PineconeHybridRetriever


def response(*ids):
    return SearchDocumentsResponse.from_dict({
        "namespace": "semantic",
        "matches": [
            {
                "_id": chunk_id, "_score": 1000 - rank,
                "chunk_text": f"Text for {chunk_id}",
                "transcript_id": "AAPL_2024_Q4", "symbol": "AAPL",
                "year": 2024, "quarter": 4, "date": "2024-10-31",
                "chunk_index": rank, "strategy": "semantic",
            }
            for rank, chunk_id in enumerate(ids)
        ],
    })


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.index = Mock(spec=Index)
        self.index.documents = Mock()
        self.embeddings = Mock(spec=Embeddings)
        self.embeddings.embed_query.return_value = [0.1] * 1536
        self.filters = {"symbol": {"$eq": "AAPL"}}

    def retriever(self, mode, **kwargs):
        return PineconeHybridRetriever(
            index=self.index, embeddings=self.embeddings,
            namespace="semantic", mode=mode, filters=self.filters, **kwargs,
        )

    def test_bm25_does_not_embed_and_preserves_document_shape(self):
        self.index.documents.search.return_value = response("chunk-a")
        documents = self.retriever("bm25").invoke("revenue")
        self.embeddings.embed_query.assert_not_called()
        request = self.index.documents.search.call_args.kwargs
        self.assertEqual(request["score_by"], [
            {"type": "text", "fields": ["chunk_text"], "query": "revenue"}
        ])
        self.assertEqual(request["namespace"], "semantic")
        self.assertEqual(request["filter"], self.filters)
        self.assertEqual(documents[0].page_content, "Text for chunk-a")
        self.assertEqual(documents[0].id, "chunk-a")
        self.assertEqual(documents[0].metadata["id"], "chunk-a")
        self.assertEqual(documents[0].metadata["transcript_id"], "AAPL_2024_Q4")

    def test_dense_embeds_once_and_searches_vector_field(self):
        self.index.documents.search.return_value = response("chunk-a")
        self.retriever("dense").invoke("revenue")
        self.embeddings.embed_query.assert_called_once_with("revenue")
        clause = self.index.documents.search.call_args.kwargs["score_by"][0]
        self.assertEqual(clause["type"], "dense_vector")
        self.assertEqual(clause["values"], [0.1] * 1536)

    def test_hybrid_fuses_ranks_not_raw_scores_and_limits_unique_results(self):
        self.index.documents.search.side_effect = [
            response("a", "b", "c"), response("c", "b", "d"),
        ]
        documents = self.retriever("hybrid", k=2).invoke("revenue")
        self.assertEqual([document.id for document in documents], ["c", "b"])
        self.assertAlmostEqual(documents[0].metadata["retrieval_score"], 1 / 63 + 1 / 61)
        self.assertEqual(documents[0].metadata["score_type"], "rrf")
        self.embeddings.embed_query.assert_called_once()
        for call in self.index.documents.search.call_args_list:
            self.assertEqual(call.kwargs["namespace"], "semantic")
            self.assertEqual(call.kwargs["filter"], self.filters)
            self.assertEqual(call.kwargs["top_k"], 2)

    def test_empty_results_are_valid_but_service_failures_propagate(self):
        self.index.documents.search.return_value = response()
        self.assertEqual(self.retriever("bm25").invoke("absent"), [])
        self.index.documents.search.side_effect = RuntimeError("service unavailable")
        with self.assertRaisesRegex(RuntimeError, "service unavailable"):
            self.retriever("hybrid").invoke("revenue")

    def test_invalid_question_or_vector_fails_before_search(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.retriever("bm25").invoke(" ")
        for vector in ([0.1], [0.0] * 1536, [float("nan")] * 1536):
            self.embeddings.embed_query.return_value = vector
            with self.assertRaisesRegex(ValueError, "embedding"):
                self.retriever("dense").invoke("revenue")
        self.index.documents.search.assert_not_called()

    def test_invalid_configuration_and_missing_embeddings_are_explicit(self):
        with self.assertRaises(ValidationError):
            self.retriever("unknown")
        with self.assertRaises(ValidationError):
            self.retriever("dense", k=0)
        retriever = PineconeHybridRetriever(
            index=self.index, namespace="semantic", mode="dense",
        )
        with self.assertRaisesRegex(ValueError, "embeddings client"):
            retriever.invoke("revenue")


if __name__ == "__main__":
    unittest.main()
