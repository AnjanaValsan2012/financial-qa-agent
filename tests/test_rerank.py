import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.documents import Document

import config
from src.rerank import rerank


class RerankTests(unittest.TestCase):
    def setUp(self):
        self.docs = [
            Document(id=f"chunk-{i}", page_content=f"Passage {i}", metadata={"id": f"chunk-{i}"})
            for i in range(3)
        ]
        self.client = Mock()
        self.client.inference.rerank.return_value = SimpleNamespace(
            model=config.RERANK_MODEL,
            data=[SimpleNamespace(index=2, score=0.9), SimpleNamespace(index=0, score=0.6)],
        )

    def test_hosted_maps_indices_preserves_sources_and_truncates(self):
        result = rerank("question", self.docs, top_n=2, client=self.client)
        self.assertEqual([doc.id for doc in result], ["chunk-2", "chunk-0"])
        self.assertEqual(result[0].page_content, "Passage 2")
        self.assertEqual(result[0].metadata["id"], "chunk-2")
        self.assertEqual(result[0].metadata["rerank_score"], 0.9)
        self.assertNotIn("rerank_score", self.docs[2].metadata)
        request = self.client.inference.rerank.call_args.kwargs
        self.assertEqual(request["parameters"], {"truncate": "END"})
        self.assertFalse(request["return_documents"])
        self.assertEqual(request["documents"], ["Passage 0", "Passage 1", "Passage 2"])

    def test_local_scores_sort_with_stable_ties_and_bounded_length(self):
        with patch("src.rerank.local_reranker") as factory:
            factory.return_value.compute_score.return_value = [0.3, 0.9, 0.9]
            result = rerank("question", self.docs, top_n=2, backend="local")
            self.assertEqual([doc.id for doc in result], ["chunk-1", "chunk-2"])
            request = factory.return_value.compute_score.call_args
            self.assertEqual(request.args[0][0], ["question", "Passage 0"])
            self.assertEqual(request.kwargs["max_length"], 1024)
            self.assertTrue(request.kwargs["normalize"])

    def test_single_local_score_and_top_n_larger_than_candidates(self):
        with patch("src.rerank.local_reranker") as factory:
            factory.return_value.compute_score.return_value = 0.8
            self.assertEqual(len(rerank("question", self.docs[:1], backend="local")), 1)

    def test_invalid_hosted_results_and_model_substitution_fail(self):
        for data in (
            [SimpleNamespace(index=9, score=0.9), SimpleNamespace(index=0, score=0.6)],
            [SimpleNamespace(index=0, score=0.9), SimpleNamespace(index=0, score=0.6)],
            [SimpleNamespace(index=0, score=float("nan"))],
        ):
            self.client.inference.rerank.return_value.data = data
            with self.assertRaises(ValueError):
                rerank("question", self.docs, top_n=2, client=self.client)
        self.client.inference.rerank.return_value.model = "different-model"
        with self.assertRaisesRegex(ValueError, "expected"):
            rerank("question", self.docs, top_n=2, client=self.client)

    def test_invalid_local_scores_and_service_errors_propagate(self):
        with patch("src.rerank.local_reranker") as factory:
            for scores in ([0.8], [0.8, float("nan"), 0.1]):
                factory.return_value.compute_score.return_value = scores
                with self.assertRaises(ValueError):
                    rerank("question", self.docs, backend="local")
        self.client.inference.rerank.side_effect = RuntimeError("quota exhausted")
        with self.assertRaisesRegex(RuntimeError, "quota exhausted"):
            rerank("question", self.docs, client=self.client)

    def test_no_candidates_avoids_requests_and_bad_inputs_fail(self):
        self.assertEqual(rerank("question", [], client=self.client), [])
        self.client.inference.rerank.assert_not_called()
        for kwargs in ({"query": ""}, {"top_n": 0}, {"backend": "invalid"}):
            arguments = {"query": "question", "docs": self.docs, **kwargs}
            with self.assertRaises(ValueError):
                rerank(**arguments)

    def test_local_cache_reuses_identical_pairs_without_changing_order(self):
        cache = {}
        with patch("src.rerank.local_reranker") as factory:
            factory.return_value.compute_score.return_value = [0.3, 0.9, 0.8]
            first = rerank("question", self.docs, top_n=3, backend="local", score_cache=cache)
            second = rerank(
                "question", list(reversed(self.docs)), top_n=3,
                backend="local", score_cache=cache,
            )
            factory.return_value.compute_score.assert_called_once()
            self.assertEqual([doc.id for doc in first], [doc.id for doc in second])
            self.assertEqual(len(cache), 3)


if __name__ == "__main__":
    unittest.main()
