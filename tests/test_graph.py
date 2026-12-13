import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from src.graph import Grade, QueryFilters, build_graph, cited_sources


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.doc = Document(
            id="AAPL_2024_Q4#chunk_000",
            page_content="Apple revenue was $94.9 billion.",
            metadata={"id": "AAPL_2024_Q4#chunk_000", "transcript_id": "AAPL_2024_Q4"},
        )
        self.llm = Mock()
        self.understand = Mock()
        self.grader = Mock()
        self.answer_model = Mock()
        self.answer_model.invoke.return_value = {
            "claims": [{"text": "Apple revenue was $94.9 billion.", "citation": self.doc.id}]
        }
        self.llm.with_structured_output.side_effect = [
            self.understand, self.grader, self.answer_model,
        ]
        self.understand.invoke.return_value = QueryFilters(symbol="AAPL", year=2024, quarter=4)
        self.grader.invoke.return_value = Grade(sufficient=True, reason="Revenue is stated.", better_query="")
        self.llm.invoke.return_value = AIMessage(
            content="Apple revenue was $94.9 billion [AAPL_2024_Q4#chunk_000]."
        )
        self.retriever_patch = patch("src.graph.PineconeHybridRetriever")
        self.retriever = self.retriever_patch.start()
        self.addCleanup(self.retriever_patch.stop)
        self.retriever.return_value.invoke.return_value = [self.doc]
        self.rerank_patch = patch("src.graph.rerank", side_effect=lambda query, docs, **kwargs: docs)
        self.reranker = self.rerank_patch.start()
        self.addCleanup(self.rerank_patch.stop)

    def graph(self):
        return build_graph(Mock(), Mock(), self.llm)

    def test_answer_has_checked_sources_and_keeps_candidates(self):
        result = self.graph().invoke({"question": "Apple revenue?"})
        self.assertIn("94.9", result["answer"])
        self.assertEqual(result["sources"][0]["id"], self.doc.id)
        self.assertEqual(result["candidates"], [self.doc])
        self.assertEqual(result["reranked"], [self.doc])
        self.assertEqual(result["retries"], 0)
        self.assertEqual(self.retriever.call_args.kwargs["filters"]["year"], {"$eq": 2024})
        schema = self.llm.with_structured_output.call_args.args[0]
        self.assertEqual(
            schema["$defs"]["AnswerClaim"]["properties"]["citation"]["enum"],
            [self.doc.id],
        )

    def test_retry_uses_rewrite_and_preserves_original_question_and_filters(self):
        self.grader.invoke.side_effect = [
            Grade(sufficient=False, reason="Need revenue.", better_query="September quarter revenue"),
            Grade(sufficient=True, reason="Revenue is stated.", better_query=""),
        ]
        result = self.graph().invoke({"question": "Apple revenue?"})
        self.assertEqual(result["retries"], 1)
        self.assertEqual(result["query"], "September quarter revenue")
        self.assertEqual(
            [call.args[0] for call in self.retriever.return_value.invoke.call_args_list],
            ["Apple revenue?", "September quarter revenue"],
        )
        for call in self.reranker.call_args_list:
            self.assertEqual(call.args[0], "Apple revenue?")
        self.assertEqual(self.retriever.call_args.kwargs["filters"]["symbol"], {"$eq": "AAPL"})

    def test_unknown_company_refuses_after_only_one_retry(self):
        self.understand.invoke.return_value = QueryFilters(symbol="TSLA", year=2024, quarter=4)
        self.retriever.return_value.invoke.return_value = []
        self.grader.invoke.return_value = Grade(sufficient=False, reason="No Tesla evidence.", better_query="Tesla deliveries")
        result = self.graph().invoke({"question": "Tesla deliveries?"})
        self.assertEqual(result["answer"], "Not found in the indexed transcripts.")
        self.assertEqual(result["sources"], [])
        self.assertEqual(self.retriever.return_value.invoke.call_count, 2)
        self.assertEqual(result["retries"], 1)
        self.assertEqual(self.retriever.call_args.kwargs["filters"]["symbol"], {"$eq": "TSLA"})
        self.llm.invoke.assert_not_called()

    def test_retry_can_be_disabled(self):
        self.grader.invoke.return_value = Grade(sufficient=False, reason="No evidence.", better_query="retry")
        with patch("src.graph.config.MAX_RETRIES", 0):
            result = self.graph().invoke({"question": "Question"})
        self.assertEqual(self.retriever.return_value.invoke.call_count, 1)
        self.assertEqual(result["retries"], 0)
        self.assertEqual(result["sources"], [])

    def test_invalid_citations_fail_instead_of_returning_unsupported_answer(self):
        for answer in ("No citation.", "Revenue [UNKNOWN#chunk_000]."):
            with self.assertRaises(ValueError):
                cited_sources(answer, [self.doc])
        self.assertEqual(
            len(cited_sources(f"First [{self.doc.id}], second [{self.doc.id}].", [self.doc])),
            1,
        )

    def test_invalid_grade_and_service_errors_are_explicit(self):
        self.grader.invoke.return_value = Grade(sufficient=False, reason="Missing.", better_query=" ")
        with self.assertRaisesRegex(ValueError, "query"):
            self.graph().invoke({"question": "Question"})
        self.llm.with_structured_output.side_effect = [self.understand, self.grader]
        self.retriever.return_value.invoke.side_effect = RuntimeError("Pinecone unavailable")
        with self.assertRaisesRegex(RuntimeError, "Pinecone unavailable"):
            self.graph().invoke({"question": "Question"})

    def test_empty_question_rejected_before_model_call(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.graph().invoke({"question": " "})
        self.understand.invoke.assert_not_called()

    def test_disabled_reranking_never_calls_reranker(self):
        graph = build_graph(Mock(), Mock(), self.llm, rerank_enabled=False, backend="local")
        result = graph.invoke({"question": "Apple revenue?"})
        self.reranker.assert_not_called()
        self.assertEqual(result["reranked"], [self.doc])


if __name__ == "__main__":
    unittest.main()
