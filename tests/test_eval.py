import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from langchain_core.documents import Document

from scripts.eval import evaluate_result, main, retrieval_metrics, write_summaries


class EvalTests(unittest.TestCase):
    def setUp(self):
        self.question = {
            "id": "1", "question": "Apple revenue?", "ticker": "AAPL",
            "fiscal_year": "2024", "quarter": "4", "expected_answer": "$94.9 billion",
            "answer_match": "94.9", "type": "metric",
        }
        self.docs = [
            Document(page_content="Other text", metadata={"id": "a", "transcript_id": "AAPL_2024_Q4"}),
            Document(page_content="Revenue 94.9", metadata={"id": "b", "transcript_id": "AAPL_2024_Q4"}),
        ]

    def test_metrics_use_transcript_and_answer_text_not_chunk_ids(self):
        metrics = retrieval_metrics(self.docs, self.question)
        self.assertEqual(metrics["hit_transcript_at_5"], 1)
        self.assertEqual(metrics["hit_answer_at_5"], 1)
        self.assertEqual(metrics["mrr_answer"], 0.5)
        self.assertEqual(retrieval_metrics([], self.question)["mrr_answer"], 0)
        commentary = {**self.question, "answer_match": "", "type": "commentary"}
        self.assertIsNone(retrieval_metrics(self.docs, commentary)["hit_answer_at_5"])
        self.assertIsNone(retrieval_metrics(self.docs, commentary)["mrr_answer"])

    def test_answer_beyond_top_five_and_multi_year_source_matching(self):
        docs = [self.docs[0]] * 5 + [self.docs[1]]
        metrics = retrieval_metrics(docs, self.question)
        self.assertEqual(metrics["hit_answer_at_5"], 0)
        self.assertAlmostEqual(metrics["mrr_answer"], 1 / 6)
        multi = {**self.question, "fiscal_year": "2023|2024"}
        self.assertEqual(retrieval_metrics(self.docs, multi)["hit_transcript_at_5"], 1)

    def test_refusal_metrics_and_before_after_are_separate(self):
        result = {
            "candidates": self.docs, "reranked": list(reversed(self.docs)),
            "sufficient": True, "answer": "94.9 [b]", "sources": [{"id": "b"}],
            "grade_reason": "Evidence", "retries": 0,
        }
        metrics = evaluate_result(result, self.question)
        self.assertEqual(metrics["mrr_answer"], 1)
        self.assertEqual(metrics["before_mrr_answer"], 0.5)
        unknown = {**self.question, "type": "unanswerable", "answer_match": ""}
        result.update(answer="Not found in the indexed transcripts.", sources=[], sufficient=False)
        metrics = evaluate_result(result, unknown)
        self.assertEqual(metrics["correct_refusal"], 1)
        self.assertIsNone(metrics["hit_transcript_at_5"])

    def test_incomplete_evaluation_does_not_write_success_summary(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            write_summaries([{
                "namespace": "semantic", "mode": "dense", "rerank_enabled": True, "id": "1",
            }], 1)

    def test_runner_uses_only_local_backend_and_writes_eight_rows(self):
        result = {
            "candidates": self.docs, "reranked": self.docs, "sufficient": True,
            "answer": "94.9", "sources": [], "grade_reason": "Evidence", "retries": 0,
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            questions = root / "questions.csv"
            assertions = root / "assertions.json"
            assertions.write_text(json.dumps({
                "1": [{"id": "q1-a1", "fact": "Revenue is 94.9."}]
            }), encoding="utf-8")
            with questions.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(self.question))
                writer.writeheader()
                writer.writerow(self.question)
            with patch.multiple(
                "scripts.eval.config", RESULTS_DIR=root, QUESTIONS_PATH=questions,
                SUMMARY_PATH=root / "summary.csv", TYPE_SUMMARY_PATH=root / "types.csv",
                ASSERTIONS_PATH=assertions,
                CHUNK_PATHS={"fixed_512": root / "fixed", "semantic": root / "semantic"},
            ), patch("scripts.eval.build_graph") as build, patch(
                "scripts.create_index.create_client"
            ), patch("scripts.create_index.connect_index") as index, patch(
                "src.llm.create_embeddings"
            ), patch("src.llm.create_chat_model"), patch("scripts.eval.judge_answer") as judge, patch("sys.argv", ["eval"]):
                build.return_value.invoke.return_value = result
                judge.return_value = {
                    "assertion_pass_rate": 1.0, "assertion_passed": 1,
                    "assertion_total": 1, "assertion_verdicts": "[]",
                }
                main()
                self.assertEqual(build.call_count, 8)
                for call in build.call_args_list:
                    self.assertEqual(call.kwargs["backend"], "local")
                self.assertEqual(len(pd.read_csv(root / "summary.csv")), 8)
                self.assertTrue((pd.read_csv(root / "summary.csv")["assertion_pass_rate_micro"] == 1).all())
                self.assertEqual(len(pd.read_csv(root / "types.csv")), 8)
                self.assertEqual(len(pd.read_csv(next(root.glob("eval_*.csv")))), 8)
                index.return_value.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
