import copy
import unittest
from unittest.mock import Mock

from src.comparison import generate_comparison


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.calls = tuple({
            "transcript_id": f"AAPL_2024_Q{quarter}", "symbol": "AAPL",
            "year": 2024, "quarter": quarter,
            "date": f"2024-0{quarter + 1}-01 17:00:00",
            "structured_content": [{
                "speaker": "CEO", "text": f"Revenue was {amount} billion. We will launch in July.",
            }, {"speaker": "Analyst", "text": "What about demand?"}],
        } for quarter, amount in ((2, 10), (3, 12)))
        self.result = {
            "findings": {"Demand": {
                "topic": "Demand", "status": "Changed",
                "earlier_summary": "Revenue was 10 billion.",
                "later_summary": "Revenue was 12 billion.",
                "comparison": "Revenue increased by 2 billion.",
                "earlier_evidence": [{"turn_ref": "AAPL_2024_Q2:T001"}],
                "later_evidence": [{"turn_ref": "AAPL_2024_Q3:T001"}],
            }},
            "commitments": [], "concerns": [],
        }
        self.llm = Mock()
        self.llm.with_structured_output.return_value.invoke.side_effect = lambda _: copy.deepcopy(self.result)

    def test_returns_verified_comparison_and_sends_both_complete_calls(self):
        result = generate_comparison(self.calls, ["Demand"], self.llm)
        self.assertEqual(result.findings[0].comparison, "Revenue increased by 2 billion.")
        self.assertEqual(result.findings[0].earlier_evidence[0].quote, self.calls[0]["structured_content"][0]["text"])
        prompt = self.llm.with_structured_output.return_value.invoke.call_args.args[0][1][1]
        self.assertIn("Revenue was 10 billion.", prompt)
        self.assertIn("Revenue was 12 billion.", prompt)
        self.assertIn("What about demand?", prompt)

    def test_rejects_invented_quotes_wrong_call_and_missing_side(self):
        for change in ("invented", "wrong-call", "missing-side"):
            with self.subTest(change=change):
                result = copy.deepcopy(self.result)
                evidence = result["findings"]["Demand"]["earlier_evidence"]
                if change == "invented":
                    evidence[0]["quote"] = "Revenue was 100 billion."
                elif change == "wrong-call":
                    evidence[0] = {"turn_ref": "AAPL_2024_Q3:T001"}
                else:
                    result["findings"]["Demand"]["earlier_evidence"] = []
                self.llm.with_structured_output.return_value.invoke.side_effect = lambda _: copy.deepcopy(result)
                with self.assertRaises(ValueError):
                    generate_comparison(self.calls, ["Demand"], self.llm)

    def test_missing_topic_and_unverified_commitment_outcome_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "topics"):
            generate_comparison(self.calls, ["Demand", "Costs"], self.llm)
        self.result["commitments"] = [{
            "commitment": "Launch in July.", "status": "Reported completed",
            "explanation": "Launch completed.",
            "earlier_evidence": [{"turn_ref": "AAPL_2024_Q2:T001"}],
            "later_evidence": [],
        }]
        with self.assertRaisesRegex(ValueError, "outcome requires later evidence"):
            generate_comparison(self.calls, ["Demand"], self.llm)

    def test_insufficient_evidence_is_explicit_and_service_failures_propagate(self):
        self.result["findings"]["Demand"].update(
            status="Insufficient evidence", earlier_evidence=[], later_evidence=[],
            comparison="The selected calls do not support a demand comparison.",
        )
        self.assertEqual(
            generate_comparison(self.calls, ["Demand"], self.llm).findings[0].status,
            "Insufficient evidence",
        )
        self.llm.with_structured_output.return_value.invoke.side_effect = RuntimeError("service failed")
        with self.assertRaisesRegex(RuntimeError, "service failed"):
            generate_comparison(self.calls, ["Demand"], self.llm)

    def test_analyst_response_must_come_from_the_question_call(self):
        self.result["concerns"] = [{
            "topic": "Demand",
            "question": {"turn_ref": "AAPL_2024_Q2:T002"},
            "response": [{"turn_ref": "AAPL_2024_Q3:T001"}],
            "open_question": "Will demand persist?",
        }]
        with self.assertRaisesRegex(ValueError, "required call"):
            generate_comparison(self.calls, ["Demand"], self.llm)


if __name__ == "__main__":
    unittest.main()
