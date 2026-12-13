import json
import unittest
from unittest.mock import Mock

from src.judge import judge_answer


class JudgeTests(unittest.TestCase):
    def setUp(self):
        self.assertions = [
            {"id": "revenue", "fact": "Revenue was $24.2 billion."},
            {"id": "growth", "fact": "Growth was 13%."},
        ]
        self.llm = Mock()
        self.model = self.llm.with_structured_output.return_value

    def test_atomic_verdicts_produce_exact_rate_and_reasons(self):
        self.model.invoke.return_value = {"verdicts": [
            {"id": "growth", "passed": False, "reason": "Growth omitted."},
            {"id": "revenue", "passed": True, "reason": "Correct amount stated."},
        ]}
        result = judge_answer("AWS results?", "Revenue was $24.2 billion.", self.assertions, self.llm)
        self.assertEqual(result["assertion_passed"], 1)
        self.assertEqual(result["assertion_total"], 2)
        self.assertEqual(result["assertion_pass_rate"], 0.5)
        self.assertEqual(len(json.loads(result["assertion_verdicts"])), 2)
        schema = self.llm.with_structured_output.call_args.args[0]
        self.assertEqual(schema["$defs"]["Verdict"]["properties"]["id"]["enum"], ["revenue", "growth"])

    def test_missing_duplicate_and_unknown_verdicts_fail(self):
        for ids in (["revenue"], ["revenue", "revenue"], ["revenue", "unknown"]):
            self.model.invoke.return_value = {"verdicts": [
                {"id": id_, "passed": True, "reason": "Reason."} for id_ in ids
            ]}
            with self.assertRaisesRegex(ValueError, "verdict"):
                judge_answer("Question", "Answer", self.assertions, self.llm)

    def test_model_failures_are_not_converted_to_failed_assertions(self):
        self.model.invoke.side_effect = RuntimeError("Azure unavailable")
        with self.assertRaisesRegex(RuntimeError, "Azure unavailable"):
            judge_answer("Question", "Answer", self.assertions, self.llm)


if __name__ == "__main__":
    unittest.main()
