import copy
import unittest
from unittest.mock import Mock, patch

from src.charts import create_revenue_chart, revenue_candidates


class RevenueChartTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"symbol": "AAPL", "year": year, "quarter": 1, "transcript_id": f"AAPL_{year}_Q1"}
            for year in (2023, 2024)
        ]
        self.calls = {
            record["transcript_id"]: {"structured_content": [{
                "speaker": "CFO",
                "text": f"Total revenue was ${total} billion. iPhone revenue was ${product} billion.",
            }]} for record, total, product in zip(self.records, ("117.2", "119.6"), ("65.8", "69.7"))
        }
        self.request = {
            "symbol": "AAPL", "metric": "total_company_revenue",
            "fiscal_years": [], "quarters": [],
        }
        self.points = {
            record["transcript_id"]: {"figure_ref": "T001S001F001"}
            for record, amount in zip(self.records, ("117.2", "119.6"))
        }
        self.llm = Mock()
        self.patch = patch("src.charts.create_chat_model", return_value=self.llm)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def chart(self):
        self.llm.with_structured_output.return_value.invoke.side_effect = [
            copy.deepcopy(self.request), copy.deepcopy(self.points),
        ]
        return create_revenue_chart(
            "Plot Apple's revenue", self.records,
            lambda record: self.calls[record["transcript_id"]],
        )

    def test_default_uses_all_quarters_and_verifies_total_not_product_revenue(self):
        rows = self.chart()
        self.assertEqual([row["revenue"] for row in rows], [117.2, 119.6])
        self.assertEqual([row["period"] for row in rows], ["FY2023 Q1", "FY2024 Q1"])
        self.assertIn("117.2", rows[0]["quote"])
        self.points["AAPL_2023_Q1"]["figure_ref"] = "T001S001F002"
        with self.assertRaisesRegex(ValueError, "unknown source figure"):
            self.chart()

    def test_invalid_amount_unknown_source_and_omitted_quarter_are_rejected(self):
        for change in ("amount", "source", "missing-quarter"):
            with self.subTest(change=change):
                original = copy.deepcopy(self.points)
                if change == "amount":
                    self.points["AAPL_2023_Q1"]["amount"] = "999"
                elif change == "source":
                    self.points["AAPL_2023_Q1"]["figure_ref"] = "invented"
                else:
                    del self.points["AAPL_2023_Q1"]
                with self.assertRaises(ValueError):
                    self.chart()
                self.points = original

    def test_missing_revenue_is_not_filled_and_too_few_points_are_rejected(self):
        self.points["AAPL_2023_Q1"] = {"figure_ref": None}
        with self.assertRaisesRegex(ValueError, "Fewer than two"):
            self.chart()

    def test_unsupported_metric_and_unavailable_period_are_explicit(self):
        self.request["metric"] = "unsupported"
        with self.assertRaisesRegex(ValueError, "total quarterly revenue only"):
            self.chart()
        self.request.update(metric="total_company_revenue", fiscal_years=[2025])
        with self.assertRaisesRegex(ValueError, "at least two available"):
            self.chart()

    def test_candidate_windows_preserve_original_text(self):
        text = "Total revenue was $117.2 billion.\n  iPhone revenue was $65.8 billion."
        candidates = revenue_candidates({"structured_content": [{"speaker": "CFO", "text": text}]})
        self.assertEqual(candidates["T001S001"], text)


if __name__ == "__main__":
    unittest.main()
