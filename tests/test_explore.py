import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.explore import export_records, prepare_records


class ExploreTests(unittest.TestCase):
    def setUp(self):
        self.settings = patch.multiple(
            "scripts.explore.config", TICKERS=("AAPL",), FISCAL_YEARS=(2024,)
        )
        self.settings.start()
        self.addCleanup(self.settings.stop)
        self.frame = pd.DataFrame([
            {
                "symbol": "AAPL", "company_name": "Apple Inc.",
                "year": 2024, "quarter": quarter, "date": "2024-10-31 17:00:00",
                "content": "Example revenue: $1 billion.",
                "structured_content": np.array([
                    {"speaker": "Example speaker", "text": "Example revenue: $1 billion."}
                ], dtype=object),
            }
            for quarter in range(1, 5)
        ])

    def test_array_turns_and_repeat_export_preserve_content(self):
        records = prepare_records(self.frame)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.multiple(
                "scripts.explore.config",
                TRANSCRIPTS_DIR=root / "transcripts",
                MANIFEST_PATH=root / "manifest.csv",
            ):
                export_records(records)
                export_records(records)
            text = root / "transcripts" / "AAPL" / "2024_Q4.txt"
            payload = json.loads(text.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(text.read_text(encoding="utf-8"), self.frame.iloc[3]["content"])
            self.assertEqual(payload["structured_content"], [
                {"speaker": "Example speaker", "text": self.frame.iloc[3]["content"]}
            ])
            self.assertEqual(len(list(text.parent.glob("*.txt"))), 4)
            self.assertEqual(len(pd.read_csv(root / "manifest.csv")), 4)

    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate transcript IDs"):
            prepare_records(pd.concat([self.frame, self.frame.iloc[[0]]]))

    def test_missing_quarter_rejected(self):
        with self.assertRaisesRegex(ValueError, "Corpus coverage mismatch"):
            prepare_records(self.frame.iloc[:3])

    def test_malformed_turn_rejected(self):
        self.frame.at[0, "structured_content"] = [{"speaker": "Example speaker"}]
        with self.assertRaisesRegex(ValueError, "invalid speaker turn"):
            prepare_records(self.frame)


if __name__ == "__main__":
    unittest.main()
