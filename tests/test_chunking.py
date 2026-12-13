import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.embeddings import Embeddings

from scripts.chunk import export_strategy, make_records
from src.chunking import chunk_fixed, chunk_semantic, token_count


class TopicEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [
            [1.0, 0.0] if "Bank" not in text else [0.0, 1.0] for text in texts
        ]

    def embed_query(self, text: str) -> list[float]:
        raise AssertionError("Semantic chunking should embed documents, not queries.")


class ChunkingTests(unittest.TestCase):
    def test_fixed_respects_token_limit_for_long_unicode_text(self):
        text = ("Revenue grew 15%. Caf\u00e9 sales improved. " * 900) + "<|endoftext|>"
        chunks = chunk_fixed(text)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < token_count(chunk) <= 512 for chunk in chunks))
        self.assertIn("<|endoftext|>", chunks[-1])

    def test_semantic_uses_embedding_distances_and_preserves_sentences(self):
        text = " ".join(
            [f"Apple revenue number {i} increased." for i in range(10)]
            + [f"Bank loans number {i} increased." for i in range(10)]
        )
        chunks = chunk_semantic(text, TopicEmbeddings())
        self.assertGreater(len(chunks), 1)
        self.assertEqual(" ".join(chunks), text)

    def test_fixed_preserves_whitespace_that_affects_token_boundaries(self):
        text = " Analyst" + " word" * 511
        self.assertEqual(token_count(text), 512)
        self.assertEqual(chunk_fixed(text), [text])

    def test_empty_text_rejected_without_creating_azure_client(self):
        with patch("src.chunking.create_embeddings") as create:
            for splitter in (chunk_fixed, chunk_semantic):
                with self.assertRaisesRegex(ValueError, "non-empty"):
                    splitter("   ")
            create.assert_not_called()

    def test_export_is_repeatable_and_ids_have_strategy_metadata(self):
        transcript = {
            "transcript_id": "AAPL_2024_Q4", "symbol": "AAPL",
            "year": 2024, "quarter": 4, "date": "2024-10-31 17:00:00",
            "content": "Revenue was $94.9 billion.",
        }
        records = make_records(["First.", "Second."], transcript, "fixed_512")
        self.assertEqual(
            [record["id"] for record in records],
            ["AAPL_2024_Q4#chunk_000", "AAPL_2024_Q4#chunk_001"],
        )
        self.assertEqual(records[1]["metadata"]["chunk_index"], 1)
        self.assertEqual(records[0]["metadata"]["date"], "2024-10-31")
        self.assertEqual(records[0]["metadata"]["strategy"], "fixed_512")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "chunks.jsonl"
            with patch("scripts.chunk.config.CHUNK_PATHS", {"fixed_512": path}), patch(
                "scripts.chunk.create_embeddings"
            ) as create:
                export_strategy([transcript], "fixed_512")
                first = path.read_bytes()
                export_strategy([transcript], "fixed_512")
                self.assertEqual(path.read_bytes(), first)
                create.assert_not_called()
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["text"], transcript["content"])
            self.assertFalse(path.with_suffix(".jsonl.tmp").exists())


if __name__ == "__main__":
    unittest.main()
