import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pinecone.models.documents import FetchDocumentsResponse

from scripts.create_index import build_schema, validate_schema
from scripts.ingest import (
    check_stored_sample, ingest_namespace, load_chunks, make_documents, wait_for_count,
)


class IngestTests(unittest.TestCase):
    def setUp(self):
        self.record = {
            "id": "AAPL_2024_Q4#chunk_000",
            "text": "Revenue was $94.9 billion.",
            "metadata": {
                "transcript_id": "AAPL_2024_Q4", "symbol": "AAPL", "year": 2024,
                "quarter": 4, "date": "2024-10-31", "chunk_index": 0,
                "strategy": "fixed_512",
            },
        }
        self.vector = [0.1] * 1536

    def test_existing_incompatible_schema_is_rejected(self):
        fields = build_schema()
        description = Mock()
        description.schema.to_dict.return_value = fields
        validate_schema(description)
        fields["fields"]["embedding"]["dimension"] = 1024
        with self.assertRaisesRegex(ValueError, "schema does not match"):
            validate_schema(description)

    def test_document_mapping_preserves_text_vector_and_filter_metadata(self):
        documents = make_documents([self.record], [self.vector])
        self.assertEqual(documents[0]["_id"], self.record["id"])
        self.assertEqual(documents[0]["chunk_text"], self.record["text"])
        self.assertEqual(documents[0]["embedding"], self.vector)
        self.assertEqual(documents[0]["year"], 2024)
        self.assertNotIn("metadata", documents[0])

    def test_bad_embedding_count_size_or_values_fail_before_writing(self):
        for vectors in ([], [[0.1]], [[float("nan")] * 1536], [[0.0] * 1536]):
            with self.subTest(vectors_count=len(vectors)):
                with self.assertRaises(ValueError):
                    make_documents([self.record], vectors)

    def test_duplicate_chunk_ids_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "chunks.jsonl"
            path.write_text(
                (json.dumps(self.record) + "\n") * 2, encoding="utf-8"
            )
            transcript = {
                **self.record["metadata"], "date": "2024-10-31 17:00:00"
            }
            with patch("scripts.ingest.config.CHUNK_PATHS", {"fixed_512": path}):
                with self.assertRaisesRegex(ValueError, "duplicate chunk"):
                    load_chunks("fixed_512", {"AAPL_2024_Q4": transcript})

    def test_failed_upsert_is_not_reported_as_success(self):
        index, embeddings = Mock(), Mock()
        index.describe_namespace.return_value.record_count = 0
        embeddings.embed_documents.return_value = [self.vector]
        index.documents.batch_upsert.return_value = SimpleNamespace(
            successful_item_count=0, failed_item_count=1, errors=["request rejected"]
        )
        with self.assertRaisesRegex(RuntimeError, "Pinecone accepted 0/1"):
            ingest_namespace(index, embeddings, "fixed_512", [self.record])
        index.documents.delete.assert_not_called()

    def test_stale_records_require_explicit_reset_before_embedding(self):
        index, embeddings = Mock(), Mock()
        index.describe_namespace.return_value.record_count = 1
        index.documents.list.return_value = [SimpleNamespace(id="old-id")]
        with self.assertRaisesRegex(ValueError, "stale IDs"):
            ingest_namespace(index, embeddings, "fixed_512", [self.record])
        embeddings.embed_documents.assert_not_called()
        index.documents.delete.assert_not_called()

    def test_reset_clears_only_the_selected_namespace(self):
        index, embeddings = Mock(), Mock()
        index.describe_namespace.side_effect = [
            SimpleNamespace(record_count=value) for value in (1, 0, 1)
        ]
        embeddings.embed_documents.return_value = [self.vector]
        index.documents.batch_upsert.return_value = SimpleNamespace(
            successful_item_count=1, failed_item_count=0,
        )
        ingest_namespace(index, embeddings, "fixed_512", [self.record], reset=True)
        index.documents.delete.assert_called_once_with(
            namespace="fixed_512", delete_all=True
        )

    def test_count_visibility_timeout_is_explicit(self):
        index = Mock()
        index.describe_namespace.return_value.record_count = 0
        with patch("scripts.ingest.time.monotonic", side_effect=[0, 1000]):
            with self.assertRaisesRegex(TimeoutError, "expected 1 documents, found 0"):
                wait_for_count(index, "fixed_512", 1)

    def test_fetch_checks_dictionary_response_and_exact_text(self):
        index = Mock()
        document = make_documents([self.record], [self.vector])[0]
        index.documents.fetch.return_value = FetchDocumentsResponse.from_dict({
            "documents": {self.record["id"]: document}, "namespace": "fixed_512",
        })
        check_stored_sample(index, "fixed_512", self.record)
        document["chunk_text"] = "Incorrect passage"
        index.documents.fetch.return_value = FetchDocumentsResponse.from_dict({
            "documents": {self.record["id"]: document}, "namespace": "fixed_512",
        })
        with self.assertRaisesRegex(ValueError, "stored sample"):
            check_stored_sample(index, "fixed_512", self.record)


if __name__ == "__main__":
    unittest.main()
