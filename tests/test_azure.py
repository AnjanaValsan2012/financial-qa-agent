import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from scripts.check_azure import check_chat, check_embeddings
from src.llm import create_chat_model, create_embeddings


class AzureTests(unittest.TestCase):
    def test_missing_key_fails_before_client_creation(self):
        with patch("src.llm.config.AZURE_OPENAI_API_KEY", ""), patch(
            "src.llm.AzureOpenAIEmbeddings"
        ) as client:
            with self.assertRaisesRegex(ValueError, "AZURE_OPENAI_API_KEY"):
                create_embeddings()
            client.assert_not_called()

    def test_factories_use_deployments_without_chat_temperature(self):
        with patch.multiple(
            "src.llm.config",
            AZURE_OPENAI_ENDPOINT="https://example.openai.azure.com",
            AZURE_OPENAI_API_KEY="test-key",
            AZURE_OPENAI_API_VERSION="2024-10-21",
            CHAT_DEPLOYMENT="custom-chat",
            EMBED_DEPLOYMENT="custom-embeddings",
            EMBEDDING_DIMENSIONS=1536,
        ), patch("src.llm.AzureChatOpenAI") as chat, patch(
            "src.llm.AzureOpenAIEmbeddings"
        ) as embeddings:
            create_chat_model()
            create_embeddings()
            self.assertEqual(chat.call_args.kwargs["azure_deployment"], "custom-chat")
            self.assertNotIn("temperature", chat.call_args.kwargs)
            self.assertEqual(
                embeddings.call_args.kwargs["azure_deployment"], "custom-embeddings"
            )
            self.assertEqual(embeddings.call_args.kwargs["dimensions"], 1536)

    def test_embedding_check_rejects_wrong_length_and_invalid_values(self):
        with patch("scripts.check_azure.config.EMBEDDING_DIMENSIONS", 1536), patch(
            "scripts.check_azure.create_embeddings"
        ) as factory:
            for vector in ([0.1], [float("nan")] * 1536, [0.0] * 1536):
                with self.subTest(first_value=vector[0]):
                    factory.return_value.embed_query.return_value = vector
                    with self.assertRaises(ValueError):
                        check_embeddings()

    def test_embedding_check_accepts_valid_vector(self):
        with patch("scripts.check_azure.config.EMBEDDING_DIMENSIONS", 1536), patch(
            "scripts.check_azure.create_embeddings"
        ) as factory:
            factory.return_value.embed_query.return_value = [0.1] * 1536
            check_embeddings()
            factory.return_value.embed_query.assert_called_once()

    def test_chat_check_rejects_empty_response(self):
        with patch("scripts.check_azure.create_chat_model") as factory:
            factory.return_value.invoke.return_value = AIMessage(content=" ")
            with self.assertRaisesRegex(ValueError, "no text"):
                check_chat()


if __name__ == "__main__":
    unittest.main()
