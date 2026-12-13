"""Reusable Azure OpenAI clients; importing this module makes no requests."""

import config
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings


def require_settings(*names: str) -> None:
    missing = [name for name in names if not getattr(config, name).strip()]
    if missing:
        raise ValueError(
            f"Missing Azure settings: {', '.join(missing)}. "
            "Set them in the local .env file; do not share API keys in chat."
        )


def create_chat_model() -> AzureChatOpenAI:
    require_settings(
        "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_API_VERSION", "CHAT_DEPLOYMENT",
    )
    # Reasoning models such as gpt-5-mini must not receive temperature.
    return AzureChatOpenAI(
        azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
        api_key=config.AZURE_OPENAI_API_KEY,
        api_version=config.AZURE_OPENAI_API_VERSION,
        azure_deployment=config.CHAT_DEPLOYMENT,
        timeout=60,
        max_retries=2,
    )


def create_embeddings() -> AzureOpenAIEmbeddings:
    require_settings(
        "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_API_VERSION", "EMBED_DEPLOYMENT",
    )
    return AzureOpenAIEmbeddings(
        azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
        api_key=config.AZURE_OPENAI_API_KEY,
        api_version=config.AZURE_OPENAI_API_VERSION,
        azure_deployment=config.EMBED_DEPLOYMENT,
        dimensions=config.EMBEDDING_DIMENSIONS,
        timeout=60,
        max_retries=2,
    )
