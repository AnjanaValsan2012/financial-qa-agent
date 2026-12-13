"""Token-bounded fixed chunks and embedding-based semantic chunks."""

import tiktoken
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from src.llm import create_embeddings


def token_count(text: str) -> int:
    encoding = tiktoken.get_encoding(config.TOKEN_ENCODING)
    return len(encoding.encode(text, disallowed_special=()))


def require_text(text: str) -> None:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Chunking requires non-empty transcript text.")


def chunk_fixed(text: str) -> list[str]:
    require_text(text)
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name=config.TOKEN_ENCODING,
        chunk_size=config.FIXED_CHUNK_TOKENS,
        chunk_overlap=config.FIXED_CHUNK_OVERLAP,
        disallowed_special=(),
        # Stripping a leading space can change BPE tokens and exceed the limit.
        strip_whitespace=False,
    )
    chunks = splitter.split_text(text)
    if not chunks or any(
        token_count(chunk) > config.FIXED_CHUNK_TOKENS for chunk in chunks
    ):
        raise ValueError("Fixed chunking failed to respect the configured token limit.")
    return chunks


def chunk_semantic(
    text: str, embeddings: Embeddings | None = None,
) -> list[str]:
    require_text(text)
    splitter = SemanticChunker(
        embeddings=embeddings if embeddings is not None else create_embeddings(),
        buffer_size=1,
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=95,
    )
    chunks = splitter.split_text(text)
    if not chunks or any(not chunk.strip() for chunk in chunks):
        raise ValueError("Semantic chunking returned empty passages.")
    return chunks
