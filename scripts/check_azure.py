"""Test Azure connections with synthetic text, never transcript content."""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from openai import APIError

from src.llm import create_chat_model, create_embeddings


def check_embeddings() -> None:
    print("Embedding a short test sentence...", flush=True)
    vector = create_embeddings().embed_query("This is a financial document test.")
    if len(vector) != config.EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Embedding length mismatch: expected {config.EMBEDDING_DIMENSIONS}, "
            f"received {len(vector)}."
        )
    if not all(math.isfinite(value) for value in vector) or not any(vector):
        raise ValueError("Azure returned a non-finite or all-zero embedding.")
    print(f"PASS: embedding length = {len(vector)}; values are finite and nonzero.")


def check_chat() -> None:
    print("Sending one short chat test...", flush=True)
    response = create_chat_model().invoke("Reply with only the word OK.")
    if not response.text.strip():
        raise ValueError("Azure chat returned no text.")
    print(f"PASS: chat returned non-empty text: {response.text.strip()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embeddings-only", action="store_true",
        help="Test the indexing prerequisite without requiring a chat deployment.",
    )
    args = parser.parse_args()
    try:
        check_embeddings()
        if args.embeddings_only:
            print("Chat check skipped; full Phase 2 validation remains pending.")
        else:
            check_chat()
            print("PASS: Phase 2 Azure smoke checks complete.")
    except APIError as error:
        status = getattr(error, "status_code", None)
        print(
            f"Azure request failed: {type(error).__name__} (HTTP {status}). "
            "Check the resource endpoint, deployment name, API version, key, "
            "network access, and quota. No credentials were printed.",
            file=sys.stderr,
        )
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
