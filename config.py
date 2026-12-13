"""Shared configuration. Importing settings does not contact any service."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
ENV_FILE = ROOT_DIR / ".env"
load_dotenv(ENV_FILE, override=False)


def project_path(key: str, default: str) -> Path:
    """Resolve configured paths independently of the working directory."""
    path = Path(os.getenv(key, default)).expanduser()
    return path if path.is_absolute() else ROOT_DIR / path


def integer(key: str, default: int, minimum: int = 1) -> int:
    value = int(os.getenv(key, str(default)))
    if value < minimum:
        raise ValueError(f"{key} must be at least {minimum}.")
    return value


def choice(key: str, default: str, allowed: set[str]) -> str:
    value = os.getenv(key, default)
    if value not in allowed:
        raise ValueError(f"{key} must be one of {sorted(allowed)}.")
    return value


# Credentials are optional until a phase actually creates a service client.
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
CHAT_DEPLOYMENT = os.getenv("CHAT_DEPLOYMENT", "gpt-5-mini")
EMBED_DEPLOYMENT = os.getenv("EMBED_DEPLOYMENT", "text-embedding-3-small")
EMBEDDING_DIMENSIONS = integer("EMBEDDING_DIMENSIONS", 1536)
INGEST_BATCH_SIZE = integer("INGEST_BATCH_SIZE", 32)
INDEX_WAIT_SECONDS = integer("INDEX_WAIT_SECONDS", 180)
INDEX_POLL_SECONDS = integer("INDEX_POLL_SECONDS", 3)
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "earnings-rag")
PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
FIXED_NAMESPACE = os.getenv("FIXED_NAMESPACE", "fixed_512")
SEMANTIC_NAMESPACE = os.getenv("SEMANTIC_NAMESPACE", "semantic")
RERANK_MODEL = os.getenv("RERANK_MODEL", "bge-reranker-v2-m3")
LOCAL_RERANK_MODEL = os.getenv("LOCAL_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
RERANK_BACKEND = choice("RERANK_BACKEND", "pinecone", {"pinecone", "local"})
RETRIEVAL_MODE = choice("RETRIEVAL_MODE", "hybrid", {"dense", "bm25", "hybrid"})
RETRIEVAL_K = integer("RETRIEVAL_K", 20)
RERANK_TOP_N = integer("RERANK_TOP_N", 5)
RERANK_MAX_TOKENS = integer("RERANK_MAX_TOKENS", 1024)
LOCAL_RERANK_BATCH_SIZE = integer("LOCAL_RERANK_BATCH_SIZE", 8)
RRF_K = integer("RRF_K", 60)
MAX_RETRIES = integer("MAX_RETRIES", 1, minimum=0)
FIXED_CHUNK_TOKENS = integer("FIXED_CHUNK_TOKENS", 512)
FIXED_CHUNK_OVERLAP = integer("FIXED_CHUNK_OVERLAP", 50, minimum=0)
TOKEN_ENCODING = os.getenv("TOKEN_ENCODING", "cl100k_base")
TICKERS = tuple(v.strip().upper() for v in os.getenv("TICKERS", "AAPL,MSFT,NVDA,AMZN,JPM").split(",") if v.strip())
COMPANY_NAMES = {
    "AAPL": "Apple Inc.",
    "AMZN": "Amazon.com, Inc.",
    "JPM": "JPMorgan Chase & Co.",
    "MSFT": "Microsoft Corporation",
    "NVDA": "NVIDIA Corporation",
}
FISCAL_YEAR_START_MONTH = {"AAPL": 10, "AMZN": 1, "JPM": 1, "MSFT": 7, "NVDA": 2}
FISCAL_YEARS = tuple(int(v.strip()) for v in os.getenv("FISCAL_YEARS", "2023,2024").split(",") if v.strip())
HF_DATASET = os.getenv("HF_DATASET", "kurry/sp500_earnings_transcripts")
HF_PARQUET_FILE = os.getenv("HF_PARQUET_FILE", "parquet_files/part-0.parquet")

# Subsequent phases use these paths instead of embedding paths in scripts.
DATA_DIR = project_path("DATA_DIR", "data")
RESULTS_DIR = project_path("RESULTS_DIR", "results")
DOCS_DIR = project_path("DOCS_DIR", "docs")
HF_HOME = project_path("HF_HOME", ".cache/huggingface")
os.environ.setdefault("HF_HOME", str(HF_HOME))
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
QUESTIONS_PATH = DATA_DIR / "questions.csv"
ASSERTIONS_PATH = DATA_DIR / "assertions.json"
CHUNK_PATHS = {
    FIXED_NAMESPACE: DATA_DIR / f"chunks_{FIXED_NAMESPACE}.jsonl",
    SEMANTIC_NAMESPACE: DATA_DIR / f"chunks_{SEMANTIC_NAMESPACE}.jsonl",
}
SUMMARY_PATH = RESULTS_DIR / "summary.csv"
TYPE_SUMMARY_PATH = RESULTS_DIR / "summary_by_type.csv"
GENERATED_QUESTIONS_PATH = DATA_DIR / "generated_questions_review.csv"
GRAPH_PATH = DOCS_DIR / "graph.md"
REPORT_PATH = DOCS_DIR / "report.md"
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")
LANGSMITH_TRACING = choice("LANGSMITH_TRACING", "false", {"true", "false"}) == "true"

if not TICKERS or not FISCAL_YEARS:
    raise ValueError("TICKERS and FISCAL_YEARS must not be empty.")
if FIXED_NAMESPACE == SEMANTIC_NAMESPACE:
    raise ValueError("Each chunking strategy needs its own namespace.")
if FIXED_CHUNK_OVERLAP >= FIXED_CHUNK_TOKENS:
    raise ValueError("FIXED_CHUNK_OVERLAP must be smaller than FIXED_CHUNK_TOKENS.")
if RERANK_TOP_N > RETRIEVAL_K:
    raise ValueError("RERANK_TOP_N cannot exceed RETRIEVAL_K.")


if __name__ == "__main__":
    print("Configuration loaded successfully; no credentials displayed.")
    print(f"Project: {ROOT_DIR}")
    print(f"Corpus: {TICKERS}, fiscal years {FISCAL_YEARS}")
