"""Chunk the manifest's transcripts and export one JSONL per strategy."""

import argparse
import csv
import json
import sys
from datetime import datetime
from itertools import product
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src.chunking import chunk_fixed, chunk_semantic, token_count
from src.llm import create_embeddings


def load_transcripts() -> list[dict]:
    with config.MANIFEST_PATH.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = set(product(config.TICKERS, config.FISCAL_YEARS, range(1, 5)))
    keys = [(row["symbol"], int(row["year"]), int(row["quarter"])) for row in rows]
    if len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError("Manifest must contain each configured fiscal quarter exactly once.")

    transcripts = []
    for row, (symbol, year, quarter) in zip(rows, keys):
        transcript_id = f"{symbol}_{year}_Q{quarter}"
        stem = config.TRANSCRIPTS_DIR / symbol / f"{year}_Q{quarter}"
        record = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        expected_metadata = {
            "transcript_id": transcript_id, "symbol": symbol, "year": year,
            "quarter": quarter, "date": row["date"], "chars": int(row["chars"]),
        }
        if any(record.get(key) != value for key, value in expected_metadata.items()):
            raise ValueError(f"{transcript_id}: JSON metadata does not match the manifest.")
        text = stem.with_suffix(".txt").read_text(encoding="utf-8")
        if not text.strip() or text != record.get("content") or len(text) != int(row["chars"]):
            raise ValueError(f"{transcript_id}: TXT/JSON content or character count mismatch.")
        transcripts.append(record)
    return sorted(transcripts, key=lambda record: record["transcript_id"])


def make_records(chunks: list[str], transcript: dict, strategy: str) -> list[dict]:
    metadata = {
        key: transcript[key] for key in ("transcript_id", "symbol", "year", "quarter")
    }
    metadata["date"] = datetime.fromisoformat(transcript["date"]).date().isoformat()
    return [
        {
            "id": f"{transcript['transcript_id']}#chunk_{index:03d}",
            "text": text,
            "metadata": {**metadata, "chunk_index": index, "strategy": strategy},
        }
        for index, text in enumerate(chunks)
    ]


def export_strategy(transcripts: list[dict], strategy: str) -> None:
    print(f"\nPreparing {strategy} chunks for {len(transcripts)} transcripts...", flush=True)
    embeddings = create_embeddings() if strategy == config.SEMANTIC_NAMESPACE else None
    records = []
    for number, transcript in enumerate(transcripts, start=1):
        text = transcript["content"]
        chunks = (
            chunk_fixed(text) if strategy == config.FIXED_NAMESPACE
            else chunk_semantic(text, embeddings)
        )
        records.extend(make_records(chunks, transcript, strategy))
        print(
            f"[{number}/{len(transcripts)}] {transcript['transcript_id']}: "
            f"{len(chunks)} chunks", flush=True,
        )
    if len({record["id"] for record in records}) != len(records):
        raise ValueError(f"{strategy}: duplicate chunk IDs.")

    path = config.CHUNK_PATHS[strategy]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)

    lengths = [token_count(record["text"]) for record in records]
    print(
        f"{strategy}: {len(records)} chunks; tokens min/median/max = "
        f"{min(lengths)}/{median(lengths):g}/{max(lengths)}", flush=True,
    )
    print(f"Saved: {path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategy", choices=(config.FIXED_NAMESPACE, config.SEMANTIC_NAMESPACE),
        help="Run just one strategy; by default run both.",
    )
    args = parser.parse_args()
    transcripts = load_transcripts()
    strategies = (
        (args.strategy,) if args.strategy
        else (config.FIXED_NAMESPACE, config.SEMANTIC_NAMESPACE)
    )
    for strategy in strategies:
        export_strategy(transcripts, strategy)
    print("\nChunk export complete. No Pinecone writes were made.", flush=True)


if __name__ == "__main__":
    main()
