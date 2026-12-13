"""Download the agreed corpus and export readable transcripts and metadata."""

import json
import re
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import pandas as pd
from huggingface_hub import hf_hub_download


def prepare_records(frame: pd.DataFrame) -> list[dict]:
    """Validate the entire selection before writing any exports."""
    keys = ["symbol", "year", "quarter"]
    if frame.empty:
        raise ValueError("No transcripts matched the configured tickers and fiscal years.")
    if frame.duplicated(keys).any():
        duplicates = frame.loc[frame.duplicated(keys, keep=False), keys]
        raise ValueError(f"Duplicate transcript IDs:\n{duplicates.to_string(index=False)}")

    expected = set(product(config.TICKERS, config.FISCAL_YEARS, range(1, 5)))
    actual = set(frame[keys].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(
            f"Corpus coverage mismatch. Missing: {sorted(expected - actual)}; "
            f"unexpected: {sorted(actual - expected)}"
        )

    records = []
    for row in frame.sort_values(keys).to_dict(orient="records"):
        symbol = row["symbol"]
        year, quarter = int(row["year"]), int(row["quarter"])
        transcript_id = f"{symbol}_{year}_Q{quarter}"
        if not re.fullmatch(r"[A-Z0-9.-]+", symbol):
            raise ValueError(f"Unsafe ticker in transcript ID: {transcript_id}")
        for field in ("company_name", "date", "content"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"{transcript_id}: missing or invalid {field}")
        pd.to_datetime(row["date"], errors="raise")

        # PyArrow-backed pandas returns the list-of-struct column as an ndarray.
        turns = row["structured_content"]
        if hasattr(turns, "tolist"):
            turns = turns.tolist()
        if not isinstance(turns, list) or not turns:
            raise ValueError(f"{transcript_id}: missing or invalid speaker turns")
        for turn in turns:
            if not isinstance(turn, dict) or any(
                not isinstance(turn.get(field), str) for field in ("speaker", "text")
            ):
                raise ValueError(f"{transcript_id}: invalid speaker turn")

        records.append({
            "transcript_id": transcript_id,
            "symbol": symbol,
            "company_name": row["company_name"],
            "year": year,
            "quarter": quarter,
            "date": row["date"],
            "chars": len(row["content"]),
            "content": row["content"],
            "structured_content": turns,
        })
    return records


def export_records(records: list[dict]) -> pd.DataFrame:
    manifest = []
    for record in records:
        directory = config.TRANSCRIPTS_DIR / record["symbol"]
        directory.mkdir(parents=True, exist_ok=True)
        stem = directory / f"{record['year']}_Q{record['quarter']}"
        stem.with_suffix(".txt").write_text(record["content"], encoding="utf-8")
        stem.with_suffix(".json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        manifest.append({
            key: record[key] for key in ("symbol", "year", "quarter", "date", "chars")
        })
        print(f"Exported {record['transcript_id']}: {record['chars']:,} characters")

    result = pd.DataFrame(manifest)
    config.MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(config.MANIFEST_PATH, index=False, encoding="utf-8")
    return result


def main() -> None:
    print(f"Downloading or reusing cached dataset: {config.HF_DATASET}", flush=True)
    path = hf_hub_download(
        repo_id=config.HF_DATASET,
        filename=config.HF_PARQUET_FILE,
        repo_type="dataset",
        cache_dir=config.HF_HOME,
    )
    print("Reading selected columns with ticker and fiscal-year filters...", flush=True)
    frame = pd.read_parquet(
        path,
        engine="pyarrow",
        columns=[
            "symbol", "company_name", "year", "quarter", "date",
            "content", "structured_content",
        ],
        filters=[
            ("symbol", "in", config.TICKERS),
            ("year", "in", config.FISCAL_YEARS),
        ],
    )
    manifest = export_records(prepare_records(frame))
    print(f"\nManifest ({len(manifest)} transcripts):")
    print(manifest.to_string(index=False))
    print(f"\nManifest saved to: {config.MANIFEST_PATH}")
    print(f"Readable transcripts: {config.TRANSCRIPTS_DIR}")


if __name__ == "__main__":
    main()
