"""Evaluate eight configurations with local reranking only, saving every row."""

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from langchain_core.documents import Document
from langchain_core.caches import InMemoryCache

import config
from src.graph import State, build_graph
from src.judge import Assertion, judge_answer


METRICS = [
    "hit_transcript_at_5", "hit_answer_at_5", "mrr_answer",
    "grader_sufficient", "correct_refusal",
    "assertion_pass_rate",
]


def expected_transcripts(question: dict[str, str]) -> set[str]:
    if question["type"] == "unanswerable":
        return set()
    return {
        f"{question['ticker']}_{year}_Q{question['quarter']}"
        for year in question["fiscal_year"].split("|")
    }


def retrieval_metrics(docs: list[Document], question: dict[str, str]) -> dict:
    expected = expected_transcripts(question)
    answer_match = question["answer_match"].strip().casefold()
    if not expected:
        return {"hit_transcript_at_5": None, "hit_answer_at_5": None, "mrr_answer": None}
    ranks = [
        rank for rank, doc in enumerate(docs, start=1)
        if answer_match and answer_match in doc.page_content.casefold()
    ]
    return {
        "hit_transcript_at_5": int(any(
            doc.metadata["transcript_id"] in expected for doc in docs[:5]
        )),
        "hit_answer_at_5": int(any(rank <= 5 for rank in ranks)) if answer_match else None,
        "mrr_answer": 1 / ranks[0] if ranks else (0.0 if answer_match else None),
    }


def evaluate_result(result: State, question: dict[str, str]) -> dict:
    selected = retrieval_metrics(result["reranked"], question)
    before = retrieval_metrics(result["candidates"], question)
    return {
        **selected,
        **{f"before_{key}": value for key, value in before.items()},
        "grader_sufficient": int(result["sufficient"]),
        "correct_refusal": int(
            result["answer"] == "Not found in the indexed transcripts."
            and not result["sources"]
        ) if question["type"] == "unanswerable" else None,
        "answer": result["answer"],
        "grade_reason": result["grade_reason"],
        "retries": result["retries"],
        "candidate_ids": json.dumps([doc.metadata["id"] for doc in result["candidates"]]),
        "selected_ids": json.dumps([doc.metadata["id"] for doc in result["reranked"]]),
        "source_ids": json.dumps([source["id"] for source in result["sources"]]),
    }


def load_questions() -> list[dict[str, str]]:
    with config.QUESTIONS_PATH.open(encoding="utf-8", newline="") as stream:
        questions = list(csv.DictReader(stream))
    required = {"id", "question", "ticker", "fiscal_year", "quarter", "expected_answer", "answer_match", "type"}
    if not questions or any(
        set(question) != required or not question["question"].strip() for question in questions
    ):
        raise ValueError("Questions CSV is empty or has an invalid schema/question.")
    if len({question["id"] for question in questions}) != len(questions):
        raise ValueError("Questions CSV contains duplicate IDs.")
    return questions


def load_assertions(questions: list[dict[str, str]]) -> dict[str, list[Assertion]]:
    raw = json.loads(config.ASSERTIONS_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or set(raw) != {question["id"] for question in questions}:
        raise ValueError("Assertions must cover exactly the evaluation question IDs.")
    for question_id, assertions in raw.items():
        if not isinstance(assertions, list) or not assertions or any(
            not isinstance(assertion, dict)
            or set(assertion) != {"id", "fact"}
            or not isinstance(assertion["id"], str) or not assertion["id"].strip()
            or not isinstance(assertion["fact"], str) or not assertion["fact"].strip()
            for assertion in assertions
        ):
            raise ValueError(f"Invalid assertions for question {question_id}.")
        if len({assertion["id"] for assertion in assertions}) != len(assertions):
            raise ValueError(f"Duplicate assertion IDs for question {question_id}.")
    return raw


def write_summaries(rows: list[dict], question_count: int) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    keys = ["namespace", "mode", "rerank_enabled"]
    counts = frame.groupby(keys).size()
    if len(counts) != 8 or not (counts == question_count).all():
        raise ValueError("Evaluation is incomplete: all eight configurations must cover every question.")
    if frame.duplicated(keys + ["id"]).any():
        raise ValueError("Evaluation contains duplicate configuration/question rows.")
    summary = frame.groupby(keys, dropna=False)[METRICS].mean().reset_index()
    summary["questions"] = counts.to_numpy()
    by_type = frame.groupby(keys + ["type"], dropna=False)[METRICS].mean().reset_index()
    for grouping, output in ((keys, summary), (keys + ["type"], by_type)):
        totals = frame.groupby(grouping)[["assertion_passed", "assertion_total"]].sum().reset_index()
        totals["assertion_pass_rate_micro"] = totals["assertion_passed"] / totals["assertion_total"]
        output["assertion_pass_rate_micro"] = totals["assertion_pass_rate_micro"].to_numpy()
        output["assertion_passed"] = totals["assertion_passed"].to_numpy()
        output["assertion_total"] = totals["assertion_total"].to_numpy()
    summary.to_csv(config.SUMMARY_PATH, index=False)
    by_type.to_csv(config.TYPE_SUMMARY_PATH, index=False)
    return summary


def main() -> None:
    from scripts.create_index import connect_index, create_client
    from src.llm import create_chat_model, create_embeddings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume", type=Path,
        help="Resume an interrupted timestamped results CSV; keep questions/configuration unchanged.",
    )
    args = parser.parse_args()
    questions = load_questions()
    assertions = load_assertions(questions)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = args.resume or config.RESULTS_DIR / f"eval_{datetime.now():%Y%m%d_%H%M%S}.csv"
    rows = []
    if args.resume:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row["rerank_enabled"] = row["rerank_enabled"] == "True"
            for metric in METRICS:
                if metric in row:
                    row[metric] = float(row[metric]) if row[metric] else None
            for key in ("assertion_passed", "assertion_total"):
                if key in row:
                    row[key] = int(row[key])
        current = {question["id"]: question for question in questions}
        if any(
            row["id"] not in current or any(
                row[key] != current[row["id"]][key] for key in current[row["id"]]
            ) for row in rows
        ):
            raise ValueError("Resume CSV questions do not match the current questions file.")
    done = {(row["namespace"], row["mode"], row["rerank_enabled"], row["id"]) for row in rows}
    client = create_client()
    index = connect_index(client)
    embeddings, llm = create_embeddings(), create_chat_model()
    llm.cache = InMemoryCache()
    rerank_cache: dict[tuple[str, str], float] = {}
    try:
        if any("assertion_pass_rate" not in row for row in rows):
            for row in rows:
                if "assertion_pass_rate" not in row:
                    row.update(judge_answer(
                        row["question"], row["answer"], assertions[row["id"]], llm,
                    ))
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        for namespace, mode, enabled in product(config.CHUNK_PATHS, ("dense", "hybrid"), (False, True)):
            graph = build_graph(
                index, embeddings, llm, namespace=namespace, mode=mode,
                backend="local", rerank_enabled=enabled,
                rerank_cache=rerank_cache,
            )
            for question in questions:
                if (namespace, mode, enabled, question["id"]) in done:
                    continue
                print(f"\nEVAL {namespace}/{mode}/rerank={enabled}, question {question['id']}", flush=True)
                start = time.monotonic()
                result = graph.invoke({"question": question["question"]})
                row = {
                    **question, "namespace": namespace, "mode": mode,
                    "rerank_enabled": enabled, "rerank_backend": "local" if enabled else "none",
                    **evaluate_result(result, question),
                    **judge_answer(question["question"], result["answer"], assertions[question["id"]], llm),
                    "seconds": time.monotonic() - start,
                }
                with path.open("a", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else list(row))
                    if stream.tell() == 0:
                        writer.writeheader()
                    writer.writerow(row)
                rows.append(row)
                print(f"Saved {len(rows)}/{8 * len(questions)} rows to {path}", flush=True)
        summary = write_summaries(rows, len(questions))
        print("\n", summary.to_string(index=False))
        print(f"PASS: eight configurations; no hosted rerank calls. Results: {path}")
    finally:
        index.close()


if __name__ == "__main__":
    main()
