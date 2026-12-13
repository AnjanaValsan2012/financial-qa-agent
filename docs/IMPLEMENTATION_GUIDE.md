# Implementation guide

Detailed setup, pipeline commands, implementation decisions, and verification
history for the Financial Q&A Agent. Start with the
[repository overview](../README.md) or the [approved design](PROJECT_PLAN.md).

## Status: Phase 8 complete; Phase 9 local UI connected

Financial Q&A and two-call comparison are connected to Azure OpenAI.
The 40 agreed transcripts have been downloaded and exported locally.
No service requests are made on import.
The phase sections record the development sequence and its verification results.

## Setup on Windows (Python 3.11+)

```powershell
git clone https://github.com/AnjanaValsan2012/financial-qa-agent.git
cd financial-qa-agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -c "import config; print('config import: OK')"
```

Set credentials and actual Azure deployment names in your local `.env`.
The import check needs no credentials. Existing process environment variables
take precedence. Never commit secrets, `.env`, or Streamlit secrets.
The selected transcripts, both chunk datasets, detailed evaluation output, and
aggregate summaries are included. Credentials, caches, virtual environments, and
the full upstream Parquet download are excluded from Git.
All model/resource names, namespaces, and artifact paths belong in `config.py`
or `.env`, not individual pipeline scripts.

Direct dependencies are pinned to the first successfully installed versions.
`requirements-eval.txt` adds FlagEmbedding only for local reranking/evaluation;
do not use that file for Streamlit deployment.

## Streamlit research workspace

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Earnings Lens opens with a query box for standalone financial questions across
all 40 indexed calls. Include the company and fiscal period. Search uses the
existing agent with fixed chunks, dense retrieval and hosted Pinecone reranking;
Azure/Pinecone credentials and available service quota are required. No local
reranking model is loaded. Answers use prominent Arial text and readable citation links instead of chunk
numbers. Each link opens the complete exported transcript in a separate browser
tab, with an original-file download. Only manifest-listed transcripts can be opened.
Evidence excerpts remain expandable. Evidence-search diagnostics are tucked into
"How the answer was checked": at most one rewritten search when initial evidence
is insufficient, not a network retry. Errors are explicit and clear previous results; rerunning
the page does not resend the question.

Explicit plot/graph/chart requests for total company revenue render a line chart.
Without a date range, all available fiscal quarters (FY2023-FY2024) are included.
Charts extract figures from each quarter's local revenue excerpts using Azure,
not the agent's top-five retrieval results or its generated paragraph.
The model selects a reference to a source figure; code supplies its exact amount
and unit. Product-labeled figures are excluded from the candidate catalog.
Missing figures are labeled, not filled; fewer than two verified points produces
an explicit error. Chart data and full-transcript links are expandable.
Product/segment revenue and other chart metrics are not currently supported.

### Responsible AI status

Grounding, citation validation, insufficient-evidence refusal and untrusted-data
prompts are implemented. These are not a comprehensive Responsible AI layer.
App-level input/output moderation and abuse testing are not implemented, and
the deployed Azure content-filter configuration has not been verified.
No guarantee against inappropriate answers should be made; verify safety controls
before production deployment.

Comparison setup is separate and collapses once a workspace is prepared.
Select a company, two fiscal quarters and research-focus checkboxes to browse
generated changes, management commitments and analyst concerns. Preparing a
comparison sends both complete selected speaker-turn transcripts to Azure OpenAI.
The output schema requires every selected topic. The model selects source
references; code inserts the original speaker-turn text instead of asking the
model to copy quotes. A vertical References section links to highlighted passages
in the full original transcripts, opening each reference in a new tab.
Comparison summaries use paragraph-sized bold text with compact line spacing.
Code verifies source call identity. Findings claimed as changed/consistent require
both calls' evidence; reported commitment outcomes require later evidence.
Unknown sources, fabricated quotes and missing topics cause an explicit error,
not placeholder output. Insufficient evidence and no qualifying commitments or
analyst exchanges are labeled honestly. Results persist across tab/search
interactions without additional model calls; preparing again regenerates them.
Source browsing remains local, with literal search,
highlighted matches, short call dates and surrounding speaker turns.
Company selectors use full names. Fiscal labels include approximate month spans:
Apple Oct-Sep, Microsoft Jul-Jun, NVIDIA Feb-Jan, Amazon/JPMorgan Jan-Dec.
For week-based calendars, these are guides, not exact reporting boundaries.
Fiscal-year names retain the corpus labels; month spans never change retrieval filters.
Changing comparison scope clears the workspace, not the independent Q&A result.
Comparison selections do not constrain agent queries, and each query is
independent, not a conversational follow-up. The downloadable PDF worksheet
saves the current comparison's generated findings, supporting quotes, commitments,
and analyst exchanges without another model request. It does not include standalone
Q&A answers, charts, or complete transcripts. PDFs use Arial when installed, otherwise
Helvetica, and include page numbers and the selected periods in the filename.
Comparison evidence is listed vertically under **References**. Each link opens a
new browser tab at the cited speaker passage, highlighted within the original
full transcript. The original TXT download remains unchanged.
Quote checks establish source identity
and verbatim text, not independent correctness of the model's interpretation.
Management claims are not independently verified outcomes. Deployment is not yet validated.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_app.py -v
```

## Folders

- `src/`: chunking, Azure clients, retrieval, reranking, agent graph, comparisons, and charts.
- `scripts/`: runnable offline pipeline steps.
- `data/`: transcript exports, manifest, chunk files, questions, and assertions.
- `results/`: completed detailed evaluation and aggregate summaries.
- `docs/`: approved plan, this guide, reference architecture, and agent graph.
- `NOTES.md`: API verification status and unresolved plan questions.

The reference diagram predates the agreed Azure/hybrid design. The written
plan takes precedence. No Section 14 decisions have been changed.

## Phase 1: explore and export

```powershell
.\.venv\Scripts\python.exe scripts\explore.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The script downloads the 1.82 GB public Parquet file once into the ignored
local Hugging Face cache. It reads only selected columns and filters by the
configured tickers and fiscal years. It exports 40 UTF-8 TXT/JSON pairs under
`data/transcripts/` plus `data/manifest.csv` (symbol, year, quarter, date, chars).
JSON includes transcript ID, metadata, raw content, and speaker turns.
Fiscal years are source labels, not calendar years derived from call dates.

Duplicate IDs, missing quarters, and malformed content/turns fail explicitly
before exports are written. Re-running overwrites the same deterministic paths.
Files from older, different corpus settings are not deleted; the manifest is
the current corpus inventory.

Open `data/transcripts/AAPL/2024_Q4.txt` for an example. Phase 1 verified
Apple FY2024 Q4 revenue ($94.9 billion), NVIDIA FY2024 Q4 revenue ($22.1 billion),
and JPMorgan FY2023 Q4 FDIC assessment ($2.9 billion) against exported text.
Other draft answers in Section 8.3 of the plan remain unverified.

## Phase 2: Azure smoke checks

Set the Azure endpoint, API key, API version, and deployment names in your
local `.env`. Use actual deployment names, which may differ from model names.
Never share keys in chat. The reusable clients live in `src/llm.py`.

```powershell
# Indexing prerequisite: one short synthetic sentence, no transcript upload.
.\.venv\Scripts\python.exe scripts\check_azure.py --embeddings-only
# Complete Phase 2 once a chat model is also deployed.
.\.venv\Scripts\python.exe scripts\check_azure.py
# Mocked unit tests make no Azure requests.
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_azure.py -v
```

The live embedding check passed with 1,536 finite values and a nonzero vector.
The full check also requires a non-empty chat response. Chat clients omit
temperature for compatibility with reasoning models. Requests have a 60-second
timeout and up to two SDK retries for transient errors.

API failures exit nonzero and report the exception type and HTTP status without
printing credentials. Check endpoint/deployment/API version for 404 errors,
credentials/access for 401/403, and quota/rate limits for 429.
The full live check passed: embeddings returned 1,536 dimensions and the existing
`gpt-4.1-mini` chat deployment replied `OK`.

## Phase 3: chunk preparation

```powershell
# Both strategies; semantic chunking calls Azure embeddings and incurs usage.
.\.venv\Scripts\python.exe scripts\chunk.py
# Re-run only one strategy if needed.
.\.venv\Scripts\python.exe scripts\chunk.py --strategy fixed_512
.\.venv\Scripts\python.exe scripts\chunk.py --strategy semantic
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_chunking.py -v
```

The manifest selects the current corpus; the script validates TXT/JSON metadata
and content before chunking. Output files are replaced only after each strategy
finishes. Each JSONL line contains `id`, `text`, and `metadata` (transcript ID,
ticker, fiscal year/quarter, call date, chunk index, and strategy).

| Strategy / output | Chunks | Tokens min / median / max |
|---|---:|---|
| `data/chunks_fixed_512.jsonl` | 1,098 | 15 / 464.5 / 512 |
| `data/chunks_semantic.jsonl` | 1,016 | 2 / 217 / 4,269 |

Fixed splitting uses RecursiveCharacterTextSplitter with token-based sizing,
a 512-token maximum and a target overlap of 50 tokens. Whitespace is preserved
because stripping can change token counts. SemanticChunker uses sentence windows
with one neighbour on each side and a 95th-percentile cosine-distance threshold.
It calls the Azure embedding model, not the chat model, and does not enforce a
512-token limit. Sentence-joining normalizes whitespace.

Both files cover all 40 transcripts with unique IDs. Apple FY2024 Q4 revenue
`94.9` occurs in fixed chunks `001`/`006` and semantic chunk `000`.
The semantic set includes 96 chunks under 20 tokens; chunk-size variation was
retained for the Phase 8 evaluation rather than silently changing the strategy.
BM25 is a retrieval method, not a chunking strategy.

Sentence-window embeddings used to select semantic boundaries are not saved
as final chunk vectors. Phase 4 separately embedded the final chunks and uploaded
their text, vectors, and metadata.

## Phase 4: Pinecone index and ingestion

Set `PINECONE_API_KEY` in your local `.env`, keeping credentials out of Git.
The approved document index is `earnings-rag`, managed on AWS `us-east-1`.
It declares a BM25-searchable `chunk_text` string and a 1,536-dimensional cosine
`embedding` field. Pinecone integrated embedding is not enabled; Azure generates
the vectors. Metadata stays outside the declared search schema and is filterable.

```powershell
# Creates the index if absent; validates an existing index without changing it.
.\.venv\Scripts\python.exe scripts\create_index.py
# Embeds and uploads both namespaces. This incurs Azure embedding usage.
.\.venv\Scripts\python.exe scripts\ingest.py
# Checks existing counts, fetched samples, and searches without re-embedding chunks.
# This still embeds one synthetic search question and performs Pinecone reads.
.\.venv\Scripts\python.exe scripts\ingest.py --check-only
# Mocked tests do not contact external services.
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_ingest.py -v
```

| Namespace | Uploaded documents | Vector dimensions |
|---|---:|---:|
| `fixed_512` | 1,098 | 1,536 |
| `semantic` | 1,016 | 1,536 |

Both counts match the local JSONL files. Fetched samples retained exact chunk
text, transcript/strategy metadata, and the expected vector length. The BM25
query `FDIC special assessment` and a dense FDIC question both returned JPM
chunks in each namespace. Ticker/year/quarter filters also passed live checks.
These are connectivity/indexing checks, not a retrieval-quality evaluation:
unfiltered results included other fiscal quarters.

Ingestion validates IDs and corpus metadata before writes, sends batches of
32 chunks by default, checks embedding dimensions/values and every batch result,
and polls for the expected document count after asynchronous indexing.
`INGEST_BATCH_SIZE`, `INDEX_WAIT_SECONDS` and `INDEX_POLL_SECONDS` can be set
in `.env`; defaults are 32, 180 and 3. SDK-managed upsert batching handles
oversized request splitting and reports failures explicitly.

Re-running ingestion re-embeds and overwrites matching IDs; it does not duplicate
them. Stale IDs require an explicit reset. To intentionally rebuild only one
namespace, use:

```powershell
# DELETES all documents in this selected namespace before re-ingestion.
.\.venv\Scripts\python.exe scripts\ingest.py --namespace fixed_512 --reset
```

Without `--namespace`, `--reset` clears and rebuilds both configured namespaces.
It never deletes the index. Do not reset unless you intend to replace its data.
Phase 5 retriever implementation is complete.

## Phase 5: retriever

`src/retriever.py` implements `PineconeHybridRetriever`, a LangChain
`BaseRetriever` using Pinecone's document API directly. It supports:

- `dense`: embed the question with Azure and search the cosine vector field.
- `bm25`: search chunk text without calling Azure embeddings.
- `hybrid`: run both searches with identical namespace/filters and merge by
  chunk ID using Reciprocal Rank Fusion, `sum(1 / (60 + rank))`.
  Ranks start at one; raw cosine and BM25 scores are not added together.

Each call searches only one namespace and returns up to `k` LangChain Documents
(default 20). Documents contain chunk text, `id`, and metadata including
`id`, `transcript_id`, ticker, fiscal year/quarter, date, chunk index, strategy,
namespace, `retrieval_score`, and `score_type`. Scores are cosine, BM25, or RRF
depending on the mode; they are not directly comparable across modes.
RRF ties are resolved deterministically by chunk ID.

```powershell
# Three sample questions, all three modes, both namespaces.
# Explicit ticker/year/quarter filters are supplied by the sample runner.
.\.venv\Scripts\python.exe -m src.retriever
# One question, one namespace, with no metadata restrictions.
.\.venv\Scripts\python.exe -m src.retriever "FDIC special assessment" --namespace semantic --mode bm25
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_retriever.py -v
```

For Python callers, pass a Pinecone index and an embeddings client to
`PineconeHybridRetriever`, select `namespace` and `mode`, optionally provide a
Pinecone filter dictionary through `filters`, and call `invoke(question)`.
BM25 can omit the embeddings client. The CLI also accepts `--filters` with a
JSON object when a question is supplied.

All 18 filtered sample checks passed (3 questions x 3 modes x 2 namespaces):
Apple revenue `94.9`, NVIDIA revenue `22.1`, and JPMorgan FDIC assessment `2.9`
appeared in the top five. Six focused mocked tests passed.
These smoke checks are not the full evaluation reported in Phase 8. BM25 can return fewer than
20 matches; a genuine no-match response returns an empty list. Service failures
propagate rather than being treated as no matches.

The retriever does not extract filters automatically, rerank, grade evidence,
rewrite queries, generate answers, or build the UI.

## Phase 6: reranking

`src/rerank.py` provides `rerank(query, docs, top_n=5, backend="pinecone"|"local")`.
It scores the retrieved question/passage pairs and returns the best Documents
without changing their text, IDs, or source metadata. Added metadata contains
`rerank_score`, `rerank_backend`, and `rerank_model`; the input Documents are
not modified. No-candidate input returns an empty list without a model call.
Invalid inputs/results and model/service failures surface explicitly.

- Hosted: Pinecone inference `bge-reranker-v2-m3`, with `truncate="END"`.
  Verified model limits are 100 documents and 1,024 tokens per query/passage
  pair. The normal retriever supplies 20 candidates. Hosted requests consume
  the project's reranking allowance; use local reranking for evaluation.
- Local: `FlagEmbedding.FlagReranker` with `BAAI/bge-reranker-v2-m3`, CPU,
  full precision, sigmoid-normalized scores. The first call downloads model
  weights to the ignored Hugging Face cache; the loaded model is reused within
  the process. Default batch size is 8 and pair length is 1,024 tokens.
  Dependencies remain in `requirements-eval.txt`, not hosted app requirements.

Both backends truncate model input for scoring, not the returned Document text.
Evidence near the end of a long semantic chunk may not be seen by the reranker.
The local and hosted tokenizer/inference implementations need not produce
identical scores, even with the same model and nominal length limit.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
# Each command retrieves 20 candidates, prints before/after order, and keeps five.
.\.venv\Scripts\python.exe -m src.rerank --backend pinecone
.\.venv\Scripts\python.exe -m src.rerank --backend local
# Run both on the same candidate list (default namespace is semantic).
.\.venv\Scripts\python.exe -m src.rerank --backend both
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_rerank.py -v
```

Both live backends returned five documents and ranked Apple FY2024 Q4's revenue
passage (`chunk_000`, containing `94.9`) first, improving its retrieval rank of
two in this example. Their top-five IDs agreed; scores differed slightly.
Six focused tests and dependency consistency checks passed. This single
example does not establish general reranking lift; see the Phase 8 results.
Phase 7 LangGraph agent is complete.

## Phase 7: corrective RAG agent

`src/graph.py` compiles the workflow:

```text
Understand -> Retrieve -> Rerank -> Grade -> Answer
                 ^                  |
                 |-- one rewrite ---|
                                    |-> Not found after insufficient evidence
```

Understand uses structured Azure chat output to extract optional source-call
ticker/fiscal-year/quarter filters. Symbols outside the corpus are retained
(for example TSLA), not silently dropped. Multiple companies/years leave the
corresponding filter unset. A guidance target period is distinguished from
the source call in the extraction prompt.

Retrieval uses one selected namespace and the extracted filters. Reranking
scores candidates against the original question. Grade checks the original
question against the selected excerpts and may rewrite the search query once.
The retry keeps the same metadata filters and replaces the candidates/evidence.
`MAX_RETRIES` can be zero or one; larger values are rejected to preserve the
approved bounded workflow.

Answer uses structured factual statements with a citation ID constrained by
JSON-schema enum to the supplied passages. Code formats bracketed citations
and rejects empty statements or invalid references. Returned sources include only cited passages,
their transcript IDs, full text, and metadata. Citation checks establish
source identity, not independent verification of every generated claim.
After insufficient evidence, the deterministic answer is
`Not found in the indexed transcripts.` with an empty sources list.

```powershell
.\.venv\Scripts\python.exe -m src.graph "What was Apple's revenue in Q4 fiscal 2024?"
.\.venv\Scripts\python.exe -m src.graph "What was Tesla's vehicle delivery count in Q4 2024?"
# Optional namespace, retrieval mode, and reranking backend:
.\.venv\Scripts\python.exe -m src.graph "What was Apple's revenue in Q4 fiscal 2024?" --namespace fixed_512 --mode hybrid --backend pinecone
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_graph.py -v
```

The CLI writes the generated Mermaid graph to `docs/graph.md`, prints node
progress, and reports the answer, retry count, evidence grade, and sources.
Python callers can use `build_graph(index, embeddings, llm, ...)` and
`graph.invoke({"question": question})`. The final state preserves both
`candidates` and `reranked` for later evaluation.

Live checks passed: Apple revenue was $94.9 billion with citation
`[AAPL_2024_Q4#chunk_000]` and zero retries. Tesla returned not-found with no
sources after exactly one retry, preserving the TSLA filter. Seven focused
tests passed for answers/sources, retry routing, refusal, disabled retries,
invalid citations/grades, service failures, and empty questions.
API/validation failures propagate, never masquerading as not-found.
The Streamlit UI now uses this workflow for standalone Q&A.

## Phase 8: evaluation and assertion-based answer judging

`data/questions.csv` contains 20 questions. With owner approval, former FY2025
questions 4/6/7 were replaced by NVIDIA FY2024 Q3 Data Center revenue and
Microsoft FY2024 Q1 Azure growth/growth-driver questions. The index stays
unchanged. Literal answer matches were verified against exported text, including
`24 billion` for NVIDIA guidance and `14 billion` for JPM net income.

`data/assertions.json` contains 35 atomic assertions covering all 20 questions.
Each assertion checks one fact (for example an amount, growth percentage, or
named growth driver). `src/judge.py` makes a separate structured Azure chat call
to judge each assertion against the generated answer, returning pass/fail and
a reason. Missing, contradicted, or incorrect facts fail; equivalent numeric
formatting is allowed. Verdict IDs/counts are validated in code.

```text
Question's assertion pass rate = passed assertions / total assertions
Macro pass rate = mean of question-level pass rates
Micro pass rate = all passed assertions / all assertions
```

The judge uses the configured chat deployment, as does the answering agent.
It is a separate evaluation call, not a different independently calibrated
model. It may make mistakes and cannot establish correctness of facts not
covered by the assertions. Review verdict reasons alongside the answers.

```powershell
.\.venv\Scripts\python.exe scripts\eval.py
# Resume a saved run only if questions, assertions, models, and index are unchanged.
.\.venv\Scripts\python.exe scripts\eval.py --resume .\results\eval_<timestamp>.csv
```

Evaluation runs 2 namespaces x {dense, hybrid} x {reranking off, on}. Reranking
uses only the local backend; it never calls hosted reranking. With reranking
off, the first five candidates are passed to Grade/Answer.
Every completed question is checkpointed to `results/eval_<timestamp>.csv`,
including the answer, grade, IDs, before/after retrieval metrics, assertion
counts/pass rate, and per-assertion verdict reasons.
An incomplete/erroring run does not create success-shaped summaries.

Within one evaluation process, exact question/passage pairs reuse local
rerank scores, and identical chat requests reuse an in-memory response.
Caches are shared across configurations but do not survive a restart.
Model settings, candidate selection, and scoring rules remain unchanged.
Local CPU reranking is for offline evaluation, not the planned hosted UI.

After all 160 rows complete:
- `results/summary.csv`: exactly eight overall configuration rows.
- `results/summary_by_type.csv`: separate breakdown by question type.

Summary metrics include transcript hit@5, answer-string hit@5, answer MRR,
LLM evidence sufficiency, correct refusal, and macro/micro assertion pass rates.
Answer-string metrics exclude questions with no literal match; refusal metrics
apply only to unanswerable questions. Multi-hop transcript hit means any expected
source call was found, not that all required source calls were found.
The main MRR uses selected passages; `before_mrr_answer` uses all retrieved
candidates. None of these retrieval metrics alone proves answer correctness.

Optional `scripts/generate_questions.py --count 30` samples chunks and produces
additional questions in `data/generated_questions_review.csv`, with source
transcript/chunk IDs and `reviewed=False`. Review before merging them and
writing their assertions; they are not automatically included in evaluation.

Twenty-three reranking/evaluation/workflow/judge tests passed, including
score reuse with reordered candidates. The completed run is
`results/eval_20261213_115052.csv`: 160 unique rows, 20 per configuration,
with validated assertion coverage/rates and only local reranking.

The best observed answer-judge configuration is `fixed_512`, dense retrieval,
reranking on: macro assertion pass rate 90.83%, micro 85.71% (30/35).
Its answer-string hit@5 is 92.31%, and both unanswerable questions were correctly
refused. Remaining assertion failures concern Amazon commentary completeness,
multi-year AWS comparison coverage, and NVIDIA analyst questions.
Semantic hybrid without reranking has the highest answer MRR (0.8462), but
lower answer-judge scores. Reranking does not improve every configuration.
This small, single-run set and same-model judge are not production guarantees;
local reranking results still need confirmation with the hosted backend.
Phase 8 is complete. Phase 9 local Q&A and comparison are implemented;
hosted deployment has not been validated.
