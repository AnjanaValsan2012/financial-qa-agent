# Build notes

## Phase 0 scope

Scaffold only: no data download, Azure calls, Pinecone writes, or remote
repository creation. Local evaluation dependencies are separated from hosted
app requirements as the plan requires.

Generated manifest, question CSV, chunk files, graph, and report are intentionally
not fabricated as empty deliverables. Their parent directories are scaffolded.

## Phase 1 results

- Restored missing virtual-environment dependencies with
  `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` successfully;
  pinned direct dependencies after this first successful install.
- Verified installed APIs: huggingface_hub 2.5.0 `hf_hub_download` accepts
  `repo_type="dataset"` and `cache_dir`; pandas 3.1.2 / PyArrow 26.0.1
  `read_parquet(engine="pyarrow", columns=..., filters=...)` works on this file.
  No load-all fallback was needed.
- Downloaded dataset revision `f3ded372da8d18dc6ad98955c4558e34b5fe6d45`;
  Parquet size 1,824,805,388 bytes, 33,362 source calls. Hub metadata declares
  MIT; no independent legal review was performed.
- API representation difference: `structured_content` loads as a NumPy
  ndarray of speaker/text dictionaries, not a Python list. Export converts
  the array with `tolist()` before JSON serialization; source text is preserved.
- Exported 40 transcripts: 5 tickers x 2 fiscal years x 4 quarters. Validated
  all 40 TXT/JSON pairs against manifest character counts and transcript IDs.
- Three answer spot-checks passed in context: AAPL_2024_Q4 revenue 94.9,
  NVDA_2024_Q4 revenue 22.1, JPM_2023_Q4 FDIC assessment 2.9 (all USD billions).
- Four focused unit tests passed: ndarray export/re-run, duplicate IDs,
  missing fiscal quarter, and malformed speaker turn.
- Windows cache warns that symlinks are unavailable; download still succeeded.
  No elevated permissions or machine configuration changes were needed.
- No Azure or Pinecone calls were made. Stop here pending Phase 2 approval.

## Phase 2 progress

- Verified langchain-openai 1.8.6 client fields and aliases before implementation:
  both wrappers accept `azure_endpoint`, `api_key`, `api_version`, and
  `azure_deployment`; embeddings accept `dimensions`. Chat response text is
  available through `AIMessage.text`.
- Implemented reusable clients and smoke checks; importing them makes no
  requests. No temperature is passed to the chat client.
- Live `scripts/check_azure.py --embeddings-only` succeeded against the owner's
  configured endpoint and embedding deployment with API version from `.env`.
  Returned 1,536 finite values and a nonzero vector.
- No transcript content was sent; the request used one synthetic sentence.
  No Pinecone calls have been made.
- Five focused mocked tests passed: missing credentials, deployment wiring,
  wrong-size/non-finite/zero embeddings, valid embeddings, and empty chat text.
- Configured the existing `gpt-4.1-mini` chat deployment in the local `.env`.
  Full live `scripts/check_azure.py` passed: embedding length 1,536 and chat
  response `OK`. Phase 2 acceptance checks are complete; no Phase 3 work has
  started. No credentials were printed or committed.

## Phase 3 results

- Verified installed APIs before use: langchain-experimental 0.4.2
  `SemanticChunker`, langchain-text-splitters 1.2.0
  `RecursiveCharacterTextSplitter.from_tiktoken_encoder`, and tiktoken 0.14.0.
- SemanticChunker accepts an embeddings client directly. Configured its default
  buffer of one neighbouring sentence on each side and 95th-percentile threshold
  explicitly. No chat calls are used.
- The package emits a deprecation warning that langchain-experimental is being
  sunset. The installed API still works; retained the approved implementation
  rather than replacing the strategy.
- Actual fixed-split validation initially found 27 chunks over 512 tokens (513
  tokens in observed examples). Root cause: default whitespace stripping changes
  BPE tokenization. Disabled stripping, added a minimal regression test, and
  verified every final fixed chunk is at most 512 tokens. No arbitrary token
  safety margin or content truncation was used.
- Generated `chunks_fixed_512.jsonl`: 1,098 chunks, token min/median/max
  15/464.5/512. Generated `chunks_semantic.jsonl`: 1,016 chunks,
  token min/median/max 2/217/4,269. These replace earlier unmeasured count estimates.
- Validated unique IDs, output shape, contiguous per-transcript indices, metadata,
  full coverage of all 40 transcripts and source text (ignoring whitespace
  normalization for semantic output). Five focused chunking tests passed.
- AAPL_2024_Q4 `94.9` appears in fixed chunks 001 and 006 and semantic chunk 000.
- Semantic output includes 96 chunks shorter than 20 tokens. This is measured
  behaviour, not evidence of good retrieval; assess it during evaluation.
- Inspected a real three-sentence example separately. The wrapper sends token-ID
  arrays to Azure and includes its default SDK `model` label
  `text-embedding-ada-002`; the configured Azure deployment controls routing.
  Confirmed the live response model is `text-embedding-3-small`. No model change
  was made. This distinction matters when inspecting raw SDK request arguments.
- Final chunk vectors are not yet generated or stored. Sentence-window vectors
  were used only to choose semantic boundaries. No Pinecone calls were made.
  Phase 3 acceptance checks passed; stop before Phase 4 pending owner approval.

## Phase 4 results

- Verified Pinecone Python SDK 10.3.0 against installed source before use, then
  authenticated and confirmed no existing indexes in the selected project.
- Created the approved document index `earnings-rag`: managed AWS `us-east-1`,
  BM25 string `chunk_text` (English), dense cosine `embedding` (1,536 dimensions).
  No Pinecone-integrated embedding was enabled.
- SDK differences/clarifications:
  - Creation accepts explicit `deployment={"deployment_type": "managed", ...}`;
    `indexes.create` waits for readiness with its timeout.
  - Namespace methods are directly on the index, not `index.namespaces`.
    `describe_namespace(name=...).record_count` supplies counts.
  - `documents.batch_upsert` returns aggregated success/failure counts; batch
    failures are not automatically raised. The script explicitly checks these
    outcomes. The SDK splits HTTP-413 oversized batches.
  - Search matches expose `match.id`, `match.score`, and `match.<field>`, not
    `match._id`. Raw serialized JSON still uses `_id` and `_score`.
  - Fetch `response.documents` is a dictionary keyed by document ID.
  - Metadata is upserted at document top level and indexed for filters without
    declaring it in the document search schema. Live equality filters passed.
- Generated final Azure embeddings and uploaded 1,098 fixed_512 documents and
  1,016 semantic documents, in batches of 32. Both remote counts match JSONL
  counts. Fetched samples in each namespace preserved exact text, metadata,
  and 1,536-dimensional vectors. No re-chunking was performed.
- Live BM25 `FDIC special assessment` searches and dense FDIC searches returned
  JPM chunks in both namespaces. Unfiltered searches were not fiscal-quarter
  accurate in all top results; this is not a quality-evaluation pass. Separate
  JPM/FY2023/Q4 filtered BM25 checks passed in both namespaces.
- Nine focused tests passed: incompatible schemas, document mapping, invalid
  embedding responses, duplicate IDs, partial upsert failures, stale-ID guard,
  selected-namespace reset, count timeout, and typed fetch verification.
- Restored the missing secret-free `.env.example` and documented batching and
  indexing wait settings. No existing secrets were changed or printed.
- No reranker or chat calls were made in Phase 4. Phase 4 acceptance checks
  passed; stop before Phase 5 pending owner approval.

## Phase 5 results

- Verified installed langchain-core 1.9.0 `BaseRetriever` callback signature and
  `Document` ID/metadata interface; used Pinecone 10.3.0 typed search responses.
  `langchain-pinecone` is not installed. Kept the approved direct SDK integration;
  did not claim that newer integration releases lack document-index support.
- Implemented dense, BM25, and hybrid modes in `src/retriever.py`, one namespace
  per invocation, optional Pinecone metadata filters, top 20 by default.
- Hybrid makes two searches and combines one-based ranks by chunk ID using
  RRF with constant 60. It deduplicates results, limits output, and uses chunk ID
  to resolve score ties deterministically. BM25 requires no embeddings call.
- Returned LangChain Documents preserve text and source metadata, with both
  Document ID and metadata ID for downstream citations. Retrieval score/type
  identify cosine, BM25 or RRF scores.
- Six focused tests passed: BM25 mapping/no embedding, dense vector request,
  RRF ordering/deduplication/limits, identical namespace and filters, no-match
  versus service errors, invalid questions/vectors/configuration.
- Live CLI checks passed for Apple FY2024 Q4 revenue 94.9, NVIDIA FY2024 Q4
  revenue 22.1, and JPM FY2023 Q4 FDIC assessment 2.9 across all three modes
  and both namespaces (18 checks). Each found the answer string in the top five
  and every returned candidate matched the explicitly supplied transcript filter.
- No automatic filter extraction, reranking or answer generation was performed.
  No Pinecone writes or chunk re-embedding were needed. Dense/hybrid retrieval
  embedded the sample questions and made Pinecone reads.
- Phase 5 acceptance checks passed. Stop before Phase 6 pending owner approval.

## Phase 6 results

- Inspected installed Pinecone 10.3.0 `inference.rerank` signature: accepts model,
  query, documents, top_n, return_documents and model-specific parameters.
  Results expose original input `index` and `score`; the response model is checked
  to reject silent model substitution.
- Live model metadata confirmed `bge-reranker-v2-m3`, 100 maximum documents,
  1,024 maximum sequence length, and `truncate` values END/NONE. Model lookup
  is keyword-only: `get_model(model=...)`; an initial positional probe failed.
- Installed missing evaluation dependencies from `requirements-eval.txt`.
  FlagEmbedding 1.4.2 imported successfully and is now pinned. Verified its
  FlagReranker constructor and compute_score APIs before running the local model.
  `pip check` passed after installation.
- Local scoring uses CPU/full precision, normalized scores, max_length=1,024,
  and batch_size=8. The installed implementation tokenizes query and passage,
  truncates to the pair limit with only-second truncation, then restores scores
  to original input order. Single-score results are handled explicitly.
- Downloaded/cached BAAI/bge-reranker-v2-m3; Windows symlink warning did not
  prevent operation. The local model is loaded lazily and reused in-process.
  Hosted app imports do not require FlagEmbedding or load model weights.
- Hosted and local live tests each reranked the same type of 20 semantic AAPL
  FY2024 Q4 candidates and returned five. Answer-bearing chunk_000 moved from
  retrieval rank two to rerank rank one. Both top-five ID orders were:
  000, 001, 010, 016, 021. Hosted top score 0.999323; local top score 0.999309.
  This is one observed example, not a general quality claim.
- Hosted truncation END and local length limits affect scoring inputs only.
  Original text and citation metadata remain intact; long semantic chunks can
  contain evidence outside the scoring window. Keep this limitation in evaluation.
- Six focused tests passed for index mapping/source preservation, local sorting,
  scalar scores/fewer candidates, malformed results/model substitution, service
  failures and invalid inputs/no candidates. No silent backend fallback is used.
- No Pinecone index writes, chat-model calls, or agent implementation occurred.
  Phase 6 acceptance checks passed; stop before Phase 7 pending owner approval.

## Phase 7 results

- Verified installed LangGraph 1.2.25 StateGraph and conditional routing APIs,
  plus AzureChatOpenAI structured-output signature. Used json_schema/strict
  with typed QueryFilters and Grade models; live gpt-4.1-mini calls passed.
- Implemented typed workflow state with candidates and reranked Documents,
  evidence sufficiency/reason, query rewrite, retry count, answer and cited sources.
  The graph is built from supplied clients; importing it makes no service calls.
- Understand retains unknown tickers as filters. Prompts distinguish requested
  guidance periods from source-call periods and avoid a single restrictive year
  for multi-year comparisons. This is model-driven and still needs evaluation.
- Retrieve preserves filters on rewrite; Rerank and Grade use the original
  question. One retry is enforced; MAX_RETRIES zero disables it. Missing rewrites
  when a retry is required raise an explicit validation error.
- Grade and Answer prompts treat transcript/question content as untrusted data.
  Citation validation rejects missing or unknown chunk references, preserves
  original passages, and returns only cited sources. It does not prove every
  factual claim is supported; the evaluation phase remains necessary.
- Live Apple check returned $94.9 billion with citation
  [AAPL_2024_Q4#chunk_000], zero retries, and a sufficient-evidence grade.
- Live TSLA check retained symbol=TSLA, retrieved no candidates on both attempts,
  returned the exact not-found text, and had empty sources and one retry.
  No answer-generation or hosted rerank request was made for empty candidates.
- Seven focused mocked workflow tests passed: cited answer/candidate retention,
  original-question retry semantics, unknown-company refusal, zero-retry setting,
  invalid citations, missing rewrite/service errors, and empty question.
- CLI persisted the generated Mermaid graph to docs/graph.md. No index writes
  or transcript re-embedding were performed. Phase 7 checks passed; stop before
  Phase 8 evaluation and Phase 9 UX pending owner approval.

## Phase 8 progress

- Owner chose evaluation before UI, replacement of FY2025 questions 4/6/7
  with verified FY2023-24 questions, and a separate per-type summary CSV.
- Verified replacement answers: NVIDIA FY2024 Q3 Data Center revenue 14.5;
  Microsoft FY2024 Q1 Azure growth 29% (28% constant currency); growth drivers
  increased GPU capacity, better GPU utilization, and per-user growth.
- Corrected literal matching, not facts, for NVIDIA outlook (`24 billion`)
  and JPM FY2024 Q4 income (`14 billion`) based on actual transcript wording.
  Verified commentary references and NVIDIA analyst questions in speaker turns.
- Implemented eight-config evaluation with checkpoint/resume and local-only
  reranking. Added a rerank_enabled graph option defaulting to True; the agent's
  existing behavior is preserved. Disabled reranking selects the first five.
- Initial run stopped after six rows: question 7's answer generated an unknown
  citation, correctly rejected by the guard. Root fix: structured answer claims
  whose citation field has an enum of available evidence IDs; application code
  formats citations. Did not weaken the citation check or convert the error to
  a refusal. Resumed successfully through question 7.
- At owner request, added 35 atomic factual assertions for all 20 questions
  and a separate structured answer judge. It returns per-assertion pass/fail
  and reasons; code validates exact verdict coverage and calculates rates.
  Macro rates give equal weight to queries; micro rates give equal weight to
  assertions. Same configured gpt-4.1-mini is used in a separate judge call.
- Six previously saved answers were judged without re-running their agent calls.
  Question 7 passed all three assertions with and without reranking in the first
  two configurations. This is a partial observation, not the final scorecard.
- Sixteen focused tests passed for metrics, local-only configuration selection,
  summary completeness, graph routes/structured citations and judge verdicts.
- Added process-local exact question/passage score caching and identical chat
  request caching to reduce repeated work across configurations. Neither cache
  changes model settings or candidate selection, and neither persists on restart.
  Twenty-three combined reranking/evaluation/graph/judge tests passed, including
  ranking preservation when cached candidates are reordered. Resumed the saved
  evaluation without re-running completed rows; local reranking remains CPU-only.
- Completed results/eval_20261213_115052.csv: 160 unique rows, 20 per
  configuration; summary.csv has eight rows and summary_by_type.csv has 48.
  Validated every assertion verdict ID/count, calculated pass rates, aggregate
  macro/micro rates, and cited-source membership in selected evidence.
  All 80 enabled reranking runs used local; 80 runs disabled reranking.
- Best observed answer-judge scores: fixed_512/dense/rerank on, macro 90.83%,
  micro 85.71% (30/35). Five failed assertions cover Amazon commentary (one),
  multi-year AWS comparison (one), and NVIDIA analyst questions (three).
  Semantic/hybrid/rerank off has the highest answer MRR, 0.8462, but lower
  answer-judge scores. No universal reranking improvement was observed.
- This is a small single-run evaluation using the same model for answering and
  judging; hosted reranking still needs confirmation before production claims.
  Phase 8 complete; await owner approval before Phase 9 UI. Optional question
  generation is implemented for owner review but has not been run.

## Phase 9 local UI integration

- Kept the existing Earnings Lens design; connected a prominent standalone
  financial query form to the existing agent. It searches the full indexed
  corpus independently of comparison selections. Fixed/dense retrieval and
  hosted Pinecone reranking are explicit; no local model is loaded.
- Answers show cited source expanders and retrieval status. Blank questions,
  refusals and service/validation errors are explicit; failed requests clear
  stale results. Only form submission invokes the agent, and index connections
  close even on failure.
- Reduced heading/setup bulk, consolidated comparison-preview status into one
  banner, and replaced focus pills with checkboxes separated from the action.
  Comparison, commitment and concern analysis remain previews by owner choice.
  Removed the disconnected follow-up chat rather than implying conversation.
- Local source search highlights escaped literal matches in passages and
  surrounding turns. Short call dates are separate from approximate fiscal spans.
  Full company names come from the exported corpus; calendars are configured.
- Month guides: Apple Oct-Sep (52/53-week calendar), Microsoft Jul-Jun,
  NVIDIA Feb-Jan (week-based), Amazon and JPMorgan Jan-Dec. Fiscal labels
  remain unchanged; approximate spans do not affect retrieval filtering.
  Calendar references:
  https://s2.q4cdn.com/470004039/files/doc_earnings/2024/q4/filing/10-Q4-2024-As-Filed.pdf
  https://www.microsoft.com/investor/reports/ar24/index.html
  https://nvidianews.nvidia.com/_gallery/download_pdf/65d669a33d63329bbf62672a/
  https://www.sec.gov/Archives/edgar/data/1018724/000101872425000004/amzn-20241231.htm
  https://www.jpmorganchase.com/content/dam/jpmc/jpmorgan-chase-and-co/investor-relations/documents/quarterly-earnings/2024/4th-quarter/corp-10k-2024.pdf
- Eighteen combined UI/graph tests passed. Live browser query returned Apple
  FY2024 Q4 revenue $94.9 billion with a supplied source and zero retries.
  Browser checks confirmed highlighted local search and responsive layout.
  Hosted deployment and generated comparison analysis are not implemented.

## Phase 9 follow-up: working comparisons and transcript links

- Owner requested readable transcript links instead of chunk numbers. Answers
  now link to a manifest-validated browser route displaying the complete original
  TXT file, with a download. Evidence excerpts remain available. Arial is used
  throughout, with larger, heavier answer text. Retrieval diagnostics are hidden
  under an explanatory expander; the one retry is a rewritten evidence search.
  Browser validation matched all 46,244 characters of Apple's Q4 FY2024 file.
- Owner subsequently approved replacing comparison previews with real analysis.
  Prepare comparison now sends both complete selected speaker-turn transcripts to
  Azure and renders findings, commitments and analyst exchanges. Previous preview
  context is discarded with a notification. Failed generation clears stale results.
- Initial live output omitted a topic and paraphrased quotes. Fixed the root cause:
  the schema requires a keyed finding for each selected topic, and the model chooses
  source references only. Code supplies original turn text and verifies the source
  call, required evidence on both sides and later evidence for commitment outcomes.
  Supporting passages expand on demand and link to full transcripts.
- Distinguish guidance target periods from source-call periods in the prompt.
  Interpretations remain model-generated and require review; source validation is
  not an independent financial correctness guarantee. Missing evidence is explicit.
- Twenty-seven UI/comparison/graph tests passed. Live Apple Q3-to-Q4 FY2024
  comparison rendered exactly four non-empty selected-topic findings with original
  source passages; no placeholder statements remained. Tab/search interactions
  reuse saved analysis. Preparing again regenerates it and consumes Azure quota.
  The worksheet now exports findings and supporting text. Deployment remains pending.

## Revenue chart follow-up

- Explicit graph/plot/chart requests now use a dedicated total-company revenue
  path. Owner chose all available fiscal quarters when no dates are specified.
  Chart requests inspect each selected local call, not the Q&A top-five passages.
- Code catalogs actual source amounts and units; the model selects figure
  references only. Product-labeled revenue, income and cash-flow figures are
  excluded. Unknown figures and omitted periods are explicit errors, and missing
  values are never filled. At least two verified points are required.
- A native line/point chart shows fiscal quarters and USD billions, with Arial
  axis labels, data and transcript links. Ordinary text Q&A remains unchanged.
  Saved charts do not regenerate on other widget interactions.
- Twenty focused UI/chart tests passed. Live Apple values across FY2023 Q1
  through FY2024 Q4 matched 117.2, 94.8, 81.8, 89.5, 119.6, 90.8, 85.8,
  94.9 billion. The browser displayed all eight correct points.
- RAI status is partial: grounding/citation/refusal checks exist, but app-level
  moderation, abuse testing and Azure filter verification are not complete.
  Do not promise that inappropriate answers cannot occur.

## Section 12 API verification

Installation does not prove service eligibility or live API compatibility.
Verify each item before relying on it in its implementation phase.

| Item | Status |
|---|---|
| Pinecone SchemaBuilder, create, document upsert/search, result fields | Verified against SDK 10.3.0 and live Phase 4 creation, ingestion, fetch, counts and searches |
| langchain-pinecone document-index support | Not installed; used the approved direct SDK retriever, with no integration/design change |
| Hosted rerank input/results | Verified SDK and live Phase 6 scoring of retrieved Documents |
| Rerank batch/token limits and truncation | Live metadata: 100 docs, 1,024 tokens, END/NONE; local scoring uses 1,024 pair tokens |
| SemanticChunker import/signature | Verified and run successfully in Phase 3; deprecation warning noted above |
| Azure API version and deployment quota | Live embedding/chat checks and full Phase 4 embedding run passed under current quota |
| Parquet filters and structured_content shape | Verified in Phase 1; ndarray conversion required, detailed above |
| Expected answers | Three Phase 1 spot-checks passed; all remaining answers still need review |
| Counts, cost, RAM, latency estimates | Unmeasured; record actual observations later |

## Questions to resolve before the affected phase

- Questions 4, 6, and 7 were replaced with verified FY2024 questions with owner
  approval; the FY2023-24 corpus remains unchanged.
- Owner chose eight overall rows in summary.csv and a separate per-type CSV.
- Published pricing, free-tier rules, dataset permissions, and hosting/model
  availability remain unverified claims, not guarantees.
