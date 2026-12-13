<div align="center">

# Earnings Lens
### Financial Q&A Agent

**Ask grounded financial questions. Compare earnings calls. Follow the evidence.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Azure OpenAI](https://img.shields.io/badge/LLM-Azure_OpenAI-0078D4)
![Pinecone](https://img.shields.io/badge/Search-Pinecone-111827)
![LangGraph](https://img.shields.io/badge/Workflow-LangGraph-1C3C3C)

**5 companies | 40 earnings calls | 8 fiscal quarters | 160 evaluation runs**

[Get started](#quick-start) |
[Architecture](#architecture) |
[Evaluation](#evaluation-results) |
[Implementation guide](docs/IMPLEMENTATION_GUIDE.md)

</div>

---

## What we built

Earnings Lens is an evidence-first financial research application built with
Streamlit, Azure OpenAI, Pinecone, LangChain, and LangGraph.

It brings three distinct workflows into one workspace:

1. **Financial Q&A:** retrieve relevant transcript passages, rerank them, check
   whether they answer the question, and generate a cited response.
2. **Quarter-to-quarter comparison:** analyze two complete earnings calls to
   identify changes, management commitments, and analyst concerns.
3. **Revenue visualization:** plot verified source figures across fiscal
   quarters instead of converting a generated paragraph into chart data.

Users can follow references to the original transcript, jump to highlighted
speaker passages, download the original TXT, and export a comparison as PDF.

**Current status:** the local application, corpus preparation, indexing,
retrieval, comparison, charts, references, PDF exports, and offline evaluation
are implemented. Hosted deployment and comprehensive safety validation remain
open. This is research support, not investment advice.

## App access

- **Local app:** [Open Earnings Lens on your computer](http://localhost:8501)
  after starting Streamlit.
- **Hosting:** local only. Cloud deployment is not part of the current scope.

The GitHub repository shares the source code and data; it is not a hosted
application. The local app does not require GitHub sign-in. Azure OpenAI and
Pinecone are still used by the research workflows when configured.

## Features

| Feature | What it does |
|---|---|
| Grounded financial answers | Answers standalone questions with source citations and an explicit insufficient-evidence response |
| Corrective retrieval | Allows at most one rewritten evidence search when the initial passages are insufficient |
| Two-call comparison | Requires a finding for each selected research topic and checks which call supplies its evidence |
| Management commitments | Separates reported completion, revision, and missing outcome evidence |
| Analyst concerns | Connects analyst questions and management responses from the same call |
| Revenue trend charts | Shows one company's total reported quarterly revenue, with source figures and units |
| References | Lists readable links vertically; each opens a new tab at the cited, highlighted speaker passage |
| Transcript browsing | Offers literal search, highlighted matches, and surrounding speaker turns |
| Fiscal-period labels | Displays full company names, approximate month spans, and actual call dates |
| PDF worksheet | Saves the current comparison and supporting passages without another model request |
| Original TXT download | Preserves the original transcript file bytes |
| Evaluation toolkit | Compares eight retrieval configurations using retrieval metrics and atomic factual assertions |

## Corpus and included data

The repository includes **40 earnings calls**: four quarters in each of FY2023
and FY2024 for five companies.

| Company | Ticker | Approximate fiscal year |
|---|---|---|
| Apple Inc. | AAPL | October through September |
| Microsoft Corporation | MSFT | July through June |
| NVIDIA Corporation | NVDA | February through January |
| Amazon.com, Inc. | AMZN | January through December |
| JPMorgan Chase & Co. | JPM | January through December |

Fiscal years are the dataset's labels, not calendar years inferred from call
dates. Apple and NVIDIA use week-based calendars; displayed month spans are
guides, not exact reporting boundaries.

**Included files**

- [Transcript inventory](data/manifest.csv).
- [Original TXT and structured JSON exports](data/transcripts/): 40 pairs.
- [Fixed chunks](data/chunks_fixed_512.jsonl): 1,098 records.
- [Semantic chunks](data/chunks_semantic.jsonl): 1,016 records.
- [Evaluation questions](data/questions.csv): 20 questions.
- [Atomic assertions](data/assertions.json): 35 factual assertions.
- [Detailed completed evaluation](results/eval_20261213_115052.csv): 160 runs.
- [Overall scores](results/summary.csv) and [scores by question type](results/summary_by_type.csv).

The source dataset is
[kurry/sp500_earnings_transcripts on Hugging Face](https://huggingface.co/datasets/kurry/sp500_earnings_transcripts).
The export script selects the configured companies and fiscal years from its
Parquet data. Third-party transcripts retain their applicable source rights;
check upstream terms before further redistribution or reuse.

Credentials, virtual environments, caches, and the approximately 1.82 GB
upstream Parquet download are deliberately **not** included.
Exported transcripts, chunk datasets, and result CSVs retain their exact file
bytes through Git using [.gitattributes](.gitattributes).

## Architecture

```mermaid
flowchart TD
    Source["Earnings transcript dataset"] --> Export["40 local TXT / JSON exports"]
    Export --> Chunk["Fixed and semantic chunking"]
    Chunk --> Embed["Azure OpenAI embeddings"]
    Embed --> Index["Pinecone document index"]

    UI["Streamlit: Earnings Lens"] --> Question["Standalone financial question"]
    Question --> Understand["Understand question and source-call filters"]
    Understand --> Retrieve["Dense search: fixed_512"]
    Index --> Retrieve
    Retrieve --> Rerank["Hosted reranking: 20 candidates to 5 passages"]
    Rerank --> Grade{"Enough evidence?"}
    Grade -->|Yes| Answer["Structured, cited answer"]
    Grade -->|No: one rewrite allowed| Retrieve
    Grade -->|Still insufficient| Refusal["Not found in the indexed transcripts"]

    UI --> Compare["Prepare two-call comparison"]
    Export --> Compare
    Compare --> Analysis["Azure structured analysis of both full calls"]
    Analysis --> Validate["Validate topics, call identity, and turn references"]
    Validate --> Findings["Changes, commitments, and analyst concerns"]
    Findings --> PDF["PDF worksheet"]
    Findings --> References["References: new tab and highlighted source passage"]
    Export --> References

    UI --> Chart["Explicit revenue chart request"]
    Export --> Figures["Catalog original revenue figures"]
    Chart --> Figures
    Figures --> Select["Azure selects source-figure references"]
    Select --> Plot["Code supplies amounts and units for the line chart"]
```

### Which search does the product actually use?

| Workflow | Evidence path | Model/service usage |
|---|---|---|
| Search & answer | **Fixed chunks + dense vector search**, then hosted Pinecone reranking | Azure embeddings and chat; Pinecone search and reranking |
| Prepare comparison | Both complete selected speaker-turn transcripts | Azure chat; **no Pinecone retrieval** |
| Revenue chart | Revenue excerpts and original numeric figures from each requested call | Azure structured selection; **no Pinecone retrieval** |
| Browse references | Manifest-listed local TXT/JSON files | No model request |
| Download worksheet | Already-generated comparison | Local PDF generation; no model request |

The retriever also supports **BM25** and **hybrid search**. Hybrid merges dense
and BM25 rankings using Reciprocal Rank Fusion, rather than adding incompatible
raw scores. Those options are available for experiments and CLI use; the UI
Q&A path explicitly selects fixed/dense/hosted reranking.

The checked-in [.env.example](.env.example) has a configurable hybrid default
for general callers. That default does **not** override the UI's explicit
search configuration.

### Grounding and validation

- The answering graph understands source-call filters, retrieves candidates,
  reranks evidence, grades sufficiency, and answers or refuses.
- Citation IDs are constrained to supplied passages. Display labels hide raw
  chunk IDs while preserving internal citation validation.
- Comparisons require every selected topic. The model selects turn references;
  code inserts original source text instead of asking the model to copy quotes.
- Changed/consistent findings require evidence from both calls. Reported
  commitment outcomes require later-call evidence.
- Analyst question/response references must belong to the same call.
- Chart extraction catalogs source figures first. The model selects a figure
  reference; code supplies the amount and converts units to USD billions.
- Reference URLs identify a manifest-listed transcript and speaker turn.
  Navigation highlights the matching passage inside the complete original TXT,
  including handling of speaker-label spacing and Windows line endings.
- Q&A citations also carry the cited chunk ID and namespace, so the original
  excerpt is highlighted in yellow rather than opening only the transcript.
- Invalid sources, missing required output, and service failures are surfaced
  explicitly; they are not replaced with successful-looking placeholders.

These checks establish source identity and preserve source text. They do not
independently verify every generated financial interpretation.

## Quick start

### 1. Install

Tested locally on **Windows with Python 3.12**. Run commands from the repository
root. Direct runtime dependencies are pinned in [requirements.txt](requirements.txt).

```powershell
git clone https://github.com/AnjanaValsan2012/financial-qa-agent.git
cd financial-qa-agent
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### 2. Configure services

Edit your local `.env`:

| Setting | Purpose |
|---|---|
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` | Your Azure OpenAI resource and credentials |
| `AZURE_OPENAI_API_VERSION` | API version supported by your deployment |
| `CHAT_DEPLOYMENT` | Actual Azure chat deployment name |
| `EMBED_DEPLOYMENT` | Actual Azure embedding deployment name |
| `EMBEDDING_DIMENSIONS` | 1,536 for the current index schema |
| `PINECONE_API_KEY`, `PINECONE_INDEX` | Your Pinecone resource and document-index name |

Deployment names can differ from model names. The example names are not a
guarantee that those deployments exist in your Azure resource.

Never commit `.env` or real keys. Existing process environment variables take
precedence over the file. Importing [config.py](config.py) makes no service calls.

### 3. Check Azure and prepare your index

The local transcripts and chunk files are included, so a fresh clone does not
need to download the upstream dataset or re-chunk it just to get started.
**Pinecone's hosted index and stored vectors are not part of Git**; prepare
your own index for Q&A.

```powershell
.\.venv\Scripts\python.exe scripts\check_azure.py
.\.venv\Scripts\python.exe scripts\create_index.py
.\.venv\Scripts\python.exe scripts\ingest.py
```

These commands contact external services and can incur charges. Ingestion
embeds the included chunks and uploads their text, vectors, and metadata.
The default document index is `earnings-rag`, with `fixed_512` and `semantic`
namespaces, a BM25-searchable `chunk_text` field, and a 1,536-dimensional cosine
`embedding` field. Pinecone integrated embeddings are not used.

### 4. Launch

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open **http://localhost:8501**.

Comparisons and charts need local transcripts and Azure chat access, but do
not require an ingested Pinecone index. Q&A additionally needs Pinecone and
available hosted reranking quota.

## How to use the app

### Ask a financial question

Enter a company and fiscal period, then choose **Search & answer**.

Examples:

- `What was Apple's revenue in Q4 fiscal 2024?`
- `What was NVIDIA's revenue in Q4 fiscal 2024?`
- `What did JPMorgan report about the FDIC special assessment in Q4 fiscal 2023?`

Each question is standalone, not a conversational follow-up. Comparison
selections do not constrain its search. Changing other widgets preserves
the result without resubmitting the question.

### Compare two quarters

1. Select a company, an earlier quarter, and a later quarter.
2. Choose research topics: demand/growth, outlook/guidance, costs/margins,
   and risks/analyst concerns.
3. Choose **Prepare comparison**.
4. Review **Key changes**, **Commitments**, and **Analyst concerns**.
5. Use **References** to inspect the cited passage in a new tab.

Changing comparison scope clears the old comparison. Preparing again makes
a new model request; browsing tabs and local source passages does not.

### Plot quarterly revenue

Try: `Plot a trend graph of Apple's revenue`.

Without an explicit date range, all available FY2023-FY2024 quarters are shown.
Supported charts cover **one company's total reported quarterly revenue**.
Product/segment revenue, other metrics, and multi-company charts are not
currently supported.

The live Apple check produced these source-verified USD-billion totals:

| Fiscal year | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|
| FY2023 | 117.2 | 94.8 | 81.8 | 89.5 |
| FY2024 | 119.6 | 90.8 | 85.8 | 94.9 |

Missing figures are labeled rather than filled. Fewer than two verified
points produces an explicit error.

### Understand the downloads

| Download | Contents |
|---|---|
| **Download worksheet (PDF)** | Current comparison, supporting passages, commitments, analyst exchanges, and evidence checklist |
| **Download transcript file** | Complete original TXT, unchanged |
| **Chart: Download as PNG** | Chart image, not the underlying dataset |

PDF generation makes no additional AI request. It uses Arial when installed,
otherwise Helvetica, with page numbers and selected periods in the filename.
The worksheet does not include standalone Q&A answers, charts, or complete
transcript files. Browser reference links are part of the interactive UI;
the worksheet retains source turn references.

## Evaluation results

The completed evaluation covers:

- **20 questions**, with **35 atomic factual assertions**.
- **2 chunking strategies x 2 search modes x 2 reranking settings**.
- **160 unique question/configuration runs**, 20 per configuration.
- **Local CPU reranking** for every rerank-enabled evaluation run.

| Chunks | Search | Rerank | Macro assertion pass | Micro assertion pass | Answer MRR |
|---|---|---|---:|---:|---:|
| Fixed | Dense | Off | 85.00% | 80.00% | 0.6026 |
| **Fixed** | **Dense** | **On** | **90.83%** | **85.71%** | **0.6372** |
| Fixed | Hybrid | Off | 85.83% | 80.00% | 0.8077 |
| Fixed | Hybrid | On | 87.50% | 80.00% | 0.7141 |
| Semantic | Dense | Off | 86.67% | 77.14% | 0.7756 |
| Semantic | Dense | On | 85.83% | 77.14% | 0.6756 |
| Semantic | Hybrid | Off | 85.42% | 77.14% | **0.8462** |
| Semantic | Hybrid | On | 85.83% | 77.14% | 0.6756 |

**Best observed answer-judge result:** fixed chunks, dense search, reranking
enabled. It passed **30 of 35 assertions**, achieved **92.31% answer-string
hit@5**, and correctly refused both unanswerable questions.

Semantic/hybrid without reranking had the highest answer MRR, but not the
highest assertion pass rate. Reranking did not improve every configuration.

### How the scores are measured

- **Macro assertion pass rate:** mean of each question's assertion pass rate.
- **Micro assertion pass rate:** total passed assertions divided by total assertions.
- **Answer MRR:** reciprocal rank of the first literal answer match in selected
  evidence, averaged over eligible questions.
- Additional CSV metrics include transcript hit@5, answer-string hit@5,
  evidence sufficiency, and correct refusal.

The assertion judge is a separate Azure chat request using the same configured
deployment as the answering agent. It is not an independently calibrated judge.
Literal answer metrics exclude questions without a literal match; correct
refusal applies only to unanswerable questions.

**Important:** this is a small, single-run Q&A evaluation, not a production
accuracy guarantee. It does not separately score comparison interpretation,
charts, PDF formatting, or safety. The UI's **hosted** reranker still needs
confirmation against these **local** reranker results.

Remaining best-configuration assertion failures concern Amazon commentary
completeness, multi-year AWS coverage, and NVIDIA analyst questions.

## Reproduce the pipeline

These steps rebuild local data and contact services where noted:

```powershell
# Downloads the upstream dataset and exports the selected calls.
.\.venv\Scripts\python.exe scripts\explore.py

# Fixed and semantic chunks; semantic chunking uses Azure embeddings.
.\.venv\Scripts\python.exe scripts\chunk.py

# Create/validate the index, then embed and upload final chunks.
.\.venv\Scripts\python.exe scripts\create_index.py
.\.venv\Scripts\python.exe scripts\ingest.py

# Check an existing ingestion without re-embedding all chunks.
.\.venv\Scripts\python.exe scripts\ingest.py --check-only

# Optional local reranker dependencies for offline evaluation.
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
.\.venv\Scripts\python.exe scripts\eval.py
```

Evaluation checkpoints each completed result and supports `--resume`.
Resume only if the questions, assertions, model configuration, and index are
unchanged. Exact-input caches are process-local and do not survive a restart.
Do not use ingestion's `--reset` unless you intend to delete and rebuild
the selected namespace.

See the [implementation guide](docs/IMPLEMENTATION_GUIDE.md) for CLI examples,
chunking parameters, index checks, error handling, and the full development
verification history.

## Repository map

```text
financial-qa-agent/
|-- app.py                         Streamlit UI, references, transcript route, PDF export
|-- config.py                      Central settings and fiscal calendars
|-- .env.example                   Credential-free configuration template
|-- requirements.txt               Runtime dependencies
|-- requirements-eval.txt          Optional local reranking dependencies
|-- src/
|   |-- chunking.py                Fixed and semantic chunk preparation
|   |-- llm.py                     Azure embedding/chat clients
|   |-- retriever.py               Dense, BM25, and hybrid retrieval
|   |-- rerank.py                  Hosted/local reranking
|   |-- graph.py                   Corrective LangGraph Q&A workflow
|   |-- judge.py                   Atomic assertion answer judge
|   |-- comparison.py              Structured two-call analysis and source validation
|   `-- charts.py                  Source-figure selection and revenue chart data
|-- scripts/
|   |-- explore.py                 Dataset selection and transcript export
|   |-- check_azure.py             Azure smoke checks
|   |-- chunk.py                   Chunking runner
|   |-- create_index.py            Pinecone document-index setup
|   |-- ingest.py                  Embedding, ingestion, and verification
|   |-- eval.py                    Eight-configuration evaluation
|   `-- generate_questions.py      Additional questions for manual review
|-- data/
|   |-- transcripts/               AAPL, AMZN, JPM, MSFT, NVDA TXT/JSON pairs
|   |-- manifest.csv               Current corpus inventory
|   |-- chunks_fixed_512.jsonl     Fixed chunk dataset
|   |-- chunks_semantic.jsonl      Semantic chunk dataset
|   |-- questions.csv              Reviewed evaluation questions
|   `-- assertions.json            Atomic factual assertions
|-- results/                       Detailed runs and aggregate scorecards
|-- tests/                         12 unittest modules
|-- docs/
|   |-- IMPLEMENTATION_GUIDE.md    Detailed setup and development record
|   |-- PROJECT_PLAN.md            Approved project design
|   |-- graph.md                   Generated agent workflow
|   `-- financial-qa-agent-architecture.png  Earlier reference diagram
`-- NOTES.md                       Technical decisions and verification history
```

The current architecture above and implemented code take precedence over the
earlier reference image.

## Tests and verification

Tests use Python's built-in `unittest` runner and mock external service calls:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Focused UI, chart, and comparison tests:
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_app.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_charts.py -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_comparison.py -v
```

Coverage includes transcript export, chunking, Azure client checks, ingestion,
retrieval, reranking, graph routing/refusal, assertions, comparison source
constraints, chart figure selection, UI state, references, and PDF pagination.
Live smoke checks are separate from mocked tests and incur service usage.

Recent verification included **20 passing UI/PDF/reference tests**, browser
checks of highlighted passage navigation, and matching **2,140 speaker turns
across all 40 original transcripts**, plus source mapping for all **2,114 chunks**
across both namespaces.

## Responsible AI, limitations, and production readiness

**Implemented:** evidence grounding, constrained citations, source-reference
validation, insufficient-evidence refusal, explicit errors, and prompts that
treat transcript content as untrusted data.

**Not yet verified or implemented:**

- Comprehensive input/output moderation and abuse testing.
- Verification of the deployed Azure content-filter configuration.
- Hosted deployment, access controls, and production operational testing.
- A calibrated accuracy evaluation for comparison interpretations.
- General chart support beyond one company's total quarterly revenue.
- Elimination of all chart console warnings observed during development.

Charts use lexical metric filtering plus model selection, not a complete
financial metric ontology. Full-call comparison can incur higher token usage
and latency. Prompts distinguish source-call periods from future guidance,
but interpretations can still be imperfect.

Runtime Q&A sends questions and selected evidence to the configured services;
comparison sends both selected full transcripts to Azure OpenAI. Review data
handling, cost, quota, and safety settings before deploying for other users.
No guarantee against inappropriate or incorrect answers is made.

## Project documentation

- [HTML recording companion](docs/demo-talking-points.html):
  complete fixed/semantic chunk examples, all Pinecone record fields and vectors,
  a real question embedding, and a clickable example of yellow source highlighting.
  It also explains evidence-grading criteria, the exact grader instruction,
  returned fields, retry routing, validation, and the limits of the checks.
  Download the HTML and open it in a browser;
  GitHub displays HTML source rather than running the page.
- [Demo refresh script](scripts/build_demo_page.py): verifies example records
  with read-only Pinecone fetches and generates one Azure filter-extraction
  response and one question embedding. It does not re-ingest or generate an answer.
- [Implementation guide](docs/IMPLEMENTATION_GUIDE.md): reproducible commands,
  implementation details, and verification history.
- [Approved project plan](docs/PROJECT_PLAN.md): agreed scope and architecture.
- [Generated agent graph](docs/graph.md): LangGraph workflow.
- [Technical notes](NOTES.md): development decisions and checks.
- [Detailed evaluation](results/eval_20261213_115052.csv) and
  [aggregate scorecard](results/summary.csv): inspect the actual outcomes.

Public repository visibility does not itself grant a software or data license.
No project-wide license has been selected.
