# Financial Q&A Agent — RAG over Earnings Call Transcripts

**Project:** The Gen Academy, Mastering Agentic AI Bootcamp, Week 2, Project 2: *Financial Document Intelligence Pipeline (RAG)*
**Owner:** Anjana Valsan
**Plan date:** 11 Dec 2026
**Purpose of this file:** a complete, self-contained build plan for an AI coding assistant (GitHub Copilot) to execute step by step. It records **what** to build, **why** each decision was made, and **what is still unverified**.

---

## 0. How to use this plan (instructions for the coding assistant)

1. Work **one phase at a time** (Section 10). Do not start the next phase until the current phase's acceptance checks pass and the owner confirms.
2. Before writing code that calls an external library, **check the installed version's API** (several call shapes in this plan are marked *Unverified*, Section 12). If an API differs, adapt the code and note the change in `NOTES.md`.
3. Keep every model name, index name, namespace and file path in **`config.py` / `.env`**, never hard-coded.
4. Never commit secrets. `.env` must be in `.gitignore`.
5. Prefer small, runnable scripts with a `__main__` block and clear printed output, so the owner can verify each step.
6. When a decision in this file conflicts with something you discover, **stop and explain** rather than silently changing the design.

---

## 1. Project brief (what is required)

- Build a RAG pipeline over financial documents.
- Compare **two chunking strategies**: fixed-size vs. semantic.
- Add a **reranking** step and **measure how much it helps**.
- Deliverables:
  1. Demo recording of the working agent.
  2. GitHub link (or zip) of the code.
  3. A **comparison report** (chunking strategies, retrieval modes, with/without reranking).

**What we are building:** an agent that answers financial questions about company earnings calls, with citations to the transcript passages it used, hosted as a web app.

---

## 2. Final architecture (agreed)

```
                    ┌──────── HOSTED: Streamlit Community Cloud (free) ────────┐
User (browser) ───▶ │  Streamlit chat UI  (question in → answer + sources out) │
                    │            │                                             │
                    │  LangGraph agent                                         │
                    │   1. Understand  [LLM]  → extract ticker / year / quarter│
                    │   2. Retrieve           → Pinecone hybrid (BM25 + dense) │
                    │   3. Rerank             → bge-reranker-v2-m3, keep top 5 │
                    │   4. Grade      [LLM]  → enough evidence?               │
                    │        └─ no → rewrite query, retry Retrieve once,       │
                    │                then reply "not found in transcripts"     │
                    │   5. Answer     [LLM]  → answer with citations          │
                    └──────────────────────────────────────────────────────────┘
                           │                          │                  │
                    Azure OpenAI               Pinecone (Starter)    LangSmith
              (chat model + embeddings)   index earnings-rag        (optional tracing)
                                           ns: fixed_512, semantic

OFFLINE (laptop): HF Parquet → export → chunk (2 strategies) → embed (Azure) → upsert (Pinecone)
                  eval.py → results CSV → comparison report
```

An architecture diagram image (`financial-qa-agent-architecture.png`) was produced during planning; add it to `docs/` if available. Note: the diagram shows the earlier semantic-only retrieval; the agreed design now uses **hybrid** retrieval (Section 6).

---

## 3. Tech stack and why

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11+ | Standard for the libraries below |
| Orchestration | **LangGraph** | Explicit agent graph with a conditional retry loop (corrective RAG pattern); bootcamp requirement |
| LLM / embeddings glue, chunking | **LangChain** (`langchain-openai`, `langchain-text-splitters`, `langchain-experimental`) | Standard splitters and Azure OpenAI wrappers |
| LLM provider | **Azure OpenAI** (owner has a Visual Studio subscription with **$50/month Azure credit**; no OpenAI licence) | Microsoft's FAQ confirms Azure credits can pay for Azure OpenAI; usage stops automatically when credit runs out (no surprise bill) |
| Chat model | A **mini** model with quota on the subscription: `gpt-5-mini` preferred, `gpt-4.1-mini` fallback | Visual Studio subscriptions get small quotas; mini models are deployable and are enough for this task. Model deprecation dates are near, so the name lives in `.env` |
| Embeddings | Azure OpenAI **`text-embedding-3-small`** (1,536 dimensions) | Cheap (~$0.02 per 1M tokens), good quality; same model must embed chunks and queries |
| Vector + keyword store | **Pinecone, free Starter plan, document index (Documents API)** | One index serves both BM25 full-text and dense search; full-text search is available on Starter at no extra cost |
| Reranker | **`bge-reranker-v2-m3`** — Pinecone-hosted in the app, same model run **locally** for evaluation | Starter plan allows only this reranker and only **500 rerank requests/month**; local copy gives unlimited eval runs |
| UI + hosting | **Streamlit Community Cloud** (free, deploys from GitHub) | Hugging Face Spaces (Gradio/Docker) now needs a paid plan; Render free tier sleeps after 15 min with ~1 min cold start |
| Tracing | LangSmith (optional) | Debug each graph run |

**Pinecone Starter limits (from Pinecone pricing page, Nov 2026):** 2 GB storage, 2M write units/month, 1M read units/month, up to 5 indexes, 100 namespaces per index, AWS us-east-1 only, reranking `bge-reranker-v2-m3` only at 500 requests/month. **Usage past a limit is blocked, not billed.**

---

## 4. Data

### 4.1 Dataset choice

- **Source:** Hugging Face `kurry/sp500_earnings_transcripts` (MIT licence, "for research and educational use").
- **Why this one:** clean text (not PDFs), speaker-segmented, rich metadata (ticker, fiscal year, quarter, date), good for financial Q&A. Other candidates considered: PatronusAI/financebench, Linq-AI-Research/FinDER, kensho/DocFinQA, eloukas/edgar-corpus (bigger, PDFs or non-commercial licences, or heavier to load).

### 4.2 What the data physically is

- **Not PDFs, not TXT.** The repo is a single Parquet table:
  ```
  kurry/sp500_earnings_transcripts/
  ├── README.md
  └── parquet_files/part-0.parquet   (1.82 GB, 33,362 rows)
  ```
- **One row = one earnings call.** Columns:

| Column | Type | Notes |
|---|---|---|
| `symbol` | str | Ticker, e.g. `AAPL` |
| `company_name` | str | e.g. `Apple Inc.` |
| `company_id` | float | Capital IQ id (unused) |
| `year` | int | **Fiscal** year of the call |
| `quarter` | int | Fiscal quarter 1–4 |
| `date` | str | Call date/time `YYYY-MM-DD HH:MM:SS` |
| `content` | str | Full raw transcript (median ~54K chars) |
| `structured_content` | list | `[{speaker, text}, ...]` turns |

- `year` is the **fiscal** year (e.g. Apple's Oct 2024 call is `year=2024, quarter=4`; NVIDIA's fiscal year runs ahead of the calendar year).

### 4.3 Corpus subset (agreed)

- **Tickers:** AAPL, MSFT, NVDA, AMZN, JPM
- **Fiscal years:** 2023, 2024 (all 4 quarters) → **~40 transcripts**
- Why small: fast to index, cheap, easy to verify by hand, comfortably within free tiers.

### 4.4 Data flow (important)

```
Hugging Face ──download──▶ laptop ──(ingest.py)──▶ Azure OpenAI (embeddings) ──▶ laptop ──upsert──▶ Pinecone
```
- Nothing moves from Hugging Face to Pinecone directly. The owner's script does all the moving.
- Pinecone never receives files (PDF/TXT). It receives **records/documents**: an ID, a vector, text and metadata.
- `.txt` exports exist only so the owner can **read** transcripts and verify answers.

---

## 5. Chunking (two strategies — required by the brief)

| | `fixed_512` | `semantic` |
|---|---|---|
| How | `RecursiveCharacterTextSplitter` sized to ~512 tokens (use a token-length function, small overlap e.g. 50 tokens) | LangChain `SemanticChunker` (splits where sentence-embedding similarity drops) using the same Azure embeddings |
| Strength | Simple, fast, predictable | Each chunk stays on one topic |
| Weakness | Can cut sentences/numbers in half; can mix topics | Uneven sizes; extra embedding calls to decide splits |

**Why two strategies:** the brief requires a measured comparison. Earnings calls mix dense prepared remarks (fixed often fine) with short analyst Q&A turns (semantic often helps), so it's a meaningful test.

**Optional third strategy (stretch, only if time):** `speaker_turn` — one chunk per `structured_content` turn, splitting long turns. Natural boundaries with no extra model calls.

**Key consequence:** the two strategies cut at different points, so `chunk_017` in `fixed_512` and `chunk_017` in `semantic` contain **different text**. Never score by chunk ID (Section 8).

---

## 6. Pinecone design (agreed: Option C — Pinecone document index, hybrid)

### 6.1 Options considered and why C

| Option | Description | Decision |
|---|---|---|
| A | Legacy vector index via LangChain `PineconeVectorStore`, dense only | Meets brief but misses exact-term questions |
| B | Dense in Pinecone + **local in-memory BM25** (LangChain `BM25Retriever` + `EnsembleRetriever`) | Simplest LangChain path, but two stores to keep in sync |
| **C** | **Pinecone document index**: BM25 full-text field + dense vector field in **one index** | **Chosen.** Everything in Pinecone, no sync problem, free on Starter, modern Pinecone design |

**Why hybrid at all:** financial questions often hinge on exact tokens ("FDIC special assessment", "Q4 FY24", "constant currency", tickers, executive names). Dense search can miss these; BM25 catches them. Dense catches paraphrases BM25 misses.

**Trade-off accepted:** LangChain's Pinecone integration does not (as far as we know) support document indexes, so Pinecone read/write uses the **Pinecone Python SDK (v10+)** directly, wrapped in a **custom LangChain retriever** (Section 7.3). Everything else stays LangChain/LangGraph (~80% of code unchanged).

### 6.2 Index layout

```
Pinecone index: earnings-rag  (document index, Starter, AWS us-east-1)
├── namespace: fixed_512
└── namespace: semantic
```
- One index, one schema, one namespace per chunking strategy.
- Why namespaces: each search targets one namespace, so strategies never mix; comparison = switching `namespace=`; smaller searches = fewer read units.

### 6.3 Schema

```python
from pinecone import Pinecone, SchemaBuilder
schema = (SchemaBuilder()
    .add_string_field(name="chunk_text", full_text_search={"language": "en"})   # BM25
    .add_dense_vector_field(name="embedding", dimension=1536, metric="cosine") # dense
    .build())
pc.indexes.create(name="earnings-rag", schema=schema)
```
- Undeclared fields (`transcript_id`, `symbol`, `year`, ...) are stored as **filterable metadata** automatically.
- Schema **cannot be changed** after creation — get it right first.

### 6.4 Who embeds

- **Azure OpenAI** (via LangChain `AzureOpenAIEmbeddings`) computes the 1,536-number vectors on the laptop; Pinecone only stores them.
- Same model embeds questions at query time.
- Pinecone's integrated embedding was considered and rejected: ties us to Pinecone, and doesn't fit the LangChain embedding flow. **Do not mix** both approaches in one index.

### 6.5 ID scheme (agreed)

```
{SYMBOL}_{FISCALYEAR}_Q{QUARTER}#chunk_{NNN}      e.g.  AAPL_2024_Q4#chunk_017
```

| Rule | Why |
|---|---|
| Deterministic | Re-running ingest **overwrites** instead of duplicating (upsert = update + insert) |
| Transcript first, then chunk | Find/delete all chunks of one call by prefix |
| Zero-padded `NNN` | Sorts correctly |
| No strategy in ID | Namespace already separates strategies |
| Unique per namespace | Same ID may exist in both namespaces with different text — expected |

**Upsert caveat:** if a re-run produces fewer chunks, old extra chunks remain. With ~40 transcripts, simplest fix is to **clear the namespace and re-ingest**.

### 6.6 Document shape

```python
{
  "_id": "AAPL_2024_Q4#chunk_017",
  "chunk_text": "Revenue for the September quarter was $94.9 billion, up 6%...",  # full chunk text
  "embedding": [0.0123, -0.0456, ...],   # 1,536 floats, Azure text-embedding-3-small
  "transcript_id": "AAPL_2024_Q4",
  "symbol": "AAPL", "year": 2024, "quarter": 4,
  "date": "2024-10-31",
  "chunk_index": 17,
  "strategy": "fixed_512"
}
```

### 6.7 Write-unit hygiene

- Upsert in **batches** (writes cost 1 WU per KB, minimum 5 per request).
- Documents are indexed asynchronously — wait a few seconds before the first search after upsert.

---

## 7. Agent (LangGraph)

### 7.1 State

```python
class State(TypedDict, total=False):
    question: str
    filters: dict            # {symbol, year, quarter} from Understand
    query: str               # current search query (may be rewritten)
    candidates: list         # top 20 after retrieval (pre-rerank) — kept for eval
    reranked: list           # top 5 after rerank
    sufficient: bool
    grade_reason: str
    question_rewrite: str
    retries: int
    answer: str
    sources: list
```
Keeping both `candidates` and `reranked` lets one run give before/after-rerank metrics.

### 7.2 Nodes

| # | Node | Calls LLM? | Behaviour |
|---|---|---|---|
| 1 | Understand | **Yes** | `llm.with_structured_output(QueryFilters)` → `{symbol, year, quarter}` (any may be null). Becomes a Pinecone metadata filter. |
| 2 | Retrieve | No (embeds query) | Custom hybrid retriever, top 20, filtered. Uses `question_rewrite` if set. |
| 3 | Rerank | Reranker model (not LLM) | `bge-reranker-v2-m3`, keep top 5. Hosted (Pinecone `pc.inference.rerank`) in app; local `FlagEmbedding.FlagReranker` in eval. Switch via config. |
| 4 | Grade | **Yes** | Structured output `Grade{sufficient, reason, better_query}`; "figures must appear in the excerpts". |
| 5 | Answer | **Yes** | Answer only from excerpts, cite `[transcript_id#chunk]`. |
| — | not_found | No | Reply "Not found in the indexed transcripts." |

Routing after Grade: `sufficient → answer`; else `retries < 1 → retrieve` (increment `retries`, use rewrite); else `not_found`.

Grader sketch:
```python
class Grade(BaseModel):
    sufficient: bool = Field(description="Do the excerpts contain enough evidence to answer?")
    reason: str = Field(description="One sentence explaining the decision")
    better_query: str = Field(description="If not sufficient, a rewritten search query; else empty")
grader = llm.with_structured_output(Grade)
```

Note: `gpt-5-mini` is a reasoning model — **do not pass `temperature`**.

### 7.3 Custom hybrid retriever (Pinecone SDK wrapped as LangChain retriever)

- `mode`: `"dense" | "bm25" | "hybrid"`; `namespace`; `k=20`; optional metadata filter.
- Dense: `embeddings.embed_query(q)` → `index.documents.search(score_by=[{"type":"dense_vector","fields":["embedding"],"values":vec}], ...)`.
- BM25: `score_by=[{"type":"text","fields":["chunk_text"],"query":q}]`.
- Hybrid: run both, merge with **Reciprocal Rank Fusion** (`score += 1/(60+rank)`), return top k as LangChain `Document`s with metadata (`id`, `transcript_id`, `symbol`, `year`, `quarter`, `chunk_index`).
- One request ranks by one scoring type; client-side merge = 2 searches billed (negligible at this scale).

---

## 8. Evaluation

### 8.1 Experiment grid (8 configurations)

2 chunking strategies × {dense, hybrid} × {no rerank, rerank}.

Only the 4 reranked configs call the reranker → **use the local reranker for eval** (hosted quota = 500/month ≈ 2 full runs).

### 8.2 Metrics (never score by chunk ID)

| Metric | Definition |
|---|---|
| `hit_transcript@k` | Any of top k chunks has the expected `transcript_id` |
| `hit_answer@k` | Any of top k chunks contains the expected answer string (e.g. `"94.9"`) |
| `mrr_answer` | 1 / rank of first chunk containing the answer |
| `grader_sufficient_rate` | Share of questions where Grade said sufficient |
| `correct_refusal` | For `unanswerable` questions, agent returned not-found |
| Answer correctness (optional) | LLM-as-judge vs `expected_answer` |

Report per configuration and per question `type`. Right transcript + wrong passage usually indicates a chunking problem — call this out.

### 8.3 Test questions (`data/questions.csv`)

Expected answers are from public results and **must be verified against the transcripts** before use. Rows 4 and 6 are fiscal 2025 — outside the 2023–2024 corpus: either extend `FISCAL_YEARS` to include 2025 or relabel them `unanswerable`. Owner to decide.

```csv
id,question,ticker,fiscal_year,quarter,expected_answer,answer_match,type
1,What was NVIDIA's total revenue in Q4 fiscal 2024?,NVDA,2024,4,$22.1 billion,22.1,metric
2,What was NVIDIA's Data Center revenue in Q4 fiscal 2024?,NVDA,2024,4,$18.4 billion,18.4,metric
3,What revenue outlook did NVIDIA give for Q1 fiscal 2025?,NVDA,2024,4,About $24.0 billion,24.0,guidance
4,What was NVIDIA's Data Center revenue in Q3 fiscal 2025?,NVDA,2025,3,$30.8 billion,30.8,metric
5,How much did Azure and other cloud services grow in Microsoft's Q4 fiscal 2024?,MSFT,2024,4,29% (30% constant currency),29%,metric
6,How much did Azure grow in Microsoft's Q1 fiscal 2025?,MSFT,2025,1,33% (34% constant currency),33%,metric
7,What did Microsoft say about AI capacity constraints affecting Azure?,MSFT,2025,1,Free text: judge against transcript,,commentary
8,What was Apple's revenue in Q4 fiscal 2024?,AAPL,2024,4,$94.9 billion,94.9,metric
9,What did Apple management say about Apple Intelligence rollout timing?,AAPL,2024,4,Free text: judge against transcript,,commentary
10,What was AWS segment revenue in Q4 2023 and its growth rate?,AMZN,2023,4,$24.2 billion; +13% YoY,24.2,metric
11,What was AWS revenue in Q4 2024?,AMZN,2024,4,$28.8 billion; +19% YoY,28.8,metric
12,How did Amazon describe generative AI demand on AWS in Q4 2024?,AMZN,2024,4,Free text: judge against transcript,,commentary
13,What was JPMorgan's net income in Q4 2023?,JPM,2023,4,$9.3 billion,9.3,metric
14,How large was the FDIC special assessment JPMorgan recorded in Q4 2023?,JPM,2023,4,$2.9 billion,2.9,metric
15,What was JPMorgan's net income in Q4 2024?,JPM,2024,4,$14.0 billion,14.0,metric
16,What did JPMorgan say about net interest income expectations for 2025?,JPM,2024,4,Free text: judge against transcript,,guidance
17,Compare AWS growth in Q4 2023 vs Q4 2024.,AMZN,2023|2024,4,13% → 19%,19%,multi-hop
18,Which analyst questions on NVIDIA's Q4 FY24 call focused on supply constraints?,NVDA,2024,4,Free text: judge against transcript,,analyst-QA
19,What was Tesla's vehicle delivery count in Q4 2024?,TSLA,,,NOT IN CORPUS,,unanswerable
20,What was Apple's revenue in Q4 fiscal 2019?,AAPL,2019,4,NOT IN CORPUS,,unanswerable
```

**Scale to ~50:** `generate_questions.py` — sample random chunks, ask the LLM for a factual question + short answer string per chunk, record `source_transcript_id`; owner reviews by hand.

---

## 9. Azure OpenAI setup (owner does this manually)

1. Activate Visual Studio Azure credit at my.visualstudio.com (creates an Azure subscription).
2. Create an **Azure OpenAI** resource (or Foundry project) in **East US 2** or **Sweden Central**.
3. Open the **Quota** page; pick a chat model with non-zero quota (`gpt-5-mini`, fallback `gpt-4.1-mini`); deploy as **Global Standard**.
4. Deploy `text-embedding-3-small`.
5. Put endpoint/key/deployment names in `.env` (and Streamlit Secrets when hosting).

Pass the **deployment name**, not the model name. Use the API version shown in the portal's code sample if the default fails.

---

## 10. Build phases (execute in order)

### Phase 0 — Repo scaffold
- Create the structure in Section 11, `requirements.txt`, `.env.example`, `.gitignore`, `config.py`, `README.md`.
- **Check:** `pip install -r requirements.txt` succeeds; `python -c "import config"` works.

### Phase 1 — Explore & export data (`scripts/explore.py`)
- `hf_hub_download` the Parquet file; `pd.read_parquet(columns=..., filters=[("symbol","in",TICKERS),("year","in",FISCAL_YEARS)])` (fallback: load then filter with pandas if `filters=` fails).
- Write `data/transcripts/{SYMBOL}/{YEAR}_Q{Q}.txt` and `.json` (metadata + turns), plus `data/manifest.csv` (symbol, year, quarter, date, chars).
- **Check:** ~40 rows printed; owner can open `data/transcripts/AAPL/2024_Q4.txt`; spot-check 3 expected answers.

### Phase 2 — Smoke-test Azure (`scripts/check_azure.py`)
- One chat call, one embedding call; print embedding length (expect 1536).
- **Check:** both succeed.

### Phase 3 — Chunking (`src/chunking.py`, `scripts/chunk.py`)
- `chunk_fixed(text)` and `chunk_semantic(text)`; build IDs per Section 6.5 and metadata per 6.6.
- Save `data/chunks_fixed_512.jsonl` and `data/chunks_semantic.jsonl` (id, text, metadata).
- Print stats per strategy: chunk count, min/median/max tokens.
- **Check:** IDs unique per strategy; stats look sensible; find the chunk containing "94.9" for AAPL_2024_Q4 in each file.

### Phase 4 — Index & ingest (`scripts/create_index.py`, `scripts/ingest.py`)
- Create document index `earnings-rag` with the schema (skip if exists).
- For each strategy: read chunks JSONL, embed in batches with Azure, upsert in batches to its namespace. Flag `--reset` clears the namespace first.
- **Check:** document counts per namespace match the JSONL line counts; one BM25 search ("FDIC special assessment") and one dense search return JPM chunks.

### Phase 5 — Retriever (`src/retriever.py`)
- Custom `PineconeHybridRetriever` (Section 7.3) with `mode` and filter support.
- **Check:** for 3 sample questions print top 5 (id, transcript_id, `"answer" in text`) for each mode.

### Phase 6 — Reranker (`src/rerank.py`)
- `rerank(query, docs, top_n=5, backend="pinecone"|"local")`.
- **Check:** both backends return 5 docs; print order before/after.

### Phase 7 — Agent (`src/graph.py`)
- State, 5 nodes + not_found, conditional routing, compile; `graph.get_graph().draw_mermaid()` saved to `docs/graph.md`.
- CLI: `python -m src.graph "What was Apple's revenue in Q4 fiscal 2024?"`.
- **Check:** correct answer with citation; TSLA question returns not-found.

### Phase 8 — Evaluation (`scripts/generate_questions.py`, `scripts/eval.py`)
- Run the 8-config grid over `questions.csv`; local reranker; write `results/eval_<timestamp>.csv` (per question) and `results/summary.csv` (per config, per type).
- **Check:** summary table with 8 rows; no hosted rerank calls during eval.

### Phase 9 — Streamlit app (`app.py`)
- Chat UI; sidebar: strategy, retrieval mode, rerank on/off; show answer + expandable sources (transcript, chunk id, text).
- Secrets from `st.secrets`; `@st.cache_resource` for clients.
- **Check:** works locally (`streamlit run app.py`), then deploy to Streamlit Community Cloud from GitHub.

### Phase 10 — Report (`docs/report.md`)
- Setup, corpus, chunk stats, 8-config results table, per-type breakdown, reranking lift, failure examples, cost/limits, conclusions.

---

## 11. Repo structure

```
financial-qa-agent/
├── .env.example
├── .gitignore              # .env, .venv, __pycache__, data/*.parquet, HF cache
├── requirements.txt
├── config.py               # reads .env; tickers, years, names, k values
├── README.md
├── NOTES.md                # deviations from this plan, API differences found
├── app.py                  # Streamlit UI
├── src/
│   ├── chunking.py
│   ├── retriever.py
│   ├── rerank.py
│   ├── llm.py              # AzureChatOpenAI / AzureOpenAIEmbeddings factories
│   └── graph.py
├── scripts/
│   ├── explore.py
│   ├── check_azure.py
│   ├── chunk.py
│   ├── create_index.py
│   ├── ingest.py
│   ├── generate_questions.py
│   └── eval.py
├── data/
│   ├── manifest.csv
│   ├── questions.csv
│   ├── chunks_fixed_512.jsonl
│   ├── chunks_semantic.jsonl
│   └── transcripts/{SYMBOL}/{YEAR}_Q{Q}.txt|.json
├── results/
└── docs/
    ├── PROJECT_PLAN.md     # this file
    ├── graph.md
    └── report.md
```

### `.env.example`

```
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_API_VERSION=2024-10-21
CHAT_DEPLOYMENT=gpt-5-mini
EMBED_DEPLOYMENT=text-embedding-3-small
PINECONE_API_KEY=
PINECONE_INDEX=earnings-rag
RERANK_BACKEND=pinecone        # pinecone | local
LANGSMITH_API_KEY=             # optional
LANGSMITH_TRACING=false
```

### `requirements.txt` (starting point; pin after first working install)

```
langchain
langchain-core
langchain-openai
langchain-text-splitters
langchain-experimental
langgraph
pinecone>=10
datasets
huggingface_hub
pandas
pyarrow
tiktoken
FlagEmbedding
streamlit
python-dotenv
langsmith
```
Note: `FlagEmbedding` (local reranker, ~2.4 GB RAM estimated) is for **local eval only** — keep it out of the Streamlit deployment requirements (e.g. `requirements-eval.txt`) to stay under Streamlit's memory cap.

---

## 12. Unverified items — check before relying on them

| Item | How to check |
|---|---|
| Pinecone document-index call shapes (`SchemaBuilder`, `pc.indexes.create(schema=)`, `index.documents.upsert/search`, `score_by`, `include_fields`, `match._id`, field access on matches) | Pinecone Python SDK v10 docs; print one search result |
| Whether `langchain-pinecone` now supports document indexes | Release notes; if yes, the custom retriever may be simplified |
| Whether hosted rerank works with document-index results | Use standalone `pc.inference.rerank(model, query, documents, top_n)` — works regardless |
| Max documents per Pinecone rerank call; bge 1,024-token limit (query+doc) | Pinecone rerank docs; set truncation to END |
| `SemanticChunker` import path (`langchain_experimental.text_splitter`) | Installed version |
| Azure API version and which chat models have quota | Azure/Foundry portal Quota page and code sample |
| `pd.read_parquet(filters=...)` on this file; `structured_content` comes back as list of dicts | Run Phase 1 |
| Expected answers in `questions.csv` | Search exported transcripts |
| Estimates: ~2,500 chunks per strategy, ~42 MB storage, ~$0.006 per question, ~$0.76 per eval run, local reranker ~2.4 GB RAM, BM25/LLM timings | Measure and record in report |

---

## 13. Cost and limits summary

| Item | Cost |
|---|---|
| Pinecone Starter | $0 (storage ~2% used; ~47 full re-ingests/month of write budget; reads effectively unlimited) |
| Pinecone hosted rerank | Free, **500 requests/month** — the tight limit; use local reranker for eval |
| Streamlit Community Cloud | $0 (sleeps after ~12 h idle — open the app before the demo to wake it; public repo = public app) |
| Azure OpenAI embeddings | ~$0.04 for the whole corpus, both strategies |
| Azure OpenAI chat (3 calls/question) | ~$0.006/question; ~$0.76 per full eval run; ~$1–8 total of the $50 credit |

---

## 14. Key decisions log (why)

1. **Earnings transcripts over 10-K PDFs** — clean text, speaker turns, metadata, MIT licence; no PDF parsing risk.
2. **Small corpus (5 tickers × FY2023–24)** — fast iteration, hand-verifiable answers, free-tier friendly.
3. **Azure OpenAI instead of OpenAI** — owner has Azure credit, no OpenAI licence; only the wrapper classes change.
4. **Mini chat model** — quota available on Visual Studio subscriptions, cheap, sufficient.
5. **Embeddings by Azure, not Pinecone** — fits LangChain, model portability, trivial cost.
6. **Pinecone document index (Option C) with hybrid search** — exact financial terms need BM25; one store avoids drift; free on Starter.
7. **One index, two namespaces** — clean separation per chunking strategy, cheap searches, simple comparison.
8. **Deterministic hierarchical IDs** — idempotent re-ingest, debuggable results.
9. **Score by transcript/answer text, not chunk ID** — strategies chunk differently.
10. **LLM in Understand, Grade, Answer** — filter extraction, evidence check with one retry (corrective RAG), grounded cited answers.
11. **Hosted reranker in app, local reranker in eval** — 500/month hosted quota.
12. **Streamlit Community Cloud** — free, GitHub deploy; HF Spaces now paid, Render sleeps quickly.
13. **Model and resource names in config** — deprecations are near; swap with one line.
