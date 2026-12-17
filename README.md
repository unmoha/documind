# DocuMind

![CI](https://github.com/unmoha/documind/actions/workflows/ci.yml/badge.svg)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi)](https://fastapi.tiangolo.com)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

DocuMind is a Python-based Retrieval-Augmented Generation (RAG) system for document question answering. It ingests PDF, plain-text, and Markdown files, indexes document embeddings locally in ChromaDB, retrieves relevant passages using top-k search and a configurable cosine similarity threshold, and generates answers with source citations through Google Gemini. The system includes a FastAPI backend, a Streamlit interface, SQLite interaction logging, and an evaluation harness.

---

## Architecture

DocuMind separates the **document Q&A pipeline** from the **evaluation workflow**:

```mermaid
flowchart LR
    subgraph RAG["Document Ingestion & Question-Answering Flow"]
        D["Documents<br/>(PDF / TXT / MD)"] --> I["Ingestion & Validation<br/>(loaders.py, pipeline.py)"]
        I --> C["Recursive Chunking<br/>(chunker.py)"]
        C --> E["Local Embeddings<br/>(BAAI/bge-small-en-v1.5)"]
        E --> V[("ChromaDB<br/>Persistent Store")]

        Q["User Question"] --> QE["Query Embedding"]
        QE --> R["Top-k Retrieval &<br/>Similarity Threshold Gate"]
        V --> R
        R --> G["Answer Generation &<br/>Citation Formatting<br/>(GeminiLLMClient via BaseLLMClient)"]
        G --> O["Response + Source Metadata<br/>(FastAPI / Streamlit UI)"]
        G --> L[("SQLite Audit Log<br/>(database.py)")]
    end

    subgraph EVAL["Evaluation Workflow"]
        DS["Eval Datasets<br/>(dataset.json / dataset_dev.json)"] --> H["Evaluation Harness<br/>(evals/run_eval.py,<br/>evals/threshold_sweep.py)"]
        H -->|"Retrieval (+ optional --with-llm)"| R
        H --> M["Metrics Report<br/>(Hit Rate, Keyword Recall,<br/>Refusal, Citation Rate, Latency)"]
    end
```

- **Prompting & Threshold Gating**: `Retriever` rejects queries whose best cosine similarity score falls below `DOCUMIND_SIMILARITY_THRESHOLD` (default `0.55`). When context passes the gate, `prompts.py` escapes `<` / `>` tags and instructs the LLM to answer only from the provided passages or return a fixed refusal string.
- For initial design notes and target specifications, see [docs/SPEC.md](docs/SPEC.md).

---

## Tech Stack

Verified against [pyproject.toml](pyproject.toml) and the source tree:

- **Runtime & Tooling**: Python `>=3.11` (`.python-version`: `3.11`), [uv](https://docs.astral.sh/uv/) (`uv_build`, `uv.lock`), `pytest`, `pytest-asyncio`, `ruff`
- **API & Validation**: `fastapi` (`>=0.115.0`), `uvicorn[standard]` (`>=0.30.0`), `pydantic` (`>=2.8.0`), `pydantic-settings` (`>=2.4.0`), `python-multipart` (`>=0.0.9`)
- **Document Parsing**: `pypdf` (`>=4.0.0`) for PDFs, plus UTF-8 decoding for `.txt` and `.md`/`.markdown`
- **Embeddings & Vector Store**: `sentence-transformers` (`>=3.0.0`, default `BAAI/bge-small-en-v1.5`), `chromadb` (`>=0.5.5`, persistent local collection with cosine distance)
- **LLM Generation**: `google-genai` (`>=1.0.0`) via `GeminiLLMClient` implementing `BaseLLMClient` (`src/documind/generation/llm.py`)
- **Frontend UI**: `streamlit` (`>=1.38.0`), `httpx` (`>=0.27.0`)
- **Audit Logging**: Python `sqlite3` (`SQLiteLogger` in `src/documind/logging/database.py`)
- **Containers & CI**: Multi-stage `Dockerfile` (`python:3.11-slim-bookworm`), `docker-compose.yml`, GitHub Actions (`.github/workflows/ci.yml`)

---

## Repository Structure

```text
documind/
├── .env.example                     # Environment variable template (DOCUMIND_* prefix)
├── .github/workflows/ci.yml         # Ruff lint/format and pytest CI workflow
├── Dockerfile                       # Multi-stage non-root image for API and UI
├── docker-compose.yml               # Local API + Streamlit stack with persistent volumes
├── docs/
│   └── SPEC.md                      # Design specification
├── src/
│   └── documind/
│       ├── api/                     # FastAPI app, endpoints, and Pydantic schemas
│       ├── config/                  # pydantic-settings configuration (settings.py)
│       ├── ingestion/               # Loaders, chunker, BGE embedder, ChromaDB store, CLI
│       ├── retrieval/               # Cosine similarity retriever, threshold gate, CLI
│       ├── generation/              # Prompts, BaseLLMClient/GeminiLLMClient, generator, CLI
│       ├── llm/                     # Placeholder package (__init__.py)
│       └── logging/                 # SQLite interaction logger and secret scrubbing
├── ui/
│   └── app.py                       # Streamlit UI (Ask, Knowledge Base, Audit Logs tabs)
├── evals/
│   ├── run_eval.py                  # Retrieval & optional end-to-end evaluation harness
│   ├── threshold_sweep.py           # Top-k keyword coverage and unanswerable score sweep
│   ├── dataset.json                 # Default 6-question evaluation dataset
│   └── dataset_dev.json             # 13-question development dataset (9 answerable, 4 unanswerable)
├── tests/
│   ├── test_evals.py                # Unit tests for evaluation metrics and CLI
│   └── ...                          # Tests for api, cli, config, generation, ingestion, logging, retrieval, security
├── pyproject.toml                   # Dependencies, Ruff, and pytest configuration
└── uv.lock                          # Locked dependency graph
```

---

## Installation & Running

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)

### Setup

```bash
# Clone the repository
git clone https://github.com/unmoha/documind.git
cd documind

# Create .venv and install runtime + dev dependencies from uv.lock
uv sync

# Create your local environment file
cp .env.example .env
# On Windows PowerShell: Copy-Item .env.example .env
```

Edit `.env` and set `DOCUMIND_GEMINI_API_KEY` if you plan to run answer generation (`query` endpoints, `generation.cli`, or `evals.run_eval --with-llm`). Retrieval-only evaluation and the automated test suite run without a live Gemini API key.

### Running Tests and Linting

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

### Starting the Services Locally

```bash
# Start FastAPI backend (Swagger docs at http://localhost:8000/docs)
uv run uvicorn documind.api.main:app --host 0.0.0.0 --port 8000 --reload

# Start Streamlit UI in a second terminal (UI at http://localhost:8501)
uv run streamlit run ui/app.py
```

### Running with Docker Compose

```bash
# Ensure DOCUMIND_GEMINI_API_KEY is set in .env
docker compose up --build

# Stop containers (persisted ChromaDB, SQLite, and HF cache volumes are kept)
docker compose down

# Stop containers and remove volumes
docker compose down -v
```

---

## Evaluation

The evaluation harness in `evals/run_eval.py` and `evals/threshold_sweep.py` measures retrieval behavior and optional LLM generation against a JSON dataset:

- **`evals/dataset_dev.json`** currently contains **13 questions: 9 answerable and 4 unanswerable**. All 9 answerable cases set `expected_filename` to `eval_doc.pdf`, which is not included in this repository and must be ingested beforehand for meaningful development evaluation.
- **`evals/dataset.json`** is the smaller 6-question default dataset (4 answerable, 2 unanswerable) used when `--dataset` is omitted and in `tests/test_evals.py`.

### Preparing the Local Vector Store

Evaluation results depend directly on what is currently indexed in the local ChromaDB store (`DOCUMIND_CHROMA_PERSIST_DIR`, defaulting to `./chroma_db`). Before running the development evaluation, ingest the expected evaluation PDF using the ingestion CLI:

```bash
uv run python -m documind.ingestion.cli ingest data/eval_doc.pdf

# Optional: inspect the total number of indexed chunks in ChromaDB
uv run python -m documind.ingestion.cli count
```

> **Important: Execution vs. Meaningful Results**
> - Running `evals/run_eval.py` or `evals/threshold_sweep.py` without `eval_doc.pdf` ingested can still **succeed (exit code `0`)** if ChromaDB already contains chunks (or if `run_eval.py` auto-ingests `docs/SPEC.md` and `README.md` when the store is empty), while producing **misleadingly low answerable retrieval hit-rate and keyword-recall results** (such as `0.0%`).
> - Successful command execution only confirms that the harness ran; meaningful metrics require verifying that the expected target document is present in the local ChromaDB store.

### Metrics

`evals/run_eval.py` reports:

- **Retrieval hit rate** (`retrieval_hit_rate`): Share of answerable cases where retrieval meets the similarity threshold and returns at least one chunk from `expected_filename` (when specified).
- **Keyword recall** (`keyword_recall`): Share of `expected_keywords` across answerable cases found via case-insensitive substring matching in the retrieved chunks.
- **Retrieval refusal accuracy** (`refusal_accuracy`): Share of unanswerable cases rejected at retrieval time (`has_relevant_context` is `False` because the top similarity `best_score` falls below `DOCUMIND_SIMILARITY_THRESHOLD`, currently `0.55`).
- **End-to-end refusal accuracy** (`end_to_end_refusal_accuracy`): Generation-level refusal evaluation is separate from `refusal_accuracy` and **requires `--with-llm`**. Reported only when generation is enabled, it measures the share of unanswerable cases that result in refusal either at retrieval time or from the LLM response.
- **Citation rate** (`citation_rate`): Reported **only when generation is enabled** (`--with-llm`); share of answerable cases returning non-empty context and attached citations. This measures **citation presence, not citation correctness**.
- **p50 and p95 latency** (`p50_latency_ms`, `p95_latency_ms`): Median and 95th-percentile per-query latency in milliseconds across all evaluation cases. Because `SentenceTransformerEmbedder` lazy-loads `BAAI/bge-small-en-v1.5` on the first query when the store is already populated, the first retrieval query includes embedding-model initialization; on small datasets, the reported `p95_latency_ms` can therefore reflect cold-start latency rather than normal warm retrieval latency.

> **Evaluation Caveats & Investigation Findings (`dataset_dev.json`, `--top-k 6`)**
> - **Keyword coverage does not prove semantic evidence correctness**: a retrieved chunk can contain expected keywords without actually answering the question or supporting a generated claim.
> - **Topical closeness vs. answer sufficiency**: cosine similarity (including `best_score` values in `evals/run_eval.py` and `evals/threshold_sweep.py`) measures semantic or topical closeness, not whether a passage contains sufficient evidence to answer the question.
> - **In-domain unanswerable false positives (`0.0%` retrieval refusal)**: on `evals/dataset_dev.json` with `eval_doc.pdf` indexed, retrieval achieved `100.0%` hit rate and `100.0%` keyword recall on the 9 answerable cases, but `0.0%` retrieval-level `refusal_accuracy` on the 4 unanswerable cases (`d10`–`d13`). Because those 4 queries are in-domain relative to `eval_doc.pdf`, their top chunks scored `0.6046`–`0.7194`—above the `0.55` threshold—and were classified as having relevant context.
> - **Threshold tuning cannot cleanly separate them**: raising `DOCUMIND_SIMILARITY_THRESHOLD` is not a reliable solution because answerable (`0.6075`–`0.7771`) and unanswerable (`0.6046`–`0.7194`) similarity scores overlap; raising the threshold above `0.7194` to reject all 4 unanswerable cases would also reject 5 of the 9 answerable cases. Evaluating whether the LLM still refuses when given topically close but insufficient context requires running with `--with-llm` (`end_to_end_refusal_accuracy`).
> - **Cold-start p95 latency**: when `eval_doc.pdf` is already indexed, lazy model loading occurs inside the first timed `retrieve()` call (`d1`, ~9.4–9.8 s), whereas subsequent warm queries (`d2`–`d13`) run in ~20–76 ms (`p50`: ~20–31 ms). On 13 cases, `p95_idx` selects the slowest single query (`d1`).

### Verified Commands

```bash
uv run pytest -q
uv run python -m evals.run_eval --dataset evals/dataset_dev.json
uv run python -m evals.run_eval --dataset evals/dataset_dev.json --top-k 6
uv run python -m evals.threshold_sweep --dataset evals/dataset_dev.json
```

*(Note: `evals/threshold_sweep.py` requires a non-empty ChromaDB store; `evals/run_eval.py` auto-ingests `docs/SPEC.md` and `README.md` only if the store is empty. Add `--with-llm` to `evals.run_eval` when testing end-to-end Gemini generation.)*

---

## Limitations & Roadmap

### Implemented
- Ingestion for `.pdf`, `.txt`, and `.md`/`.markdown` files with SHA-256 content-hash deduplication and stale-chunk replacement.
- Recursive character chunking (`DOCUMIND_CHUNK_SIZE=800`, `DOCUMIND_CHUNK_OVERLAP=120`) and local `BAAI/bge-small-en-v1.5` embeddings stored in persistent ChromaDB.
- Cosine-similarity top-k retrieval with configurable similarity threshold gating (`DOCUMIND_SIMILARITY_THRESHOLD=0.55`).
- Google Gemini generation via `GeminiLLMClient` (`BaseLLMClient` protocol) with exponential-backoff retries, `<passage>` tag escaping, and source metadata citations.
- FastAPI REST API (`/health`, `/api/v1/documents/*`, `/api/v1/query`, `/api/v1/logs`) with optional `X-API-Token` auth, Streamlit UI, SQLite interaction logging with secret scrubbing, and module CLIs.
- Automated unit/integration tests (`tests/`) and retrieval/optional-LLM evaluation scripts (`evals/`).

### Current Limitations
- **No semantic evidence verification**: There is no NLI, faithfulness grader, or automated check verifying that retrieved passages actually entail the answer or that inline `[n]` citations match specific claims.
- **Threshold gating cannot reject in-domain unanswerable queries reliably**: Retrieval-level refusal uses a single cosine similarity threshold (`0.55`), which cannot separate answerable from in-domain unanswerable questions when similarity scores overlap.
- **Single LLM provider implemented**: Only `GeminiLLMClient` (`src/documind/generation/llm.py`) is implemented. `groq` appears as a configuration option in `Settings` and `.env.example`, and `src/documind/llm/` is currently a placeholder package.
- **Small development dataset**: `evals/dataset_dev.json` currently contains only 13 questions (9 answerable, 4 unanswerable), and its target `eval_doc.pdf` is not bundled in the repository.
- **Dense single-turn retrieval & text PDFs only**: Scanned/image-only PDFs without an extractable text layer raise `EmptyPDFError` (no OCR), and retrieval uses single-turn dense vector similarity without BM25 hybrid search or reranking.

### Roadmap
- Expand `evals/dataset_dev.json` into a larger, more diverse benchmark with reproducible sample documents.
- Add semantic faithfulness and citation-correctness verification to both evaluation and generation outputs.
- Implement a second LLM provider (e.g., Groq) under the abstract client interface.
- Add hybrid retrieval (dense + lexical/BM25) and cross-encoder reranking.
