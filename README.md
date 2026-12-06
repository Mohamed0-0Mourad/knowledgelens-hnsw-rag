# KnowledgeLens — CSAI302 Lab 09

**KnowledgeLens** is a command-line semantic search engine and Retrieval-Augmented Generation (RAG) pipeline built in Python and NumPy for **CSAI302: Advanced Database Systems (Lab 09)**. It indexes the Markdown guides from Labs 02–08, retrieves the most relevant passages using either exact cosine search or a from-scratch Hierarchical Navigable Small World (HNSW) index, and generates short, grounded answers whose every citation resolves to a retrieved passage. When the passages do not support an answer—or when a question presupposes a false claim—the pipeline returns `INSUFFICIENT_EVIDENCE` instead of guessing.

Every core algorithm is implemented from scratch in Python and NumPy: heading-aware adaptive chunking, L2-normalized embeddings, exact $k$-NN, multi-layer HNSW construction and traversal, prompt construction, two-gate evidence filtering, and citation validation. No vector database (`FAISS`, `hnswlib`, Chroma, Qdrant) or orchestration framework (LangChain, LlamaIndex) is used; FastEmbed only executes the local ONNX embedding forward pass, and the OpenAI client only sends HTTP chat requests to Groq.

`REPORT.md` contains the full design rationale and measured results for the vector search benchmark, HNSW query trace, five-question RAG evaluation, and parameter ablations.

---

## Key Features

* **Heading-Aware Adaptive Chunking (`src/chunking.py`):** Splits Markdown files at `#`–`####` headings while tracking fenced code blocks (` ``` `), builds hierarchical section breadcrumbs, keeps short sections intact as variable-length chunks, and applies a configurable word sliding window to longer sections.
* **Lightweight Local Embeddings (`src/embeddings.py`):** Uses `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim quantized ONNX) for fast CPU inference without heavy PyTorch dependencies, alongside an offline `tfidf` backend and explicit `float32` L2 normalization.
* **From-Scratch Exact & HNSW Search (`src/exact_search.py`, `src/hnsw.py`):** Implements NumPy dot-product exact $k$-NN (with deterministic tie-breaking and degenerate-query handling) and a seeded multi-layer HNSW graph supporting greedy upper-layer descent, priority-queue layer-0 beam search, and full traversal tracing.
* **Simulated Vector DB & LLM Cache (`src/storage.py`):** Persists chunk metadata, normalized embedding matrices, and serialized HNSW graphs under a SHA-256 corpus/hyperparameter fingerprint, plus a SHA-256 response cache (`cache/llm_responses.json`) for LLM completions.
* **Two-Gate Grounded RAG & Fallback (`src/rag.py`):** Combines a cosine similarity threshold (Gate 1), lexical content-token overlap (Gate 2a), an `INSUFFICIENT_EVIDENCE` premise-check sentinel (Gate 2b), and regex `[chunk_id]` citation verification. Automatically falls back from Groq's `qwen3.8-27b` to a deterministic sentence-level extractive generator when offline or unauthenticated.

---

## Project Layout

| Path | Content |
|:---|:---|
| `config.yaml` | Central settings: paths, chunking, embedding, search, RAG gates, generator, benchmark, and ablations. |
| `.env.example` | Template for the Groq API key (copy to `.env`). |
| `requirements.txt` | Pinned package versions (retained for submission requirements and installed via `uv`). |
| `main.py` | CLI entry point: single-question mode (`-q`) or interactive loop, plus `--diagnostic` tracing. |
| `benchmark.py` | Reproducible synthetic vector benchmark comparing exact $k$-NN against HNSW (`ef=10`, `ef=50`). |
| `evaluate_rag.py` | Runs the five RAG evaluation cases, `--validate-sources` check, and $k$/chunking ablations. |
| `rag_questions.json` | Five benchmark questions with expected source paths, keywords, and ground-truth annotations. |
| `test_search.py` | Automated `pytest` suite covering all modules (35 unit and integration tests). |
| `src/config.py` | Loads `config.yaml`, merges CLI flag overrides, and validates parameter bounds. |
| `src/chunking.py` | Discovers `*.md` files, splits by headings, applies the sliding window, and assigns deterministic IDs. |
| `src/embeddings.py` | FastEmbed (`BAAI/bge-small-en-v1.5`) and TF-IDF embedders with L2 normalization. |
| `src/exact_search.py` | Exact cosine $k$-NN with deterministic `(-score, chunk_id)` ordering. |
| `src/hnsw.py` | Simplified multi-layer HNSW index with `SearchTrace` recording. |
| `src/storage.py` | Fingerprinted on-disk vector DB cache, LLM response cache, and `build_or_load_index`. |
| `src/rag.py` | Evidence gates, prompt builder, Groq/extractive generators, citation validator, and diagnostics. |
| `data/labs/` | Course Markdown guides for Labs 02–08 (19 `.md` files). |
| `cache/`, `results/` | Generated at runtime: cached vector indexes, LLM responses, and JSON experiment outputs. |
| `REPORT.md` | Design decisions, benchmark tables, HNSW trace, RAG evaluation cases, ablations, and limitations. |

---

## Requirements & Setup

* **Python:** 3.12 (developed and tested on Python 3.12.16)
* **Package Manager:** [`uv`](https://docs.astral.sh/uv/)
* **Disk & Network:** ~0.5 GB for the virtual environment plus ~67 MB for the `BAAI/bge-small-en-v1.5` ONNX model (downloaded automatically by FastEmbed on first run into `/tmp/fastembed_cache` on Linux).
* **API Key (Optional):** A free `GROQ_API_KEY` enables generative answers via `qwen3.8-27b`. Without a key, KnowledgeLens runs completely offline using its sentence-level extractive fallback.

### 1. Create the Virtual Environment & Install Dependencies with `uv`

```bash
uv venv --python 3.12
source .venv/bin/activate            # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

*(Alternatively, you can prefix commands below with `uv run`—for example, `uv run python main.py`—without manually activating `.venv`.)*

### 2. Acquire the Course Documents (Labs 02–08)

Clone the CSAI302 course repository and copy the Markdown guides from Labs 02–08 into `data/labs/`:

```bash
git clone --depth 1 https://github.com/7ossam-amir/csai302-course /tmp/csai302-course
mkdir -p data/labs
cp -r /tmp/csai302-course/labs/lab0[2-8] data/labs/
```

`data/labs/` will contain `lab02` through `lab08` (19 Markdown files). Any folder can be targeted with `--docs-dir <folder>` or `paths.docs_dir` in `config.yaml`; only `*.md` files are indexed.

### 3. Configure Groq API Credentials (Optional)

```bash
cp .env.example .env
# Edit .env and set: GROQ_API_KEY=your_key_here
```

The API key is loaded exclusively from `.env` or your shell environment via the variable named in `config.yaml` (`generator.api_key_env`, default `GROQ_API_KEY`). Never store API keys inside `config.yaml` or commit `.env` to Git.

---

## Usage

### Ask a Single Question

```bash
uv run python main.py -q "How many pages does the AVG(gpa) query read in the row store compared to the column store?"
```

The first run chunks the 19 files into 231 chunks, embeds them, and builds the HNSW index (~42–44 s on CPU); subsequent runs load the cached index from `cache/` in under a second:

```text
[index] 19 Markdown file(s) -> 231 chunks | dim=384 | backend=fastembed | chunk_size=150 overlap=30 | HNSW layers=[231, 12] | loaded from cache
Question: How many pages does the AVG(gpa) query read in the row store compared to the column store?

Answer:
  | `AVG(gpa)` page reads | 1370 | 196 | [lab02_readme_c006]
  The `gpa` column alone is 4 bytes → 1023 values per page, so the aggregate reads ~7× fewer pages in the column store (OLAP). [lab02_readme_c006]
  `average_gpa_row(store, minimum)`: read tuples `(id, name, gpa)` from `store.scan()`. [lab02_practice_student_task_c004]

Sources:
  1. [lab02_readme_c006] cosine=0.852 - lab02/README.md :: Lab 2 — Buffer Pool, Row vs Column Storage, Page Encryption > Results > 2. Row vs column storage (`bench_storage.py`) [cited]
  2. [lab02_practice_student_task_c004] cosine=0.804 - lab02/practice/STUDENT_TASK.md :: Lab 2 Practice > Task 3 — Calculate Average GPA [cited]
  3. [lab02_readme_c009] cosine=0.758 - lab02/README.md :: Lab 2 — Buffer Pool, Row vs Column Storage, Page Encryption > Practice
  4. [lab02_practice_readme_c000] cosine=0.738 - lab02/practice/README.md :: Lab 2 Practice
  5. [lab06_readme_c020] cosine=0.734 - lab06/README.md :: Lab 6 — Query Optimization & Cost-Based Planning > Simplifications and limits

Time: retrieval 10.6 ms | generation 481.0 ms | generator: extractive
```

An out-of-domain question is blocked by the evidence gates before calling the generator:

```text
Question: What are the ingredients of a classic French omelette?

Answer: INSUFFICIENT_EVIDENCE: the retrieved passages do not contain any of the question's key terms, so they are not trusted as evidence for an answer.
```

### Interactive CLI Mode

Omit `-q` / `--question` to start an interactive query loop (`exit` or an empty line quits):

```bash
uv run python main.py --method hnsw --k 5
```

### Diagnostic Mode

Pass `--diagnostic` (alias `--debug`) to inspect every stage of execution—search parameters, HNSW hop trace, ranked chunks, Gate 1 and Gate 2a decisions, the complete prompt, raw generator output, citation validation, and failure attribution:

```bash
uv run python main.py -q "How many pages does the AVG(gpa) query read in the row store compared to the column store?" --diagnostic
```

### Command-Line Options

| Option | Meaning | Default (`config.yaml`) |
|:---|:---|:---|
| `-q`, `--question TEXT` | Ask one question and exit (launches interactive loop if omitted). | — |
| `--method {exact,hnsw}` | Vector retrieval algorithm. | `search.default_method` (`hnsw`) |
| `--k N` | Number of top chunks to retrieve. | `search.default_k` (`5`) |
| `--chunk-size N` | Maximum chunk window size in words. | `chunking.chunk_size` (`150`) |
| `--overlap N` | Overlap between consecutive windows in words. | `chunking.overlap` (`30`) |
| `--threshold X` | Minimum cosine similarity required for Gate 1. | `rag.min_similarity` (`0.35`) |
| `--docs-dir DIR` | Directory containing the course Markdown files. | `paths.docs_dir` (`data/labs`) |
| `--config FILE` | Path to YAML configuration file. | `config.yaml` |
| `--rebuild-index` | Ignore any cached index and rebuild from scratch. | `False` |
| `--no-cache` | Disable reading and writing both the index cache and LLM response cache. | `False` |
| `--extractive-only` | Force offline sentence-level extractive generation. | `False` |
| `--diagnostic`, `--debug` | Print full retrieval, gate, prompt, citation, and stage-diagnosis details. | `False` |

---

## How It Works

1. **Chunking (`src/chunking.py`):** Splits each `*.md` file at `#`–`####` headings while ignoring `#` comments inside fenced code blocks, recording a heading breadcrumb (`Section > Subsection`). Sections with $\le \text{chunk\_size}$ words stay intact as a single chunk; longer sections are split with a sliding window of `chunk_size` words stepping by `chunk_size - overlap`. Each chunk receives a deterministic ID (`lab02_readme_c006`) and embeds `[Breadcrumb]\n<text>` while passing raw `<text>` to the prompt.
2. **Embeddings (`src/embeddings.py`):** Embeds passages and queries using `BAAI/bge-small-en-v1.5` via FastEmbed (384 dimensions, batch size 16 to cap ONNX Runtime memory) and L2-normalizes every vector in `float32` so cosine similarity equals the dot product. Near-zero vectors (`norm < 1e-12`) map to zeros without division-by-zero errors.
3. **Vector Search (`src/exact_search.py`, `src/hnsw.py`):** `exact_knn` computes a vectorized matrix-vector dot product and breaks ties deterministically via `(-score, chunk_id)`. `HNSWIndex` assigns node levels via $\lfloor -\ln(u)/\ln(M) \rfloor$ with a fixed seed, connects up to $M$ neighbors per upper layer and $2M$ at layer `0`, descends upper layers greedily, and runs a priority-queue beam search of width `ef = max(ef, k)` at layer `0`.
4. **Evidence Gates (`src/rag.py`):** Gate 1 abstains if no chunks are returned or `top_1_score < rag.min_similarity`. Gate 2a requires at least `rag.min_keyword_overlap` non-stopword query terms ($\ge 3$ chars, exact or 4-char prefix match) to appear in the retrieved chunks, stopping off-topic queries that still score moderately in embedding space.
5. **Generation & Response Cache (`src/rag.py`, `src/storage.py`):** Formats retrieved passages into numbered evidence blocks `[n] (ID: <chunk_id> | Source: <path> | Section: <section>)` and queries Groq's `qwen3.8-27b` (`temperature=0.1`, `max_tokens=300`), caching responses in `cache/llm_responses.json` by SHA-256 prompt hash. If no API key is configured or a request fails, the pipeline falls back to ranking and quoting up to 3 non-redundant sentences from the retrieved chunks.
6. **Citation Validation (`src/rag.py`):** Gate 2b maps any `INSUFFICIENT_EVIDENCE` output (including false-premise rejections) to a clean abstention. `validate_citations` strips any `[bracketed_id]` not present in the retrieved top-$k$ set and rejects any non-abstained answer left with zero valid citations.

---

## Configuration (`config.yaml`)

| Key | Default | Meaning |
|:---|:---|:---|
| `paths.docs_dir` | `data/labs` | Directory containing the course Markdown files. |
| `paths.cache_dir` | `cache` | Directory for fingerprinted vector indexes and `llm_responses.json`. |
| `paths.questions_file` | `rag_questions.json` | Evaluation dataset for `evaluate_rag.py`. |
| `paths.results_dir` | `results` | Directory for JSON benchmark and evaluation artifacts. |
| `chunking.chunk_size`, `chunking.overlap` | `150`, `30` | Sliding-window size and overlap in words. |
| `embedding.backend` | `fastembed` | `fastembed` or `tfidf`. |
| `embedding.model_name` | `BAAI/bge-small-en-v1.5` | Pretrained FastEmbed ONNX model. |
| `search.default_method` | `hnsw` | `hnsw` or `exact`. |
| `search.default_k` | `5` | Number of passages retrieved per query. |
| `search.hnsw_m`, `search.hnsw_ef` | `16`, `50` | Max neighbors per upper layer ($2M$ at layer 0) and query beam width. |
| `search.seed` | `42` | Random seed for reproducible HNSW level assignment. |
| `rag.min_similarity` | `0.35` | Gate 1 minimum top-1 cosine similarity threshold. |
| `rag.min_keyword_overlap` | `1` | Gate 2a minimum matching query content words in retrieved chunks. |
| `generator.mode` | `auto` | `auto` (Groq API with extractive fallback) or `extractive`. |
| `generator.base_url`, `generator.model` | Groq endpoint, `qwen3.8-27b` | OpenAI-compatible API endpoint and model ID. |
| `generator.api_key_env` | `GROQ_API_KEY` | Environment variable holding the API key. |
| `generator.temperature`, `generator.max_tokens` | `0.1`, `300` | Generation sampling controls. |
| `generator.use_cache` | `true` | Enable SHA-256 disk caching for LLM completions. |
| `benchmark.*` | `2000` vecs, `64` dim, `20` queries, `k=10`, `M=16`, `ef=[10, 50]` | Synthetic benchmark configuration. |
| `evaluation.*` | `q1_factual`, `k=[2, 5]`, chunks `[100, 20]` vs. `[200, 40]` | RAG ablation settings. |

**Offline TF-IDF Mode:** Set `embedding.backend: tfidf` in `config.yaml` to run with zero model downloads; the fitted `TfidfVectorizer` is cached alongside the index.

---

## Experiments & Testing

### 1. Vector Search Benchmark (`benchmark.py`)

```bash
uv run python benchmark.py
```

Generates 2,000 L2-normalized 64-D vectors and 20 query vectors (`seed=42`), compares Exact $k$-NN against HNSW (`ef=10` and `ef=50`) at $k=10$, prints a full HNSW query trace, saves `results/benchmark_results.json`, and updates Section 3 of `REPORT.md`:

| Method | Mean Recall@10 | Mean Query Time (ms) | Median Query Time (ms) |
|:---|---:|---:|---:|
| Exact k-NN | 1.0000 | 0.0324 | 0.0318 |
| HNSW (ef=10) | 0.5950 | 0.4925 | 0.4782 |
| HNSW (ef=50) | 0.9550 | 1.3773 | 1.3676 |

Override scale parameters on the CLI via `--num-vectors`, `--dim`, `--num-queries`, `--ef` (repeatable), `--seed`, `--repeats`, or `--no-report`.

### 2. RAG Evaluation & Ablations (`evaluate_rag.py`)

```bash
uv run python evaluate_rag.py --validate-sources   # Verify expected_sources paths exist in data/labs
uv run python evaluate_rag.py                      # Run 5 evaluation cases + k and chunking ablations
```

Evaluates all five question categories in `rag_questions.json` (direct factual, paraphrased, multi-passage synthesis, unrelated, and false-premise misleading), compares HNSW vs. exact search on the course corpus, runs the $k \in \{2, 5\}$ and `(100, 20)` vs. `(200, 40)` chunking ablations on `q1_factual`, saves `results/rag_evaluation.json`, and updates Sections 4–6 of `REPORT.md`.

### 3. Automated Test Suite (`test_search.py`)

```bash
uv run python -m pytest test_search.py -q
```

Runs 35 tests covering exact ranking, deterministic tie-breaking, invalid `k` and zero-norm queries, HNSW construction/degree caps/traces/recall, heading-aware chunking, citation stripping, Gate 1 & Gate 2a abstentions, extractive fallback, SHA-256 response caching, and the Groq client (tested against a local mock OpenAI-compatible HTTP server).

---

## Caching

Indexes are persisted in `cache/<fingerprint>/`, keyed by a SHA-256 digest of the sorted Markdown file paths, sizes, modification times, `chunk_size`, `overlap`, embedding backend/model, `hnsw_m`, and `seed`. Modifying any lab file or indexing parameter automatically creates a clean cache entry, whereas query-time `ef` changes reuse the cached graph. Use `--rebuild-index` to force reconstruction or `--no-cache` to bypass disk caching completely.

---

## Packaging for Submission

Create `Lab09_<student_id>.zip` from the repository root while excluding `.venv/`, `.git/`, `.env`, `cache/`, test artifacts, and non-Markdown lab assets (so the archive stays compact while keeping the 19 course `.md` files and `results/` self-contained):

```bash
zip -r Lab09_<student_id>.zip . \
    -x ".venv/*" ".git/*" ".env" "cache/*" "__pycache__/*" "*/__pycache__/*" \
       ".pytest_cache/*" "*.zip" ".scratch/*" "data/labs/*"
find data/labs -name "*.md" -print | zip -g@ Lab09_<student_id>.zip
```

---

## Troubleshooting

| Symptom / Message | Cause & Resolution |
|:---|:---|
| `No Markdown documents were found in ...` | `data/labs/` is missing or empty. Run the `git clone` and `cp` commands in *Setup*, or pass `--docs-dir <path>`. |
| `Config file not found: ...` | Run commands from the project root or specify `--config <path>`. |
| First run takes ~45 seconds | The 231 chunks are being embedded and indexed on CPU; subsequent runs load from `cache/` in `< 1 s`. |
| `GROQ_API_KEY is not set` | No key found in `.env` or environment variables; KnowledgeLens falls back to extractive answers until a key is added to `.env`. |
| Valid question returns `INSUFFICIENT_EVIDENCE` | Either top-1 similarity fell below `rag.min_similarity`, no query keywords matched the retrieved passages, or the LLM rejected the premise. Run with `--diagnostic` to inspect which gate triggered. |
| `chunking.overlap must satisfy 0 <= overlap < chunk_size` | `overlap` must be strictly smaller than `chunk_size` in `config.yaml` or `--overlap`. |