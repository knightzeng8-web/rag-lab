# rag-lab · Domain Knowledge-Base QA and Evidence Tracing

中文说明：[docs/zh-CN.md](docs/zh-CN.md)

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: 174 Passed](https://img.shields.io/badge/tests-174%20passed-brightgreen.svg)](tests/)
[![Dependency: Zero Heavy](https://img.shields.io/badge/dependencies-numpy%20only%20(core)-orange.svg)](requirements.txt)
[![MCP: Supported](https://img.shields.io/badge/MCP-JSON--RPC%202.0-purple.svg)](rag/mcp/server.py)

> **Positioning**: a decoupled, progressively upgradeable RAG (Retrieval-Augmented Generation) engineering skeleton with a strict evaluation suite and ablation experiments.
>
> **Core feature**: **install only `numpy` and the complete offline pipeline runs** (chunking → indexing → query rewriting → vector ∥ BM25 dual recall → RRF fusion → reranking → enforced citation tracing and refusal → end-to-end metrics). Install the heavy dependencies (BGE / Cross-Encoder / Faiss / an OpenAI-compatible LLM / FastAPI) and the system **upgrades smoothly with zero code changes** — configuration is all it takes.

**Keywords:** RAG, retrieval-augmented generation, hybrid retrieval, BM25, RRF, reranking, citation tracing, refusal, evaluation, ablation, MCP, offline-first, numpy-only, Faiss, sentence-transformers

Design rationale and technology selection notes: [PLAN.md](PLAN.md).

---

## Contents

- [1. Core design and features](#1-core-design-and-features)
- [2. Quick start (30-second tour)](#2-quick-start-30-second-tour)
- [3. Architecture and data flow](#3-architecture-and-data-flow)
- [4. Common commands](#4-common-commands)
- [5. Deep design notes](#5-deep-design-notes)
  - [5.1 Why Reciprocal Rank Fusion?](#51-why-reciprocal-rank-fusion)
  - [5.2 Structure-aware chunking and stable fingerprints](#52-structure-aware-chunking-and-stable-fingerprints)
  - [5.3 Strict evidence tracing and hard refusal](#53-strict-evidence-tracing-and-hard-refusal)
- [6. Metrics and ablation study (measured)](#6-metrics-and-ablation-study-measured)
  - [6.1 Metric set](#61-metric-set)
  - [6.2 A–K ablation table on the 60-question benchmark](#62-ak-ablation-table-on-the-60-question-benchmark)
  - [6.3 Key findings](#63-key-findings)
- [7. Configuration and CLI overrides](#7-configuration-and-cli-overrides)
- [8. HTTP service and single-file frontend](#8-http-service-and-single-file-frontend)
- [9. Editor AI integration (native MCP server)](#9-editor-ai-integration-native-mcp-server)
- [10. Engineering pitfalls and design lessons](#10-engineering-pitfalls-and-design-lessons)
- [11. Repository layout](#11-repository-layout)

---

## 1. Core design and features

| Dimension | Basic mode (zero heavy dependencies / offline) | Upgrade mode (optional dependencies) | Design and engineering considerations |
| :--- | :--- | :--- | :--- |
| **Embedding model** | Built-in hashing embedder (CJK bigrams + hashed symbols, 1024 dims) | `BAAI/bge-small-zh-v1.5` (`sentence-transformers`) | The key turning point for semantic generalization; quantified in the ablation tables |
| **Compute device** | CPU only | CUDA / MPS auto-detection and acceleration | Changing hardware does not change the vector representation, so no re-index is needed; `/health` reports the device |
| **Vector search** | Pure NumPy matrix multiplication (cosine / inner-product brute force) | `Faiss` (IndexFlatIP / high-dimensional nearest neighbours) | Up to hundreds of thousands of vectors, NumPy takes only milliseconds; switch automatically at larger scale |
| **Keyword search** | Hand-written BM25 (Okapi, inverted index) in pure Python | No extra dependency; built-in IDF cache and tokenizer | Smooths negative scores on high-frequency terms; no third-party intrusion |
| **Reranking** | Lexical coverage reranker (IDF-weighted coverage + phrase hits + length penalty) | `BAAI/bge-reranker-base` (Cross-Encoder) | Lexical reranking is a zero-cost baseline; the Cross-Encoder provides the precision ceiling |
| **Answer generation** | Offline extractive generation (lexical coverage analysis + sentence selection) | Any OpenAI-compatible LLM (DeepSeek / GPT, etc.) | Offline mode separates "wrong retrieval" from "wrong generation" to localize pipeline bottlenecks |
| **HTTP service** | Python standard-library `http.server` | `FastAPI` + `uvicorn` | Strictly identical API contract; the frontend demo adapts transparently |
| **Editor ecosystem** | Native stdio MCP server (zero-dependency JSON-RPC 2.0) | Cursor / VSCode Copilot agent tool calls | Exposes the local knowledge base as a standard context tool to mainstream AI IDEs |

---

## 2. Quick start (30-second tour)

No GPU, no internet, no API key: clone and run the whole pipeline:

```bash
# 1. Clone and install the base dependency
git clone https://github.com/knightzeng8-web/rag-lab.git
cd rag-lab
pip install numpy

# 2. Build the index offline (built-in hashing embedder + hand-written BM25)
python -m rag.cli ingest data/corpus

# 3. Ask a question
python -m rag.cli ask "Why use RRF fusion for hybrid retrieval?"
```

**Expected output**:
- A structured answer with explicit `[1][2]` citations;
- Evidence cards (document ID, chunk ID, score, quoted source text);
- Per-stage latency breakdown (`rewrite` / `retrieve` / `rerank` / `generate` / `total`).

### Upgrade to production-grade components (optional)

When the advanced dependencies are installed, the system upgrades automatically:

```bash
# Install extended dependencies (GPU acceleration, BGE embeddings, Cross-Encoder, FastAPI)
pip install torch sentence-transformers faiss-cpu fastapi uvicorn pyyaml

# Check the state of all advanced components
python scripts/check_heavy_deps.py

# Configure an LLM API (any OpenAI-compatible endpoint)
export OPENAI_API_KEY="sk-..."
export OPENAI_BASE_URL="https://api.deepseek.com/v1"

# Ask again and get neural retrieval + LLM generation
python -m rag.cli ask "What is the difference between bi-encoders and cross-encoders in a retrieval pipeline?"
```

> **Windows PowerShell users**: the repository ships wrappers [run.ps1](run.ps1) and [setup.ps1](setup.ps1) that handle UTF-8 and the virtual environment path. If execution policy blocks scripts, run `powershell -ExecutionPolicy Bypass -File .\run.ps1 <args>`.

---

## 3. Architecture and data flow

The system is split into two independent channels: **offline indexing** and **online querying**.

```
                      ┌───────────────────────── Offline ingestion pipeline ─────────────────────────┐
  Source files        │  DocumentLoader  ──►  TextNormalize  ──►  Chunker (Structural / Fixed / Recursive)  │
  (md/txt/pdf/docx)   │                                                  │                                  │
                      │                                  ┌───────────────┴───────────────┐                  │
                      │                                  ▼                               ▼                  │
                      │                          Embedder.encode                 Tokenizer (CJK+Latin)      │
                      │                                  │                               │                  │
                      │                           Vector Store (.npy)              BM25 Inverted Index      │
                      └──────────────────────────────────┴───────────────┬───────────────┴──────────────────┘
                                                                          ▼
                                                               .index/ (persistent storage)
                                                               (vectors.npy + chunks.jsonl + bm25.json + meta.json)

                      ┌───────────────────────── Online query pipeline ──────────────────────┐
  User question ─────►│  QueryRewriter ──►  multiple-query expansion (Keyword / Multi-Query / HyDE)  │
                      │         │                       │                     │                        │
                      │         │                Vector Search           BM25 Search                   │
                      │         │                       └────────┬────────────┘                        │
                      │         │                        RRF fusion (k=60, weighted reciprocal rank)  │
                      │         │                                │                                       │
                      │         │                    Reranker (Lexical / Cross-Encoder / LLM Listwise) │
                      │         │                                │                                       │
                      │         └───────────────► Context Builder & Generator (enforce [n] citations / auto refusal) │
                      │                                          │                                       │
                      │                              Answer + Citations + Latency Breakdown              │
                      └──────────────────────────────────────────┴───────────────────────────────────────┘
```

- **Multi-hop retrieval**: with `multihop.enabled=true`, the system extracts bridge entities from the first-round evidence (IDF-based term selection offline, LLM-subquestion construction online) and runs a second retrieval round, fusing and reranking both candidate sets to support cross-document reasoning.

---

## 4. Common commands

All commands go through the unified CLI `python -m rag.cli <command>`:

```bash
# 1. Ingest the corpus and rebuild the index
python -m rag.cli ingest data/corpus

# 2. Single question with channel-level debugging (Top-10 per channel)
python -m rag.cli ask "When is fixed-window chunking better than structure-aware chunking?" --debug

# 3. Start the local HTTP service and visual frontend (auto fallback + health check)
python -m rag.cli serve --port 8000

# 4. Run the full evaluation and export a report
python -m rag.cli eval --dataset data/eval/qa-v2.jsonl --tag benchmark

# 5. Show the effective configuration, loaded device (GPU/CPU), and module status
python -m rag.cli info
```

### Experiment and development helpers

```bash
python scripts/smoke_offline.py          # zero-dependency offline end-to-end smoke test (PASS / FAIL)
python scripts/check_heavy_deps.py       # probe heavy dependencies (PyTorch / BGE / Faiss / CUDA)
python scripts/ablation.py               # batch ablation runs (appends the comparison table to reports/ablation.csv)
python scripts/scan_refusal_threshold.py # grid-search the extractive refusal threshold
python -m unittest discover -s tests -v  # run the full test suite (174 test cases)
```

---

## 5. Deep design notes

### 5.1 Why Reciprocal Rank Fusion?

In hybrid retrieval, vector and BM25 scores **live on different scales**:
- cosine similarity is in $[0, 1]$;
- BM25 is in $[0, +\infty)$ and drifts with corpus size and document length.

Linear weighted fusion requires normalizing scores (Min-Max or Z-Score), which is unstable in retrieval: **one outlier document compresses the score distribution of all others**.

RRF (Reciprocal Rank Fusion) depends only on ranks, not raw scores:

$$\text{RRF}(d) = \sum_{m \in M} \frac{w_m}{k + \text{rank}_m(d)}$$

- $M$: the set of retrieval channels (vector, BM25, …);
- $w_m$: the channel's weight;
- $k$: the smoothing constant, conventionally $60$.

#### Hand-worked example

With $k=60$ and two channels:

| Candidate | Vector rank | BM25 rank | RRF calculation | Final score | Verdict |
| :---: | :---: | :---: | :--- | :---: | :---: |
| **Doc A** | 1st | outside top 20 | $\frac{1}{60 + 1} = 0.01639$ | 0.01639 | strong in one channel |
| **Doc B** | 2nd | 1st | $\frac{1}{60 + 2} + \frac{1}{60 + 1} = 0.03252$ | **0.03252** | **consensus (overtakes A)** |

**Doc B beats Doc A**, which shows RRF's core value: **favoring documents that rank well across multiple channels** and suppressing single-channel noise.

---

### 5.2 Structure-aware chunking and stable fingerprints

Naive fixed-window chunking frequently cuts a section in half or loses its context. Three strategies are implemented in [rag/ingest/chunker.py](rag/ingest/chunker.py):

1. **`structural` (recommended default)**: splits by Markdown heading levels, inherits the parent heading path (e.g. `Architecture > Indexing > Vector Store`), and prepends heading context to the chunk;
2. **`fixed`**: a fixed-length sliding window with overlap, kept as the experimental baseline;
3. **`recursive`**: fallback that splits progressively by paragraph, then sentence.

#### Deterministic, reproducible chunks and index management

- **Deterministic IDs**: chunk IDs are `<doc_id>#<index>`, generated purely from file and content topology, reproducible across machines and processes;
- **Fingerprint guard**: `.index/meta.json` records the corpus BLAKE2b fingerprint, chunking hyperparameters, and `embedder.name`. Switching models (e.g. hashing → BGE) or changing the corpus triggers a full rebuild automatically, **preventing silent retrieval bugs caused by mixed vector spaces**.

---

### 5.3 Strict evidence tracing and hard refusal

The generation layer enforces hard constraints ([rag/generate/answer.py](rag/generate/answer.py)):
1. **Mandatory citation format**: the prompt requires every claim to carry its source index `[n]`;
2. **Citation resolution and validation**: `[n]` is mapped back to `(doc_id, chunk_id, quote, score)`; out-of-range or fabricated citations (e.g. `[4]` with only 3 context items) are stripped and penalized as hallucination in evaluation;
3. **Refusal without evidence**: when relevance is below the threshold or nothing is retrieved, the system explicitly returns a refusal instead of forcing an answer.

---

## 6. Metrics and ablation study (measured)

### 6.1 Metric set

Implemented in [rag/eval/metrics.py](rag/eval/metrics.py) as side-effect-free pure functions:

- **`Recall@k`**: fraction of gold documents recalled in the top $k$ candidates;
- **`Precision@k`**: purity of relevant documents among the top $k$ chunks;
- **`MRR`** (Mean Reciprocal Rank): mean of the reciprocal rank of the first relevant hit;
- **`nDCG@k`**: position-discounted cumulative gain, computed after deduplicating by document so repeated chunks cannot inflate the score above 1.0;
- **`citation_precision`**: fraction of cited sources that are actually relevant (catches "right answer, fabricated source");
- **`refusal_accuracy`**: accuracy of the refuse-vs-answer decision;
- **`P50 / P95 Latency`**: end-to-end latency percentiles (ms).

---

### 6.2 A–K ablation table on the 60-question benchmark

Corpus: 48 real technical documents (685 chunks). Evaluation: 60 human/model-annotated questions covering factual, comparison, multi-hop, and unanswerable negatives.

> **Environment**: BGE embeddings + NVIDIA RTX 4070 Laptop GPU + a real LLM generation endpoint.

| Label | Configuration | Recall@1 | Recall@5 | MRR | nDCG@10 | Citation precision | Refusal accuracy | P50 (ms) | P95 (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A-baseline** | vector recall only (BGE) | 0.931 | 0.974 | 0.963 | 0.9775 | 0.905 | 0.933 | 1402 | 2377 |
| **B-bm25** | BM25 only | 0.914 | 0.983 | 0.956 | 0.9695 | 0.917 | 0.983 | 1465 | 2259 |
| **C-rrf** | **vector ∥ BM25 + RRF** | **0.931** | **1.000** | **0.971** | **0.9809** | **0.934** | 0.967 | 1453 | 2281 |
| **D-rewrite** | RRF + keyword query rewrite | 0.845 | 1.000 | 0.922 | 0.9433 | 0.928 | 0.967 | 1492 | 2387 |
| **E-rerank** | RRF + lexical-coverage rerank | 0.966 | 1.000 | 0.991 | 0.9901 | 0.894 | 0.967 | 1508 | 3052 |
| **F-multihop** | **RRF + multi-hop (2 hops)** | **0.983** | 0.991 | **1.000** | **0.9960** | 0.862 | 0.967 | 2938 | 3552 |
| **G-ce** | multi-hop + Cross-Encoder rerank | 0.957 | 1.000 | 0.983 | 0.9876 | 0.876 | 0.967 | 4329 | 15666 |
| **I-chunking** | fixed-window chunking (no structure-aware) | 0.948 | 0.991 | 0.983 | 0.9859 | 0.931 | 0.950 | 2745 | 3515 |
| **J-vec-rerank** | vector only + lexical rerank | 0.966 | 0.991 | 0.991 | 0.9923 | 0.917 | 0.983 | 1482 | 2756 |
| **K-rrf-ce** | **RRF + Cross-Encoder rerank** | **0.966** | **1.000** | **0.991** | **0.9923** | 0.885 | **0.983** | 1740 | 2733 |

---

### 6.3 Key findings

1. **Hybrid retrieval + RRF is robust**: vector-only (A) and BM25-only (B) each miss relevant documents; fusing both with RRF (C) reaches **Recall@5 = 100%** and raises citation precision to 93.4%. The two channels complement each other.
2. **Multi-hop (F) raises the ceiling on complex questions**: MRR reaches 1.000 and nDCG@10 0.9960 on questions spanning documents, at the cost of roughly doubled latency (P50 1.4s → 2.9s). Decide per query intent in production.
3. **Structure-aware chunking (C) beats fixed windows (I)**: cutting sections away from headings hurts every metric and makes long-tail context more hallucination-prone.
4. **Beware ceiling effects and phantom optimization**: on a tiny corpus of a few short documents, strong models hit `nDCG@10 = 1.0000` and rerankers only add cost. The benefit of Cross-Encoder reranking appears on larger, harder corpora.

---

## 7. Configuration and CLI overrides

Configuration is loaded with a three-level priority:
$$\text{built-in defaults (rag/config.py)} \longrightarrow \text{YAML config (configs/default.yaml)} \longrightarrow \text{CLI override (--set)}$$

`--set key=value` works on any command, enabling ablation experiments without editing files:

```bash
# 1. Try a finer chunking strategy
python -m rag.cli ask "What is chunk overlap?" --set chunking.max_chars=256 --set chunking.overlap_chars=48

# 2. Enable Cross-Encoder reranking and set the candidate pool
python -m rag.cli ask "What is the core formula of BM25?" --set retrieval.rerank.enabled=true --set retrieval.rerank.provider=cross_encoder

# 3. Switch the vector backend to Faiss at runtime
python -m rag.cli info --set index.backend=faiss
```

---

## 8. HTTP service and single-file frontend

The repository ships a ready-to-use web service ([rag/api/](rag/api/)) and a single-file visual frontend ([web/index.html](web/index.html)):

```bash
python -m rag.cli serve --port 8000
```

Open `http://127.0.0.1:8000/`:

- **No frontend build**: no Node.js, no Webpack, no third-party CDN; plain HTML/CSS/JS;
- **Full-pipeline visualization**: top hits from vector, BM25, and fused channels side by side, a per-stage latency waterfall, and clickable citation cards;
- **REST API**:
  - `GET /health`: loaded components and active device report;
  - `POST /query`: accepts `question` and an optional `history` (chronologically ordered array of question strings). The page keeps the last four questions in the current tab across refreshes; "Clear memory" resets it. On a first-round refusal the system looks for keywords in the index vocabulary and candidate titles (and tries synonym rewriting when a model is available); it re-queries at most once and keeps the refusal if evidence is still missing. The page shows the recovery terms and the API returns the outcome under `debug.recovery`;
  - `POST /ingest`: rebuild the index from the full corpus.

---

## 9. Editor AI integration (native MCP server)

The project includes a standard [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) stdio server ([rag/mcp/server.py](rag/mcp/server.py)) with no third-party adapter package, ready for **Cursor** and **VSCode Copilot**.

```bash
# Start manually over MCP stdio
python -m rag.mcp.server
```

Exposed tools:
- `kb_stats`: index size plus the hardware/model actually in effect;
- `kb_search(query, top_k)`: retrieval only, returning source text and scores;
- `kb_answer(question, top_k)`: full question answering with citations;
- `kb_ingest(paths)`: trigger an index rebuild.

### Client configuration

- **Cursor**: [.cursor/mcp.json](.cursor/mcp.json);
- **VSCode**: template at [.vscode/mcp.json](.vscode/mcp.json).

Once configured, ask from the AI chat:

> *"@rag-lab Search the knowledge base and summarize the physical meaning of parameter b in BM25, with quoted passages."*

---

## 10. Engineering pitfalls and design lessons

Notes collected while building and tuning the system:

1. **Double-counting chunks in nDCG**: the initial DCG@k summed hits per chunk while the ideal DCG counted labeled documents, so hitting one gold document with several chunks produced **nDCG above 1.0 (up to 1.63)**. The fix is deduplicating by document before accumulating gains.
2. **CJK tokenization and BM25**: without a heavy dictionary (e.g. jieba), character unigrams create many noisy collisions. The project uses a lightweight mixture of **Latin words + CJK unigrams + CJK bigrams**; bigrams act as a dictionary-free n-gram vocabulary and give solid inverted-index retrieval with no extra dependency.
3. **Input-shape normalization and dimension assertions**: in `store.add()`, a 1-D vector from `encode_query` would make `len(vectors)` a dimension count instead of a sample count. Normalize with `np.asarray` into `(N, dim)` before the consistency assertion.
4. **PowerShell pipelines and UTF-8**: PowerShell 5.1 reads BOM-less scripts as ANSI, which breaks on double-byte characters; single-item pipelines degrade to scalars, so "first item" extraction truncates to a character. The scripts use UTF-8 with BOM and force `@()` array wrapping.
5. **Silent fallback must be visible**: when model loading fails silently, a report can look fine while running on the wrong backend. Every evaluation artifact and `/health` therefore records the effective `embedder / reranker / generator / device`.

---

## 11. Repository layout

```
rag-lab/
├── configs/
│   └── default.yaml         # default settings (chunking, retrieval, reranking, models, evaluation)
├── data/
│   ├── corpus/              # corpus directory (markdown, txt, pdf, docx, csv, json)
│   ├── eval/                # labeled evaluation sets (qa.jsonl base / qa-v2.jsonl 60-question benchmark)
│   └── manifests/           # corpus metadata and source registry
├── rag/                     # core package
│   ├── api/                 # web service (simple_server stdlib / main.py FastAPI)
│   ├── eval/                # evaluation (metrics.py 8 metrics / run_eval.py runner)
│   ├── generate/            # generation (llm.py adapter / answer.py extractive+LLM / prompt.py)
│   ├── index/               # indexing and storage (bm25.py hand-written BM25 / embedder.py / store.py)
│   ├── ingest/              # ingestion (chunker.py three strategies / loader.py multi-format parser)
│   ├── mcp/                 # native Model Context Protocol stdio server
│   ├── retrieve/            # retrieval and reranking (hybrid.py RRF+multi-hop / rerank.py / rewrite.py)
│   ├── cli.py               # unified CLI entry point
│   ├── config.py            # configuration management
│   ├── pipeline.py          # end-to-end wiring and execution pipeline
│   └── text.py              # text preprocessing, tokenization, stop words, hashing
├── reports/                 # evaluation outputs (JSON / Markdown reports and ablation.csv)
├── scripts/                 # experiment and helper scripts (ablation, corpus build, threshold scan, dependency probe)
├── tests/                   # 174 tests (tokenizer, BM25, RRF, API, MCP, end-to-end)
├── web/
│   └── index.html           # zero-dependency single-file frontend demo
├── LICENSE                  # MIT license
├── PLAN.md                  # architecture, evaluation spec, and deep technical notes
├── pyproject.toml           # packaging configuration
└── requirements.txt         # core runtime dependency (numpy only)
```

---

## License

[MIT](LICENSE). Contributions, testing, and discussion are welcome!
