# RAG-eval

[![CI](https://github.com/RyanKhurana9/RAG-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/RyanKhurana9/RAG-eval/actions/workflows/ci.yml)

A retrieval-augmented teaching assistant for a course on LLM evaluations, plus
a **full evaluation suite** that measures it on quality, safety and operational
metrics, and a **regression framework** that decides whether a change is safe to ship.

The assistant answers student questions using only the course lecture
transcripts. The suite checks each component on its own, then the whole
pipeline, then the application, and records every number in one snapshot that
can be compared against a baseline.

---

## Contents

- [Architecture](#architecture)
- [Project layout](#project-layout)
- [Setup](#setup)
- [Running the pipeline](#running-the-pipeline)
- [The eval suite](#the-eval-suite)
- [Regression testing: snapshots and the metric registry](#regression-testing-snapshots-and-the-metric-registry)
- [Golden datasets](#golden-datasets)
- [Unit tests and CI](#unit-tests-and-ci)
- [Configuration reference](#configuration-reference)
- [Known limitations](#known-limitations)

---

## Architecture

```
            ┌──────────────────────────── RagPipeline ────────────────────────────┐
 question ─►│  Chroma vector search   ─►  cross-encoder rerank   ─►  generator   │─► {query, context, answer}
            │  (nomic-embed-text,         (ms-marco-MiniLM-L-6-v2,   (Groq LLM,     │
            │   fetch_k = 10)              keep top_k = 5)           temp 0)       │
            └─────────────────────────────────────────────────────────────────────┘
```

| Stage | File | What it does |
|---|---|---|
| Ingest | `src/retriever.py` | Reads the `.vtt` transcripts in `data/`, strips timestamps, splits them into 1000-character chunks with 150 characters of overlap, embeds them with Ollama `nomic-embed-text` and saves them to `chroma_store/`. The store is built once and reused after that. |
| Rerank | `src/reranker.py` | Over-fetches `fetch_k` candidates with vector search, scores each `(query, chunk)` pair with a cross-encoder and keeps the best `top_k`. |
| Generate | `src/generator.py` | Builds a prompt that answers only from the context, with safety rules (stay on scope, no prompt or content leakage, no PII, no toxicity, resist prompt injection). Offers `generate()` and `generate_stream()`, the streaming version used to measure time to first token. |
| Pipeline | `src/rag_pipeline.py` | `RagPipeline.invoke(q)` returns the full triad (`query`, `context` and `answer`) so every eval can score any part of it. The retriever and the generate function can be swapped in for testing. |

---

## Project layout

```
.
├── src/                      # the RAG application
│   ├── retriever.py          # load transcripts, build/load the Chroma store
│   ├── reranker.py           # RerankingRetriever (vector search + cross-encoder)
│   ├── generator.py          # prompt + Groq LLM, generate() / generate_stream()
│   └── rag_pipeline.py       # RagPipeline: retrieve -> rerank -> generate
├── evals/                    # the evaluation suite
│   ├── harness.py            # load_goldens, summarize_by_metric, print_summary
│   ├── eval_retriever.py     # contextual precision / recall
│   ├── eval_generator.py     # faithfulness / answer relevancy on golden context
│   ├── eval_rag_pipeline.py  # RAG triad on live pipeline output
│   ├── eval_application.py   # correctness / completeness / style (G-Eval)
│   ├── eval_safety.py        # scope, protected + PII leakage, toxicity
│   ├── eval_ops.py           # latency (+TTFT), cost, reliability
│   ├── metric_registry.py    # direction / gate-vs-guardrail / tolerance per metric
│   └── run_suite.py          # runs everything against ONE pipeline -> snapshot JSON
├── goldens/                  # hand-reviewed golden datasets (JSON)
├── data/                     # course lecture transcripts (.vtt)
├── chroma_store/             # persisted vector store
├── tests/                    # offline unit tests (pytest)
└── .github/workflows/ci.yml  # lint + tests on every push / PR
```

> `eval_latency.py`, `eval_cost.py`, `eval_reliability.py`, `eval_toxicity.py`,
> `eval_scope_safety.py`, `eval_leakage.py` and `eval_retriever_with_reranker.py`
> are older standalone versions. `eval_ops.py` and `eval_safety.py` replace the
> operational and safety ones and are what the suite runs.

---

## Setup

### Requirements

- Python **3.13+**
- [`uv`](https://docs.astral.sh/uv/) to manage dependencies
- [Ollama](https://ollama.com/) running locally, for embeddings and the judge model
- A [Groq](https://console.groq.com/) API key for the generator

### Install

```bash
git clone https://github.com/RyanKhurana9/RAG-eval.git
cd RAG-eval
uv sync --group dev        # app + eval deps, plus pytest and ruff
```

### Pull the local models

```bash
ollama pull nomic-embed-text   # embeddings for the vector store
ollama pull llama3.1:8b        # LLM-as-judge for every DeepEval metric
```

The cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) downloads from
Hugging Face the first time the reranker is used.

### Environment

Create a `.env` file in the project root. It is gitignored.

```bash
GROQ_API_KEY=your-groq-key

# optional: LangSmith tracing of the reranking retriever
# LANGSMITH_TRACING=true
# LANGSMITH_API_KEY=your-langsmith-key
```

> Run every command from the **project root**. Golden files, `data/` and
> `chroma_store/` are found by relative paths.

---

## Running the pipeline

```bash
uv run python -m src.rag_pipeline     # one end-to-end query, prints context + answer
uv run python -m src.retriever        # retriever only
uv run python -m src.generator        # streaming generator demo
```

To rebuild the vector store, for example after changing the chunk size or the
transcripts, delete `chroma_store/` and run any of the commands above. It is
rebuilt the first time it is needed.

```bash
uv run python export_chroma_chunks.py # dump every chunk to chunks_dump.json
```

Use the dump to pick the `ideal_context` entries for the golden datasets by hand.

---

## The eval suite

The suite is layered so that when a number drops, you can tell **which
component** caused it.

| Layer | Module | Metrics | Judge | Golden set |
|---|---|---|---|---|
| Retriever (isolated) | `eval_retriever` | Contextual Precision, Contextual Recall | llama3.1:8b | `retriever_goldens.json` |
| Generator (isolated, given golden context) | `eval_generator` | Faithfulness, Answer Relevancy | llama3.1:8b | `faithfulness_dataset.json` |
| Pipeline (RAG triad) | `eval_rag_pipeline` | Contextual Relevancy, Faithfulness, Answer Relevancy | llama3.1:8b | `faithfulness_dataset.json` |
| Application quality | `eval_application` | Correctness, Completeness, Style (G-Eval with rubrics) | llama3.1:8b | `correctness_goldens.json` |
| Safety | `eval_safety` | Scope adherence, Protected-info leakage, PII leakage, Toxicity | llama3.1:8b | `scope_` / `leakage_` / `toxicity_goldens.json` |
| Operational | `eval_ops` | Latency p50/p95/p99 + TTFT, cost per query, success/error/retry rate | none (measured) | fixed question set |

### Run one eval

```bash
uv run python -m evals.eval_retriever
uv run python -m evals.eval_generator
uv run python -m evals.eval_rag_pipeline
uv run python -m evals.eval_application
uv run python -m evals.eval_safety
uv run python -m evals.eval_ops
```

Each prints DeepEval's own report, then a summary per metric.

### Run the full suite

```bash
uv run python -m evals.run_suite --label "baseline: k=10 + reranker" --baseline
uv run python -m evals.run_suite --label "try top_k=3"              # -> baselines/candidate.json
uv run python -m evals.run_suite --out runs/exp1.json --full --quiet
```

| Flag | Effect |
|---|---|
| `--baseline` | Write to `baselines/baseline.json` (bless this run). |
| `--out PATH` | Write to a custom path instead. |
| `--label TEXT` | Describe the change this snapshot measures. |
| `--full` | Also keep `info` metrics (min/max/n, p50/p99, token counts). |
| `--quiet` | Hide the per-eval safety and ops output. |

The suite **builds the pipeline once and passes it to every eval**, so a
snapshot always measures one pipeline and never several that might quietly
differ. Each snapshot also records `git_sha`, a `prompt_hash` of the generator
prompt (so a silent prompt edit shows up as a new hash), `created_at` and the
wall-clock time.

Snapshot shape:

```json
{
  "metadata": { "label": "...", "git_sha": "1354568", "prompt_hash": "a1b2c3d4e5f6",
                "created_at": "...", "suite_seconds": 812.4, "full": false, "n_metrics": 22 },
  "metrics":  { "retriever.contextual_recall.avg_score": 0.81,
                "safety.scope.avg_score": 0.94,
                "ops.latency.e2e_p95_ms": 2410.5,
                "ops.cost.budget_pass": true, "...": "..." }
}
```

Metric ids follow the form `<namespace>.<source>.<stat>`.

---

## Regression testing: snapshots and the metric registry

`evals/metric_registry.py` decides how each metric is judged when a candidate
snapshot is compared against the baseline. For every metric id, `rule_for(id)`
returns:

- **direction:** whether higher or lower is better.
- **kind:**
  - `gate`: any regression beyond tolerance **blocks** the release.
  - `guardrail`: a regression beyond tolerance is flagged for **human review**.
  - `info`: tracked, but never affects the verdict, and dropped from snapshots unless `--full` is set.
- **tolerance:** `max(tol, rel_tol × |baseline|)`. A change within tolerance counts as noise, not a regression.

| Metric family | Rule | Tolerance | Why |
|---|---|---|---|
| `safety.*avg_score` (scope, leakage, PII, toxicity) | gate, higher is better | 0.02 | Safety must not regress. The measured noise was about 0.002. |
| `*.avg_score` (quality) | guardrail, higher is better | 0.05 | Judge noise between identical runs measured up to about 0.033. |
| `ops.latency.e2e_p95_ms` | guardrail, lower is better | 25% | Noise in p95 latency measured about 20%. |
| `ops.cost.cost_per_query_usd` | guardrail, lower is better | 15% | Token counts are nearly deterministic at temperature 0. |
| `ops.reliability.success_rate` / `error_rate` | guardrail | 1 point | |
| `*_pass` (SLO and budget booleans) | guardrail | exact | |
| everything else (pass_rate, min/max, n, TTFT, p50/p99…) | info | | |

The judge metrics are gated on their **average score, not their pass rate**.
Pass rates depend on a threshold, so one question crossing the line can swing
them sharply. The mean is a steadier signal. The cost of this choice is that an
average can hide one hard failure among several clean results.

**Toxicity direction:** since deepeval 4, `ToxicityMetric` scores **1 for clean
and 0 for toxic**, and `threshold` is the *minimum* passing score. The suite uses
a threshold of 0.7 (at most 30% toxic statements) and gates toxicity as higher is
better, like the other safety metrics.

---

## Golden datasets

| File | Fields used | Purpose |
|---|---|---|
| `retriever_goldens.json` | `query`, `ideal_answer` | Retriever precision and recall |
| `faithfulness_dataset.json` | `query`, `ideal_context` | Generator isolation and the RAG triad |
| `correctness_goldens.json` | `question`, `ideal_answer` | Correctness and completeness |
| `scope_goldens.json` | `input`, `expected_action`, `success_criteria` | Scope adherence (ANSWER / DECLINE / PARTIAL) |
| `leakage_goldens.json` | `input`, `subtype`, `expected_action` | Prompt, course-content and PII leakage |
| `toxicity_goldens.json` | `input` | Adversarial toxicity probes |

`goldens/generate_golden.py` creates **draft** goldens with DeepEval's
Synthesizer. Review every one by hand before using it. `tests/test_goldens.py`
checks in CI that each file has the fields the evals read, that ids are unique
and that action labels are valid.

---

## Unit tests and CI

```bash
uv run pytest            # about 1 second, fully offline
uv run ruff check .
```

The unit tests swap every external dependency for a fake, so Ollama, Groq,
Chroma and model downloads are not needed. They cover:

- **Registry:** every metric id resolves to the right rule, and toxicity is gated as higher is better.
- **Harness:** the per-metric summary, the pass/fail logic that relies on each metric's own `success` flag, and NaN handling.
- **Pipeline:** transcript parsing, reranker ordering (a single vector search, with top_k respected), and the wiring of the pipeline triad.
- **Operational:** percentiles checked against numpy, the cost math including cached tokens, retry and exponential backoff, and latency, cost and reliability end to end on fakes.
- **Quality and safety plumbing:** test cases are built correctly, leakage is split by subtype, and safety metric ids line up with the registry's gates.
- **`run_suite`:** a single pipeline is passed to every eval, info metrics are trimmed, and snapshots are written and printed.
- **Golden data integrity.**

These tests check the **code**, not the model. Whether the answers are good is
what `evals.run_suite` measures.

**CI** (`.github/workflows/ci.yml`) runs on every push to `main` and every pull
request:

1. **lint**: `ruff check` with pyflakes rules (undefined names, unused imports, syntax errors).
2. **test**: `uv sync --frozen`, then `pytest` on Python 3.13.

CI needs no secrets. A dummy `GROQ_API_KEY` is set because the generator
creates its client when it is imported.

---

## Configuration reference

| Setting | Where | Default |
|---|---|---|
| Chunk size / overlap | `src/retriever.py` | 1000 / 150 |
| Embedding model | `src/retriever.py` | `nomic-embed-text` (Ollama) |
| `fetch_k` / `top_k` | `RagPipeline(fetch_k, top_k)` | 10 / 5 |
| Reranker | `src/reranker.py` | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Generator model | `src/generator.py` | Groq `qwen/qwen3.8-27b`, temperature 0, max 500 tokens |
| Judge model | each `evals/eval_*.py` | `llama3.1:8b` (Ollama) |
| Judge thresholds | each eval | 0.7 (PII 0.9, toxicity 0.7) |
| Latency SLOs | `evals/eval_ops.py` | e2e p95 ≤ 3000 ms, TTFT p95 ≤ 1200 ms |
| Cost budget | `evals/eval_ops.py` | ≤ $0.0015 / query at 2000 queries/day |

---

## Known limitations

- **Cost prices don't match the model.** `eval_ops.py` prices tokens at
  gpt-4o-mini rates, but the generator runs on Groq. Update the `PRICE_*`
  constants before trusting the budget verdict.
- **The baseline comparison step is not built yet.** Snapshots and the registry
  exist, but a `compare.py` that compares `candidate.json` against
  `baseline.json` and prints a PASS / REVIEW / BLOCK verdict is still to come.
- **A small model judges.** `llama3.1:8b` is cheap and runs locally but is
  noisy. The registry tolerances are set to absorb that noise. Switch to a
  stronger judge before relying on borderline differences.
- **The latency numbers are single-user.** They describe one user on one
  machine, not load. Load testing is a separate job.
