# AI Evaluation & Observability Harness (Project 3)

An independent evaluation, regression-gating, **OpenTelemetry** tracing, and **Prometheus** monitoring harness built to measure the real-world reliability, groundedness, latency, and cost of Project 1 (`enterprise-rag-engine`) and Project 2 (`enterprise-agent-orchestrator`).

Instead of relying on synthetic toy fixtures or unverified claims, this harness tests real messy enterprise documents and blocks regressions before deployment.

---

## Table of Contents

1. [Capabilities](#capabilities)
2. [Architecture](#architecture)
3. [Tool Evaluation & Stack Trade-Offs](#tool-evaluation--stack-trade-offs)
4. [Repository Structure](#repository-structure)
5. [Real-World Benchmark Dataset](#real-world-benchmark-dataset)
6. [Measured Baseline & Experiment Results](#measured-baseline--experiment-results)
7. [Quick Start](#quick-start)
8. [Dashboard, Prometheus & Arize Phoenix](#dashboard-prometheus--arize-phoenix)
9. [Regression Gate & Thresholds](#regression-gate--thresholds)
10. [Testing & Linting](#testing--linting)
11. [Known Limitations](#known-limitations)

---

## Capabilities

- **Retrieval Quality Metrics:** Computes exact `Recall@K`, `Precision@K`, `Mean Reciprocal Rank (MRR)`, and `Citation Page Accuracy` directly against Project 1 (`POST /api/v1/retrieve`).
- **Agent Reliability Metrics:** Evaluates `Intent Classification Accuracy`, `Tool Selection Accuracy`, `Refusal Accuracy` on unanswerable adversarial traps, `HITL Pause/Resume` flow, and end-to-end `Workflow Success Rate` against Project 2 (`POST /api/v1/agent/run` & `/approve`).
- **Single-Call Structured LLM Judge:** Evaluates `Faithfulness`, `Answer Relevance`, and `Hallucination Detection` in a single compact Pydantic call with configurable pacing (`JUDGE_PACE_SECONDS`) to stay within $0 free-tier API rate limits.
- **Latency & Cost Telemetry:** Tracks `P50`/`P95` end-to-end latency, total tokens, and cost per successful task.
- **OpenTelemetry + Arize Phoenix:** Emits hierarchical `eval.run` and `eval.case.*` spans with metric attributes to local Arize Phoenix (`:6006`).
- **Automated Regression Gate:** Compares candidate experiments against pinned baseline reports and minimum release thresholds (`exit code 1` on any regression).
- **Evaluation Dashboard & Prometheus `/metrics`:** Serves an interactive HTML dashboard, JSON report APIs, and Prometheus gauges on port `8002`.

---

## Architecture

```mermaid
flowchart TB
    DS["Real-World Benchmark Dataset<br/>(datasets/benchmark_v1.json)"] --> Runner["BenchmarkRunner<br/>(OTel Instrumented)"]
    Runner -->|"POST /api/v1/retrieve"| P1["Project 1 API (:8000)"]
    Runner -->|"POST /api/v1/agent/run & /approve"| P2["Project 2 API (:8001)"]
    Runner -.->|"OTLP HTTP :6006/v1/traces"| Phoenix["Arize Phoenix Container"]

    P1 --> IR["Deterministic IR Metrics<br/>(Recall@K, Precision@K, MRR)"]
    P2 --> AgentEval["Deterministic Agent Checks<br/>(Intent, Tools, Citations, Refusal)"]
    P2 --> Judge["Single-Call LLM Judge<br/>(Faithfulness, Relevance, Hallucination)"]

    IR --> Reports["reports/eval_*.json & .md"]
    AgentEval --> Reports
    Judge --> Reports

    Reports --> Gate["regression_gate.py<br/>(Exit 0 Pass / Exit 1 Fail)"]
    Reports --> Dash["Dashboard API (:8002)<br/>HTML UI + JSON + /metrics"]
    Dash --> Prom["Prometheus (:9090)"]
```

---

## Tool Evaluation & Stack Trade-Offs

Before choosing dependencies, tools were evaluated under **$0 subscription budget** and **~6 GB usable RAM** constraints:

| Evaluated Option | Purpose | Trade-Offs | Final Selection |
| :--- | :--- | :--- | :--- |
| **Ragas / DeepEval** | Automated RAG evaluation | Default to paid OpenAI judges; multi-prompt claim decomposition burns 5–10 LLM calls per question, rapidly exhausting free-tier TPM/RPM quotas. | **Custom Deterministic IR Evaluators + Single-Call Pydantic LLM Judge** |
| **Langfuse (Self-Hosted) vs. Arize Phoenix** | LLM tracing UI | Langfuse v3 requires Postgres + ClickHouse + Redis + MinIO (4–5 heavy containers). Arize Phoenix runs in one `512 MB` container and speaks native OpenTelemetry. | **OpenTelemetry SDK + Arize Phoenix (Docker)** |
| **Prometheus + FastAPI HTML Dashboard** | Metrics & reporting | Zero-framework FastAPI dashboard (`~40 MB` RAM) exposes `/metrics` for Prometheus scraping alongside an instant browser UI. | **FastAPI Dashboard + `prometheus-client`** |

---

## Repository Structure

```text
ai-eval-observability/
├── .env.example
├── .gitignore
├── Dockerfile                        # Container build for Dashboard API (:8002)
├── docker-compose.yml                # Local Arize Phoenix OTel collector (:6006)
├── pyproject.toml
├── datasets/
│   ├── README.md                     # Unbiased real-world PDF curation guide
│   ├── benchmark_v1.json             # Real-world multi-category benchmark cases
│   └── pdfs/                         # Local real-world PDFs (gitignored)
├── docs/
│   └── failure_analysis.md           # Documented baseline failures & resolutions
├── observability/
│   └── prometheus.yml                # Prometheus scrape config for :8002/metrics
├── reports/                          # Generated eval_*.json and eval_*.md runs
├── src/eval_harness/
│   ├── config.py                     # Pydantic BaseSettings
│   ├── observability.py              # OpenTelemetry TracerProvider + W3C headers
│   ├── dashboard.py                  # FastAPI UI, JSON APIs & Prometheus /metrics
│   ├── schemas/
│   │   └── eval_models.py            # Benchmark & BaselineReport schemas
│   ├── metrics/
│   │   └── retrieval_metrics.py      # Recall@K, Precision@K, MRR, Citation, P50/P95
│   ├── evaluators/
│   │   ├── agent_metrics.py          # Intent, tool selection, refusal, workflow checks
│   │   └── llm_judge.py              # Single-call structured LLM Judge
│   └── runners/
│       ├── benchmark_runner.py       # Live HTTP runner & report writer
│       └── regression_gate.py        # Baseline diffing & CI release gate
└── tests/
    └── unit/                         # Deterministic IR, runner, OTel, gate, dashboard tests
```

---

## Real-World Benchmark Dataset

`datasets/benchmark_v1.json` avoids synthetic dummy fixtures and evaluates **8 real-world cases** across five categories:
- **`retrieval` (`fin_real_02`, `fin_real_04`):** Exact identifier/balance lookups with pinned page citations.
- **`multi_step_reasoning` (`fin_real_01`, `fin_real_03`):** Date-filtered transaction counts and multi-page statement `TOTAL` extraction.
- **`external_tool` (`fx_real_01`):** Live currency conversion via Frankfurter FX API without unnecessary PDF retrieval.
- **`sensitive_action` (`hitl_real_01`):** Verifies LangGraph `interrupt()` pause and `/api/v1/agent/approve` resume flow.
- **`unanswerable` (`unans_real_01`, `unans_real_02`):** Adversarial out-of-corpus queries verifying `status="refused"` with `0` citations.

See `datasets/README.md` for instructions on adding additional real-world Regulation, Insurance, and Technical documentation PDFs.

---

## Measured Baseline & Experiment Results

All metrics below were measured live against Project 1 (`:8000`) and Project 2 (`:8001`) using real financial PDFs and Groq free-tier models:

| Metric | Baseline v1 (`eval_20261127_125354`) | Experiment v4 (`eval_20261128_145930`) | Delta |
| :--- | :--- | :--- | :--- |
| **Retrieval Recall@K** | `1.0000` | **`1.0000`** | `0.0000` |
| **Retrieval Precision@K** | `0.3000` | **`0.3250`** | `+0.0250` |
| **Mean Reciprocal Rank (MRR)** | `0.7500` | **`0.7500`** | `0.0000` |
| **Citation Accuracy** | `1.0000` | **`1.0000`** | `0.0000` |
| **Refusal Accuracy (Unanswerable)** | `0.0000` | **`1.0000`** | **`+1.0000`** |
| **Intent & Tool Accuracy** | `0.8750` | **`1.0000`** | **`+0.1250`** |
| **Workflow Success Rate** | `0.5000` | **`1.0000`** | **`+0.5000`** |
| **Mean Faithfulness (Judge)** | `1.0000` | **`1.0000`** | `0.0000` |
| **Mean Answer Relevance (Judge)** | `0.8333` | **`1.0000`** | **`+0.1667`** |
| **Hallucination Rate** | `0.1250` | **`0.0000`** | **`-0.1250`** |
| **P50 Agent Latency** | `9,660.30 ms` | `11,556.47 ms` | `+1,896.17 ms` |
| **P95 Agent Latency** | `26,978.71 ms` | `34,596.53 ms` | `+7,617.82 ms` *(Flagged by 30s Gate)* |

### Key Root Causes Diagnosed & Resolved
1. **Groq Per-Model TPM Rate Limit (`429`):** Assigned separate models (`openai/gpt-oss-20b` for Agent, `openai/gpt-oss-120b` for Judge) with `JUDGE_PACE_SECONDS=4.0`, dropping `Hallucination Rate` from `0.125` to `0.000`.
2. **HITL Approved Status Bug:** Fixed `service.py` to check `approval_status` before `needs_retrieval` so approved sensitive actions return `status="completed"` instead of `"refused"`.
3. **Unanswerable Thresholding:** Enforced `MIN_VECTOR_SCORE=0.64` cleanly in Project 1 (removing stale port `:8000` processes), lifting `Refusal Accuracy` from `0.00` to `1.00`.
4. **Packed-Table `TOTAL` Prioritization:** Updated synthesizer rules to prefer explicit document `TOTAL` rows over partial packed-cell sums (`fin_real_03` fixed).

---

## Quick Start

### 1. Configure Environment
```powershell
Copy-Item .env.example .env
# Set your free LLM_API_KEY and LLM_MODEL (e.g., openai/gpt-oss-120b)
```

### 2. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 3. Run Live Benchmark (Requires Project 1 on `:8000` and Project 2 on `:8001`)
```powershell
# Fast deterministic evaluation (no LLM Judge tokens)
.\.venv\Scripts\python.exe -m eval_harness.runners.benchmark_runner

# Full evaluation including single-call LLM Judge
.\.venv\Scripts\python.exe -m eval_harness.runners.benchmark_runner --judge
```

---

## Dashboard, Prometheus & Arize Phoenix

### Start the Evaluation Dashboard & Prometheus `/metrics` (`:8002`)
```powershell
.\.venv\Scripts\python.exe -m uvicorn eval_harness.dashboard:app --port 8002
```
- **HTML Dashboard:** `http://127.0.0.1:8002/`
- **Latest JSON Report:** `http://127.0.0.1:8002/api/v1/reports/latest`
- **All Reports JSON:** `http://127.0.0.1:8002/api/v1/reports`
- **Prometheus Metrics:** `http://127.0.0.1:8002/metrics`

### Optional: Start Local Arize Phoenix Trace UI (`:6006`)
```powershell
docker compose up -d phoenix
```
Set `OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:6006/v1/traces` in `.env`, re-run `benchmark_runner`, and view spans at **http://127.0.0.1:6006**.

---

## Regression Gate & Thresholds

Compare a candidate run against a pinned baseline and enforce release gates:

```powershell
.\.venv\Scripts\python.exe -m eval_harness.runners.regression_gate `
  reports\<candidate>.json `
  --baseline reports\eval_20261127_125354.json
```

Default release gates (`RegressionThresholds`):
- `min_recall_at_k >= 0.80`
- `min_citation_accuracy >= 0.85`
- `min_refusal_accuracy >= 0.80`
- `min_workflow_success_rate >= 0.75`
- `max_hallucination_rate <= 0.05`
- `max_p95_latency_ms <= 30000.0` *(Note: `eval_20261128_145930` passed all quality gates at `100%` and failed only on `P95 Latency = 34,596 ms > 30,000 ms`, driving latency optimization in Project 4.)*
- `max_allowed_drop <= 0.05` vs. baseline

---

## Testing & Linting

All unit tests use `httpx.MockTransport`, `InMemorySpanExporter`, and stub judges—no running services or API keys required:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m ruff check src tests
```

---

## Known Limitations

- **Benchmark Size:** Currently 8 curated real-world cases; expanding to 30–50 cases across additional Regulation, Insurance, and Technical PDFs will tighten statistical confidence.
- **Single-Judge Bias:** Using a single free-tier LLM Judge can miss nuanced domain errors on complex tables unless paired with deterministic keyword/numeric ground-truth checks.
- **P95 Latency Under Free-Tier Quotas:** Reasoning-heavy models (`gpt-oss-20b` / `120b`) plus free-tier rate-limit pacing push P95 latency above `30s`.
