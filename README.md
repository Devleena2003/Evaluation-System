# AI Evaluation & Observability Harness (Project 3)

Independent evaluation, regression gating, OpenTelemetry tracing, and Prometheus monitoring service for Projects 1 and 2.

## Capabilities

- **Real-World Benchmark Suite (`datasets/benchmark_v1.json`):** Evaluates retrieval, multi-step reasoning, external FX tooling, HITL governance, and unanswerable refusal cases.
- **Deterministic + Single-Call LLM Judge:** Measures `Recall@K`, `Precision@K`, `MRR`, `Citation Accuracy`, `Refusal Accuracy`, `Intent & Tool Accuracy`, `Faithfulness`, `Answer Relevance`, `Hallucination Rate`, `P50/P95 Latency`, and `Token/Cost Usage`.
- **OpenTelemetry + Arize Phoenix:** Emits `eval.run` and `eval.case.*` spans to local Phoenix (`:6006`).
- **Automated Regression Gate:** Compares candidate runs against baseline reports and minimum release thresholds (`exit 1` on regression).
- **Dashboard & Prometheus (`/metrics`):** Serves live HTML dashboard and Prometheus gauges on port `8002`.

## Quick Start

```powershell
Copy-Item .env.example .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Run unit tests
.\.venv\Scripts\python.exe -m pytest -v

# Run live benchmark against Project 1 (:8000) & Project 2 (:8001)
python -m eval_harness.runners.benchmark_runner --judge

# Check regression gate
python -m eval_harness.runners.regression_gate reports\<candidate>.json --baseline reports\<baseline>.json

# Launch Evaluation Dashboard + Prometheus /metrics on :8002
uvicorn eval_harness.dashboard:app --port 8002
```
