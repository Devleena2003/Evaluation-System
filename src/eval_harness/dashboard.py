from html import escape
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Gauge, generate_latest

from eval_harness.config import get_settings
from eval_harness.schemas.eval_models import BaselineReport


def load_reports(reports_dir: Path) -> list[BaselineReport]:
    if not reports_dir.exists():
        return []
    reports: list[BaselineReport] = []
    for file in sorted(reports_dir.glob("eval_*.json"), reverse=True):
        try:
            reports.append(BaselineReport.model_validate_json(file.read_text(encoding="utf-8")))
        except ValueError:
            continue
    return reports


def create_dashboard_app(reports_dir: Path | None = None) -> FastAPI:
    settings = get_settings()
    target_dir = reports_dir or Path(settings.reports_dir)

    app = FastAPI(
        title="AI Evaluation & Observability Dashboard",
        version="0.1.0",
    )

    @app.get("/health/live")
    def health_live() -> dict[str, str]:
        return {"status": "ok", "service": "ai-eval-observability"}

    @app.get("/api/v1/reports", response_model=list[BaselineReport])
    def list_reports() -> list[BaselineReport]:
        return load_reports(target_dir)

    @app.get("/api/v1/reports/latest", response_model=BaselineReport)
    def latest_report() -> BaselineReport:
        reports = load_reports(target_dir)
        if not reports:
            raise HTTPException(status_code=404, detail="No evaluation reports found.")
        return reports[0]

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        registry = CollectorRegistry()
        reports = load_reports(target_dir)
        if reports:
            r = reports[0]
            Gauge("eval_recall_at_k", "Mean retrieval Recall@K", registry=registry).set(
                r.mean_recall_at_k
            )
            Gauge("eval_mrr", "Mean Reciprocal Rank", registry=registry).set(r.mean_mrr)
            Gauge("eval_citation_accuracy", "Citation accuracy", registry=registry).set(
                r.mean_citation_accuracy
            )
            Gauge("eval_refusal_accuracy", "Unanswerable refusal accuracy", registry=registry).set(
                r.refusal_accuracy
            )
            Gauge("eval_workflow_success_rate", "Workflow success rate", registry=registry).set(
                r.workflow_success_rate
            )
            Gauge("eval_hallucination_rate", "Hallucination rate", registry=registry).set(
                r.hallucination_rate
            )
            Gauge("eval_p95_latency_ms", "P95 end-to-end latency ms", registry=registry).set(
                r.p95_agent_latency_ms
            )
            Gauge("eval_total_tokens", "Total tokens consumed in latest run", registry=registry).set(
                r.total_tokens
            )
        return Response(content=generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", response_class=HTMLResponse)
    def dashboard_ui() -> HTMLResponse:
        reports = load_reports(target_dir)
        if not reports:
            return HTMLResponse(
                "<h1>AI Evaluation Dashboard</h1><p>No evaluation reports found in reports/.</p>"
            )

        latest = reports[0]
        history_rows = "".join(
            f"<tr><td><code>{escape(rep.run_id)}</code></td>"
            f"<td>{rep.mean_recall_at_k:.2f}</td>"
            f"<td>{rep.mean_mrr:.2f}</td>"
            f"<td>{rep.refusal_accuracy:.2f}</td>"
            f"<td><b>{rep.workflow_success_rate:.2f}</b></td>"
            f"<td>{rep.hallucination_rate:.2f}</td>"
            f"<td>{rep.p95_agent_latency_ms} ms</td>"
            f"<td>{rep.total_tokens}</td></tr>"
            for rep in reports[:10]
        )

        case_rows = "".join(
            f"<tr><td><code>{escape(c.case_id)}</code></td>"
            f"<td>{escape(c.category)}</td>"
            f"<td class='{'pass' if c.workflow_succeeded else 'fail'}'>"
            f"{'PASS' if c.workflow_succeeded else 'FAIL'}</td>"
            f"<td>{c.retrieval_recall_at_k if c.retrieval_recall_at_k is not None else '-'}</td>"
            f"<td>{c.agent_latency_ms} ms</td>"
            f"<td>{escape(c.failure_reason or '-')}</td></tr>"
            for c in latest.results
        )

        html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>AI Evaluation Dashboard</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem; background: #0f172a; color: #e2e8f0; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 1rem; margin: 1.5rem 0; }}
    .card {{ background: #1e293b; padding: 1rem; border-radius: 8px; border: 1px solid #334155; }}
    .label {{ font-size: 0.8rem; color: #94a3b8; }}
    .val {{ font-size: 1.5rem; font-weight: 700; margin-top: 0.25rem; }}
    table {{ width: 100%; border-collapse: collapse; background: #1e293b; margin-top: 1rem; }}
    th, td {{ padding: 0.6rem 0.8rem; border-bottom: 1px solid #334155; text-align: left; font-size: 0.9rem; }}
    th {{ background: #0b1120; color: #94a3b8; }}
    .pass {{ color: #4ade80; font-weight: 700; }}
    .fail {{ color: #f87171; font-weight: 700; }}
  </style>
</head>
<body>
  <h1>Enterprise AI Evaluation Dashboard</h1>
  <p>Latest Run: <code>{escape(latest.run_id)}</code> | Dataset v{escape(latest.dataset_version)} | <a href="/metrics" style="color:#38bdf8">/metrics</a> | <a href="/api/v1/reports/latest" style="color:#38bdf8">JSON</a></p>
  <div class="cards">
    <div class="card"><div class="label">Workflow Success</div><div class="val">{latest.workflow_success_rate * 100:.1f}%</div></div>
    <div class="card"><div class="label">Recall@K</div><div class="val">{latest.mean_recall_at_k * 100:.1f}%</div></div>
    <div class="card"><div class="label">MRR</div><div class="val">{latest.mean_mrr:.2f}</div></div>
    <div class="card"><div class="label">Refusal Accuracy</div><div class="val">{latest.refusal_accuracy * 100:.1f}%</div></div>
    <div class="card"><div class="label">Hallucination Rate</div><div class="val">{latest.hallucination_rate * 100:.1f}%</div></div>
    <div class="card"><div class="label">P95 Latency</div><div class="val">{latest.p95_agent_latency_ms} ms</div></div>
  </div>
  <h2>Latest Run Per-Case Breakdown</h2>
  <table><tr><th>Case</th><th>Category</th><th>Status</th><th>Recall@K</th><th>Latency</th><th>Failure Reason</th></tr>{case_rows}</table>
  <h2>Experiment History</h2>
  <table><tr><th>Run ID</th><th>Recall</th><th>MRR</th><th>Refusal</th><th>Success</th><th>Hallucination</th><th>P95</th><th>Tokens</th></tr>{history_rows}</table>
</body>
</html>"""
        return HTMLResponse(html)

    return app


app = create_dashboard_app()