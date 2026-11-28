from pathlib import Path

from fastapi.testclient import TestClient

from eval_harness.dashboard import create_dashboard_app
from eval_harness.schemas.eval_models import BaselineReport


def test_dashboard_html_json_and_prometheus_metrics(tmp_path: Path) -> None:
    sample = BaselineReport(
        run_id="eval_20261127_120000",
        dataset_version="1.0.0",
        total_cases=2,
        mean_recall_at_k=1.0,
        mean_precision_at_k=0.5,
        mean_mrr=0.75,
        mean_citation_accuracy=1.0,
        refusal_accuracy=1.0,
        intent_accuracy=1.0,
        tool_selection_accuracy=1.0,
        workflow_success_rate=0.875,
        hallucination_rate=0.0,
        p50_agent_latency_ms=1200.0,
        p95_agent_latency_ms=3400.0,
        total_tokens=900,
        cost_per_successful_task_usd=0.0,
        results=[],
    )
    (tmp_path / "eval_20261127_120000.json").write_text(
        sample.model_dump_json(), encoding="utf-8"
    )

    client = TestClient(create_dashboard_app(reports_dir=tmp_path))

    html_res = client.get("/")
    assert html_res.status_code == 200
    assert "87.5%" in html_res.text

    json_res = client.get("/api/v1/reports/latest")
    assert json_res.status_code == 200
    assert json_res.json()["run_id"] == "eval_20261127_120000"

    prom_res = client.get("/metrics")
    assert prom_res.status_code == 200
    assert "eval_workflow_success_rate 0.875" in prom_res.text