from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
import httpx

from eval_harness.config import Settings
from eval_harness.observability import build_tracer
from eval_harness.runners.benchmark_runner import BenchmarkRunner
from eval_harness.runners.regression_gate import RegressionThresholds, compare_and_check_gate
from eval_harness.schemas.eval_models import BaselineReport, BenchmarkCase, BenchmarkDataset


def _report(run_id: str, recall: float, wf: float, hal: float) -> BaselineReport:
    return BaselineReport(
        run_id=run_id,
        dataset_version="1.0.0",
        total_cases=8,
        mean_recall_at_k=recall,
        mean_precision_at_k=0.3,
        mean_mrr=0.75,
        mean_citation_accuracy=1.0,
        refusal_accuracy=1.0,
        intent_accuracy=1.0,
        tool_selection_accuracy=1.0,
        workflow_success_rate=wf,
        hallucination_rate=hal,
        p50_agent_latency_ms=2000.0,
        p95_agent_latency_ms=5000.0,
        total_tokens=1000,
        cost_per_successful_task_usd=0.0,
        results=[],
    )


def test_regression_gate_passes_and_blocks_regressions() -> None:
    base = _report("base", recall=1.0, wf=0.88, hal=0.0)
    good_cand = _report("cand_good", recall=1.0, wf=0.90, hal=0.0)
    passed, failures, md = compare_and_check_gate(
        candidate=good_cand, baseline=base, thresholds=RegressionThresholds()
    )
    assert passed is True
    assert failures == []
    assert "+0.02" in md

    bad_cand = _report("cand_bad", recall=0.70, wf=0.60, hal=0.15)
    passed2, failures2, _ = compare_and_check_gate(
        candidate=bad_cand, baseline=base, thresholds=RegressionThresholds()
    )
    assert passed2 is False
    assert len(failures2) >= 3


def test_otel_runner_emits_run_and_case_spans() -> None:
    mem_exporter = InMemorySpanExporter()
    tracer, provider = build_tracer("test-eval", extra_exporter=mem_exporter)

    ds = BenchmarkDataset(
        dataset_name="otel-ds",
        version="1.0",
        cases=[
            BenchmarkCase(
                case_id="c1",
                category="external_tool",
                domain="external_api",
                query="Convert 100 USD to INR",
                ground_truth_answer="",
                expected_intent="external_tool",
                expected_sufficient_evidence=False,
                expected_tools=["external_fx"],
            )
        ],
    )
    runner = BenchmarkRunner(
        settings=Settings(judge_pace_seconds=0.0),
        rag_transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"results": []})),
        agent_transport=httpx.MockTransport(
            lambda r: httpx.Response(
                200,
                json={
                    "thread_id": "t1",
                    "status": "completed",
                    "intent": "external_tool",
                    "final_answer": "8400 INR",
                    "citations": [],
                    "trace": [{"node": "external_fx"}],
                    "cost_summary": {"total_tokens": 50, "estimated_cost_usd": 0.0},
                },
            )
        ),
        tracer=tracer,
    )

    runner.run(ds, save_reports=False)
    provider.force_flush()
    span_names = [s.name for s in mem_exporter.get_finished_spans()]
    provider.shutdown()

    assert "eval.run" in span_names
    assert "eval.case.c1" in span_names