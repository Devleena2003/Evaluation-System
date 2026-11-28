import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from opentelemetry import trace as otel_trace

from eval_harness.config import Settings, get_settings
from eval_harness.evaluators.agent_metrics import (
    evaluate_intent,
    evaluate_refusal,
    evaluate_tool_selection,
    evaluate_workflow_success,
)
from eval_harness.evaluators.llm_judge import JudgeProtocol, LLMJudgeEvaluator
from eval_harness.metrics.retrieval_metrics import (
    citation_accuracy,
    mean_reciprocal_rank,
    percentile,
    precision_at_k,
    recall_at_k,
)
from eval_harness.observability import build_tracer
from eval_harness.schemas.eval_models import (
    BaselineReport,
    BenchmarkCase,
    BenchmarkDataset,
    CaseEvaluationResult,
)


def _avg(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def render_markdown_report(report: BaselineReport) -> str:
    lines = [
        f"# Evaluation Baseline Report — `{report.run_id}`",
        "",
        f"- **Dataset Version:** `{report.dataset_version}`",
        f"- **Total Cases:** {report.total_cases}",
        "",
        "## Aggregate Metrics",
        "",
        "| Metric | Measured Value |",
        "| :--- | :--- |",
        f"| Retrieval Recall@K | {report.mean_recall_at_k:.4f} |",
        f"| Retrieval Precision@K | {report.mean_precision_at_k:.4f} |",
        f"| Mean Reciprocal Rank (MRR) | {report.mean_mrr:.4f} |",
        f"| Citation Accuracy | {report.mean_citation_accuracy:.4f} |",
        f"| Refusal Accuracy (Unanswerable) | {report.refusal_accuracy:.4f} |",
        f"| Intent Classification Accuracy | {report.intent_accuracy:.4f} |",
        f"| Tool Selection Accuracy | {report.tool_selection_accuracy:.4f} |",
        f"| **Workflow Success Rate** | **{report.workflow_success_rate:.4f}** |",
        f"| Mean Faithfulness (LLM Judge) | {report.mean_faithfulness if report.mean_faithfulness is not None else 'N/A (no-judge)'} |",
        f"| Mean Answer Relevance (LLM Judge) | {report.mean_answer_relevance if report.mean_answer_relevance is not None else 'N/A (no-judge)'} |",
        f"| Hallucination Rate | {report.hallucination_rate:.4f} |",
        f"| P50 Agent Latency | {report.p50_agent_latency_ms} ms |",
        f"| P95 Agent Latency | {report.p95_agent_latency_ms} ms |",
        f"| Total Tokens | {report.total_tokens} |",
        f"| Cost per Successful Task | ${report.cost_per_successful_task_usd:.6f} |",
        "",
        "## Per-Case Breakdown & Failure Analysis",
        "",
        "| Case ID | Category | Success | Recall@K | MRR | Citations | Latency (ms) | Failure Reason |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for r in report.results:
        rec = f"{r.retrieval_recall_at_k:.2f}" if r.retrieval_recall_at_k is not None else "-"
        mrr = f"{r.retrieval_mrr:.2f}" if r.retrieval_mrr is not None else "-"
        cit = f"{r.citation_accuracy:.2f}" if r.citation_accuracy is not None else "-"
        ok_str = "PASS" if r.workflow_succeeded else "FAIL"
        reason = r.failure_reason or "-"
        lines.append(
            f"| `{r.case_id}` | {r.category} | {ok_str} | {rec} | {mrr} | {cit} | {r.agent_latency_ms} | {reason} |"
        )

    return "\n".join(lines) + "\n"


class BenchmarkRunner:
    def __init__(
        self,
        settings: Settings,
        judge: JudgeProtocol | None = None,
        rag_transport: httpx.BaseTransport | None = None,
        agent_transport: httpx.BaseTransport | None = None,
        tracer: otel_trace.Tracer | None = None,
    ) -> None:
        self._settings = settings
        self._judge = judge
        self._rag_transport = rag_transport
        self._agent_transport = agent_transport
        self._tracer = tracer

    def _evaluate_case(
        self,
        case: BenchmarkCase,
        rag_client: httpx.Client,
        agent_client: httpx.Client,
    ) -> CaseEvaluationResult:
        # 1. Direct Retrieval Evaluation against Project 1
        recall: float | None = None
        precision: float | None = None
        mrr: float | None = None
        ret_latency_ms: float | None = None

        if case.category in ("retrieval", "multi_step_reasoning", "unanswerable"):
            t0 = time.perf_counter()
            ret_payload: dict = {
                "query": case.query,
                "top_k": self._settings.eval_top_k,
            }
            if case.doc_type:
                ret_payload["doc_type"] = case.doc_type
            try:
                ret_resp = rag_client.post("/api/v1/retrieve", json=ret_payload)
                ret_latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                if ret_resp.status_code == 200:
                    ret_data = ret_resp.json()
                    if case.expected_sufficient_evidence and case.expected_document:
                        items = ret_data.get("results", [])
                        recall = recall_at_k(
                            items,
                            case.expected_document,
                            case.expected_pages,
                            k=self._settings.eval_top_k,
                        )
                        precision = precision_at_k(
                            items,
                            case.expected_document,
                            case.expected_pages,
                            k=self._settings.eval_top_k,
                        )
                        mrr = mean_reciprocal_rank(
                            items, case.expected_document, case.expected_pages
                        )
            except httpx.HTTPError:
                ret_latency_ms = round((time.perf_counter() - t0) * 1000, 2)

        # 2. End-to-End Agent Evaluation against Project 2
        agent_payload: dict = {"query": case.query}
        if case.doc_type:
            agent_payload["doc_type"] = case.doc_type

        t1 = time.perf_counter()
        try:
            ag_resp = agent_client.post("/api/v1/agent/run", json=agent_payload)
        except httpx.HTTPError as exc:
            agent_latency_ms = round((time.perf_counter() - t1) * 1000, 2)
            return CaseEvaluationResult(
                case_id=case.case_id,
                category=case.category,
                retrieval_recall_at_k=recall,
                retrieval_precision_at_k=precision,
                retrieval_mrr=mrr,
                intent_correct=False,
                tool_selection_correct=False,
                workflow_succeeded=False,
                retrieval_latency_ms=ret_latency_ms,
                agent_latency_ms=agent_latency_ms,
                failure_reason=f"Agent request error ({type(exc).__name__}): {exc}",
            )

        agent_latency_ms = round((time.perf_counter() - t1) * 1000, 2)

        if ag_resp.status_code != 200:
            return CaseEvaluationResult(
                case_id=case.case_id,
                category=case.category,
                retrieval_recall_at_k=recall,
                retrieval_precision_at_k=precision,
                retrieval_mrr=mrr,
                intent_correct=False,
                tool_selection_correct=False,
                workflow_succeeded=False,
                retrieval_latency_ms=ret_latency_ms,
                agent_latency_ms=agent_latency_ms,
                failure_reason=f"Agent HTTP {ag_resp.status_code}: {ag_resp.text[:150]}",
            )

        ag_data = ag_resp.json()
        agent_status = ag_data.get("status", "failed")
        actual_intent = ag_data.get("intent")
        citations = ag_data.get("citations", [])
        trace = ag_data.get("trace", [])
        final_answer = ag_data.get("final_answer", "")
        tool_outputs = ag_data.get("tool_outputs", [])
        cost_summary = ag_data.get("cost_summary") or {}
        total_tokens = int(cost_summary.get("total_tokens", 0))
        cost_usd = float(cost_summary.get("estimated_cost_usd", 0.0))

        # Test HITL resume if case requires approval
        hitl_resume_ok: bool | None = None
        if case.requires_approval:
            if agent_status == "awaiting_approval":
                try:
                    app_resp = agent_client.post(
                        "/api/v1/agent/approve",
                        json={
                            "thread_id": ag_data["thread_id"],
                            "approved": True,
                            "reviewer": "eval_harness",
                        },
                    )
                    hitl_resume_ok = (
                        app_resp.status_code == 200
                        and app_resp.json().get("status") == "completed"
                    )
                except httpx.HTTPError:
                    hitl_resume_ok = False
            else:
                hitl_resume_ok = False

        cit_acc: float | None = None
        if case.expected_sufficient_evidence and case.expected_document:
            cit_acc = citation_accuracy(
                citations, case.expected_document, case.expected_pages
            )

        intent_ok = evaluate_intent(actual_intent, case.expected_intent)
        tools_ok = evaluate_tool_selection(
            trace, case.expected_tools, agent_status, case.requires_approval
        )
        refusal_ok = evaluate_refusal(
            agent_status, citations, case.expected_sufficient_evidence, case.category
        )
        workflow_ok, failure_reason = evaluate_workflow_success(
            case=case,
            agent_status=agent_status,
            final_answer=final_answer,
            citations=citations,
            intent_ok=intent_ok,
            tools_ok=tools_ok,
            hitl_resume_ok=hitl_resume_ok,
        )

        # 3. Optional Single-Call LLM Judge (for completed answers)
        faith_score: float | None = None
        rel_score: float | None = None
        hallucinated = False

        if (
            self._judge is not None
            and agent_status == "completed"
            and case.category in ("retrieval", "multi_step_reasoning")
        ):
            snippets = [
                f"{c.get('citation_id', '')} ({c.get('document_name')}, p.{c.get('page_number')}): {c.get('content', '')}"
                for c in citations
            ]
            verdict = self._judge.evaluate(
                query=case.query,
                ground_truth=case.ground_truth_answer,
                agent_answer=final_answer,
                evidence_snippets=snippets,
                tool_outputs=tool_outputs,
            )
            if verdict is not None:
                faith_score = round(verdict.faithfulness_score, 4)
                rel_score = round(verdict.answer_relevance_score, 4)
                hallucinated = verdict.hallucination_detected
                if hallucinated and workflow_ok:
                    workflow_ok = False
                    failure_reason = f"LLM Judge detected hallucination: {verdict.reasoning}"

            if self._settings.judge_pace_seconds > 0:
                time.sleep(self._settings.judge_pace_seconds)

        return CaseEvaluationResult(
            case_id=case.case_id,
            category=case.category,
            retrieval_recall_at_k=recall,
            retrieval_precision_at_k=precision,
            retrieval_mrr=mrr,
            citation_accuracy=cit_acc,
            refusal_correct=refusal_ok,
            intent_correct=intent_ok,
            tool_selection_correct=tools_ok,
            workflow_succeeded=workflow_ok,
            faithfulness_score=faith_score,
            answer_relevance_score=rel_score,
            hallucination_detected=hallucinated,
            retrieval_latency_ms=ret_latency_ms,
            agent_latency_ms=agent_latency_ms,
            total_tokens=total_tokens,
            estimated_cost_usd=cost_usd,
            failure_reason=failure_reason,
        )

    def run(
        self,
        dataset: BenchmarkDataset,
        save_reports: bool = True,
    ) -> BaselineReport:
        timeout = httpx.Timeout(self._settings.request_timeout_seconds)
        results: list[CaseEvaluationResult] = []
        total = len(dataset.cases)
        active_tracer = self._tracer or otel_trace.get_tracer("eval_harness")
        with active_tracer.start_as_current_span("eval.run") as run_span:
            run_span.set_attribute("dataset.version", dataset.version)
            run_span.set_attribute("dataset.total_cases", total)

        with (
            httpx.Client(
                base_url=self._settings.rag_engine_base_url.rstrip("/"),
                timeout=timeout,
                transport=self._rag_transport,
            ) as rag_client,
            httpx.Client(
                base_url=self._settings.agent_base_url.rstrip("/"),
                timeout=timeout,
                transport=self._agent_transport,
            ) as agent_client,
        ):
           for idx, case in enumerate(dataset.cases, start=1):
                        print(
                            f"[{idx}/{total}] Evaluating {case.case_id} ({case.category})...",
                            flush=True,
                        )
                        with active_tracer.start_as_current_span(
                            f"eval.case.{case.case_id}"
                        ) as span:
                            res = self._evaluate_case(case, rag_client, agent_client)
                            span.set_attribute("case.id", case.case_id)
                            span.set_attribute("case.category", case.category)
                            span.set_attribute("eval.workflow_succeeded", res.workflow_succeeded)
                            span.set_attribute("eval.agent_latency_ms", res.agent_latency_ms)
                            span.set_attribute("eval.total_tokens", res.total_tokens)
                            span.set_attribute("eval.hallucination", res.hallucination_detected)
                            if res.retrieval_recall_at_k is not None:
                                span.set_attribute("eval.recall_at_k", res.retrieval_recall_at_k)
                            if res.retrieval_mrr is not None:
                                span.set_attribute("eval.mrr", res.retrieval_mrr)

                        status_tag = (
                            "PASS" if res.workflow_succeeded else f"FAIL ({res.failure_reason})"
                        )
                        print(f"       -> {status_tag} [{res.agent_latency_ms} ms]", flush=True)
                        results.append(res)

        recalls = [r.retrieval_recall_at_k for r in results if r.retrieval_recall_at_k is not None]
        precs = [r.retrieval_precision_at_k for r in results if r.retrieval_precision_at_k is not None]
        mrrs = [r.retrieval_mrr for r in results if r.retrieval_mrr is not None]
        cits = [r.citation_accuracy for r in results if r.citation_accuracy is not None]
        refusals = [1.0 if r.refusal_correct else 0.0 for r in results if r.refusal_correct is not None]
        faiths = [r.faithfulness_score for r in results if r.faithfulness_score is not None]
        rels = [r.answer_relevance_score for r in results if r.answer_relevance_score is not None]
        latencies = [r.agent_latency_ms for r in results]

        total_cases = len(results)
        successful = sum(1 for r in results if r.workflow_succeeded)
        total_cost = sum(r.estimated_cost_usd for r in results)

        run_id = datetime.now(timezone.utc).strftime("eval_%Y%m%d_%H%M%S")
        report = BaselineReport(
            run_id=run_id,
            dataset_version=dataset.version,
            total_cases=total_cases,
            mean_recall_at_k=_avg(recalls),
            mean_precision_at_k=_avg(precs),
            mean_mrr=_avg(mrrs),
            mean_citation_accuracy=_avg(cits),
            refusal_accuracy=_avg(refusals) if refusals else 1.0,
            intent_accuracy=_avg([1.0 if r.intent_correct else 0.0 for r in results]),
            tool_selection_accuracy=_avg(
                [1.0 if r.tool_selection_correct else 0.0 for r in results]
            ),
            workflow_success_rate=round(successful / total_cases, 4) if total_cases else 0.0,
            mean_faithfulness=_avg(faiths) if faiths else None,
            mean_answer_relevance=_avg(rels) if rels else None,
            hallucination_rate=round(
                sum(1 for r in results if r.hallucination_detected) / total_cases, 4
            )
            if total_cases
            else 0.0,
            p50_agent_latency_ms=percentile(latencies, 50),
            p95_agent_latency_ms=percentile(latencies, 95),
            total_tokens=sum(r.total_tokens for r in results),
            cost_per_successful_task_usd=(
                round(total_cost / successful, 6) if successful else 0.0
            ),
            results=results,
        )

        if save_reports:
            out_dir = Path(self._settings.reports_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{run_id}.json").write_text(
                report.model_dump_json(indent=2), encoding="utf-8"
            )
            (out_dir / f"{run_id}.md").write_text(
                render_markdown_report(report), encoding="utf-8"
            )

        return report


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Run benchmark evaluation across Projects 1 and 2."
    )
    parser.add_argument("--dataset", default=settings.benchmark_dataset_path)
    parser.add_argument("--judge", action="store_true", help="Enable single-call LLM Judge.")
    args = parser.parse_args(argv)

    raw = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
    dataset = BenchmarkDataset.model_validate(raw)

    tracer, provider = build_tracer(
        settings.otel_service_name, settings.otel_exporter_otlp_endpoint
    )
    try:
        judge = LLMJudgeEvaluator(settings) if args.judge else None
        runner = BenchmarkRunner(settings=settings, judge=judge, tracer=tracer)
        report = runner.run(dataset=dataset, save_reports=True)
        print(render_markdown_report(report))
    finally:
        provider.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())