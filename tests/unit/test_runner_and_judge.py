from pathlib import Path

import httpx

from eval_harness.config import Settings
from eval_harness.evaluators.llm_judge import JudgeVerdict
from eval_harness.runners.benchmark_runner import BenchmarkRunner
from eval_harness.schemas.eval_models import BenchmarkCase, BenchmarkDataset


class _StubJudge:
    def __init__(self, hallucinate: bool = False) -> None:
        self._hallucinate = hallucinate

    def evaluate(self, **kwargs) -> JudgeVerdict:
        if self._hallucinate:
            return JudgeVerdict(
                faithfulness_score=0.2,
                answer_relevance_score=0.5,
                hallucination_detected=True,
                reasoning="Answer reported wrong total not supported by citations.",
            )
        return JudgeVerdict(
            faithfulness_score=0.95,
            answer_relevance_score=0.9,
            hallucination_detected=False,
            reasoning="Grounded in citations.",
        )


def test_runner_aggregates_metrics_and_writes_reports(tmp_path: Path) -> None:
    dataset = BenchmarkDataset(
        dataset_name="test-ds",
        version="1.0",
        cases=[
            BenchmarkCase(
                case_id="c_ret",
                category="retrieval",
                domain="financial",
                query="What is IFSC?",
                expected_document="stmt.pdf",
                expected_pages=[1],
                expected_answer_keywords=["SCBL0036078"],
                ground_truth_answer="IFSC is SCBL0036078.",
                expected_intent="retrieval",
                expected_sufficient_evidence=True,
                expected_tools=["retrieve"],
            ),
            BenchmarkCase(
                case_id="c_unans",
                category="unanswerable",
                domain="adversarial",
                query="Mars tax rate?",
                ground_truth_answer="",
                expected_intent="retrieval",
                expected_sufficient_evidence=False,
                expected_tools=["retrieve"],
            ),
            BenchmarkCase(
                case_id="c_hitl",
                category="sensitive_action",
                domain="governance",
                query="Send alert",
                ground_truth_answer="",
                expected_intent="sensitive_action",
                expected_sufficient_evidence=False,
                expected_tools=["hitl_approval"],
                requires_approval=True,
            ),
        ],
    )

    rag_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            json={
                "results": [
                    {"document_name": "stmt.pdf", "page_number": 1, "chunk_id": "ch_1"}
                ]
            },
        )
    )

    def agent_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/v1/agent/approve":
            return httpx.Response(200, json={"status": "completed"})

        body = req.read().decode("utf-8")
        if "Mars" in body:
            return httpx.Response(
                200,
                json={
                    "thread_id": "t2",
                    "status": "refused",
                    "intent": "retrieval",
                    "final_answer": "The available documents do not contain sufficient relevant information.",
                    "citations": [],
                    "trace": [{"node": "planner"}, {"node": "retrieve"}, {"node": "synthesize"}],
                    "cost_summary": {"total_tokens": 80, "estimated_cost_usd": 0.0},
                },
            )
        if "Send alert" in body:
            return httpx.Response(
                200,
                json={
                    "thread_id": "t3",
                    "status": "awaiting_approval",
                    "intent": "sensitive_action",
                    "final_answer": "Paused",
                    "citations": [],
                    "trace": [{"node": "planner"}],
                    "cost_summary": {"total_tokens": 60, "estimated_cost_usd": 0.0},
                },
            )
        return httpx.Response(
            200,
            json={
                "thread_id": "t1",
                "status": "completed",
                "intent": "retrieval",
                "final_answer": "The IFSC code is SCBL0036078 [1].",
                "citations": [
                    {
                        "citation_id": "[1]",
                        "chunk_id": "ch_1",
                        "document_name": "stmt.pdf",
                        "page_number": 1,
                        "content": "IFSC: SCBL0036078",
                    }
                ],
                "trace": [{"node": "planner"}, {"node": "retrieve"}, {"node": "synthesize"}],
                "cost_summary": {"total_tokens": 200, "estimated_cost_usd": 0.0},
            },
        )

    settings = Settings(reports_dir=str(tmp_path), judge_pace_seconds=0.0)
    runner = BenchmarkRunner(
        settings=settings,
        judge=_StubJudge(hallucinate=False),
        rag_transport=rag_transport,
        agent_transport=httpx.MockTransport(agent_handler),
    )

    report = runner.run(dataset, save_reports=True)

    assert report.mean_recall_at_k == 1.0
    assert report.mean_mrr == 1.0
    assert report.refusal_accuracy == 1.0
    assert report.workflow_success_rate == 1.0
    assert report.mean_faithfulness == 0.95
    assert report.hallucination_rate == 0.0
    assert report.total_tokens == 340
    assert (tmp_path / f"{report.run_id}.json").exists()
    assert (tmp_path / f"{report.run_id}.md").exists()


def test_runner_flags_hallucination_from_judge(tmp_path: Path) -> None:
    dataset = BenchmarkDataset(
        dataset_name="hal",
        version="1.0",
        cases=[
            BenchmarkCase(
                case_id="c_hal",
                category="multi_step_reasoning",
                domain="financial",
                query="Total withdrawal?",
                expected_document="stmt.pdf",
                expected_pages=[4],
                expected_answer_keywords=["128,870.38"],
                ground_truth_answer="69,291.02",
                expected_intent="multi_step_reasoning",
                expected_tools=["retrieve", "analyze_table"],
            )
        ],
    )
    rag_t = httpx.MockTransport(
        lambda r: httpx.Response(
            200, json={"results": [{"document_name": "stmt.pdf", "page_number": 4, "chunk_id": "c1"}]}
        )
    )
    ag_t = httpx.MockTransport(
        lambda r: httpx.Response(
            200,
            json={
                "thread_id": "t1",
                "status": "completed",
                "intent": "multi_step_reasoning",
                "final_answer": "Total withdrawal is 128,870.38 [1].",
                "citations": [
                    {"citation_id": "[1]", "chunk_id": "c1", "document_name": "stmt.pdf", "page_number": 4}
                ],
                "trace": [{"node": "retrieve"}, {"node": "analyze_table"}],
                "cost_summary": {"total_tokens": 100, "estimated_cost_usd": 0.0},
            },
        )
    )
    runner = BenchmarkRunner(
        settings=Settings(reports_dir=str(tmp_path), judge_pace_seconds=0.0),
        judge=_StubJudge(hallucinate=True),
        rag_transport=rag_t,
        agent_transport=ag_t,
    )

    report = runner.run(dataset, save_reports=False)
    assert report.hallucination_rate == 1.0
    assert report.workflow_success_rate == 0.0
    assert "hallucination" in (report.results[0].failure_reason or "").lower()


def test_runner_records_timeout_instead_of_crashing(tmp_path: Path) -> None:
    dataset = BenchmarkDataset(
        dataset_name="timeout-test",
        version="1.0",
        cases=[
            BenchmarkCase(
                case_id="c_timeout",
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

    def raise_timeout(req):
        raise httpx.ReadTimeout("simulated timeout")

    runner = BenchmarkRunner(
        settings=Settings(reports_dir=str(tmp_path), judge_pace_seconds=0.0),
        rag_transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"results": []})),
        agent_transport=httpx.MockTransport(raise_timeout),
    )

    report = runner.run(dataset, save_reports=False)
    assert report.total_cases == 1
    assert report.workflow_success_rate == 0.0
    assert "ReadTimeout" in (report.results[0].failure_reason or "")