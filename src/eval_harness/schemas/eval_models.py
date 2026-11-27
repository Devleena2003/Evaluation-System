from typing import Literal
from pydantic import BaseModel, Field


TaskCategory = Literal[
    "retrieval",
    "multi_step_reasoning",
    "external_tool",
    "sensitive_action",
    "unanswerable",
]


class BenchmarkCase(BaseModel):
    case_id: str
    category: TaskCategory
    domain: str
    query: str
    doc_type: str | None = None
    expected_document: str | None = None
    expected_pages: list[int] = Field(default_factory=list)
    expected_answer_keywords: list[str] = Field(default_factory=list)
    ground_truth_answer: str
    expected_intent: str
    expected_sufficient_evidence: bool = True
    expected_tools: list[str] = Field(default_factory=list)
    requires_approval: bool = False


class BenchmarkDataset(BaseModel):
    dataset_name: str
    version: str
    cases: list[BenchmarkCase]


class CaseEvaluationResult(BaseModel):
    case_id: str
    category: TaskCategory
    retrieval_recall_at_k: float | None = None
    retrieval_precision_at_k: float | None = None
    retrieval_mrr: float | None = None
    citation_accuracy: float | None = None
    refusal_correct: bool | None = None
    intent_correct: bool
    tool_selection_correct: bool
    workflow_succeeded: bool
    faithfulness_score: float | None = None
    answer_relevance_score: float | None = None
    hallucination_detected: bool = False
    retrieval_latency_ms: float | None = None
    agent_latency_ms: float
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    failure_reason: str | None = None


class BaselineReport(BaseModel):
    run_id: str
    dataset_version: str
    total_cases: int
    mean_recall_at_k: float
    mean_precision_at_k: float
    mean_mrr: float
    mean_citation_accuracy: float
    refusal_accuracy: float
    intent_accuracy: float
    tool_selection_accuracy: float
    workflow_success_rate: float
    mean_faithfulness: float | None = None
    mean_answer_relevance: float | None = None
    hallucination_rate: float
    p50_agent_latency_ms: float
    p95_agent_latency_ms: float
    total_tokens: int
    cost_per_successful_task_usd: float
    results: list[CaseEvaluationResult]