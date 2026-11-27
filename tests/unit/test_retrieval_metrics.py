import json
from pathlib import Path

from eval_harness.metrics.retrieval_metrics import (
    citation_accuracy,
    mean_reciprocal_rank,
    percentile,
    precision_at_k,
    recall_at_k,
)
from eval_harness.schemas.eval_models import BenchmarkDataset


def test_retrieval_metrics_math() -> None:
    retrieved = [
        {"document_name": "other.pdf", "page_number": 1, "chunk_id": "c0"},
        {"document_name": "policy.pdf", "page_number": 2, "chunk_id": "c1"},
        {"document_name": "policy.pdf", "page_number": 1, "chunk_id": "c2"},
    ]

    assert recall_at_k(retrieved, "policy.pdf", [1, 2], k=5) == 1.0
    assert recall_at_k(retrieved, "policy.pdf", [1, 2], k=2) == 0.5
    assert precision_at_k(retrieved, "policy.pdf", [1, 2], k=3) == round(2 / 3, 4)
    assert mean_reciprocal_rank(retrieved, "policy.pdf", [1, 2]) == 0.5
    assert citation_accuracy(retrieved, "policy.pdf", [2]) == 1.0
    assert citation_accuracy([], "policy.pdf", [2]) == 0.0


def test_percentile_p50_and_p95() -> None:
    vals = [100.0, 200.0, 300.0, 400.0, 1000.0]
    assert percentile(vals, 50) == 300.0
    assert percentile(vals, 95) == 880.0


def test_benchmark_dataset_validates_cleanly() -> None:
    raw = json.loads(Path("datasets/benchmark_v1.json").read_text(encoding="utf-8"))
    dataset = BenchmarkDataset.model_validate(raw)
    assert len(dataset.cases) == 8
    categories = {c.category for c in dataset.cases}
    assert categories == {
        "retrieval",
        "multi_step_reasoning",
        "external_tool",
        "sensitive_action",
        "unanswerable",
    }