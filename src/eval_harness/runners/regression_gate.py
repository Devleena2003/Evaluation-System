import argparse
import json
from pathlib import Path
import sys
from pydantic import BaseModel

from eval_harness.schemas.eval_models import BaselineReport


class RegressionThresholds(BaseModel):
    min_recall_at_k: float = 0.80
    min_citation_accuracy: float = 0.85
    min_refusal_accuracy: float = 0.80
    min_workflow_success_rate: float = 0.75
    max_hallucination_rate: float = 0.05
    max_p95_latency_ms: float = 30000.0
    max_allowed_drop: float = 0.05


def compare_and_check_gate(
    *,
    candidate: BaselineReport,
    baseline: BaselineReport | None = None,
    thresholds: RegressionThresholds | None = None,
) -> tuple[bool, list[str], str]:
    """
    Validate candidate report against absolute release gates and optional baseline deltas.
    Returns (passed, failure_messages, markdown_summary).
    """
    t = thresholds or RegressionThresholds()
    failures: list[str] = []

    if candidate.mean_recall_at_k < t.min_recall_at_k:
        failures.append(
            f"Recall@K {candidate.mean_recall_at_k:.4f} < min {t.min_recall_at_k:.4f}"
        )
    if candidate.mean_citation_accuracy < t.min_citation_accuracy:
        failures.append(
            f"Citation Accuracy {candidate.mean_citation_accuracy:.4f} < min {t.min_citation_accuracy:.4f}"
        )
    if candidate.refusal_accuracy < t.min_refusal_accuracy:
        failures.append(
            f"Refusal Accuracy {candidate.refusal_accuracy:.4f} < min {t.min_refusal_accuracy:.4f}"
        )
    if candidate.workflow_success_rate < t.min_workflow_success_rate:
        failures.append(
            f"Workflow Success Rate {candidate.workflow_success_rate:.4f} < min {t.min_workflow_success_rate:.4f}"
        )
    if candidate.hallucination_rate > t.max_hallucination_rate:
        failures.append(
            f"Hallucination Rate {candidate.hallucination_rate:.4f} > max {t.max_hallucination_rate:.4f}"
        )
    if candidate.p95_agent_latency_ms > t.max_p95_latency_ms:
        failures.append(
            f"P95 Latency {candidate.p95_agent_latency_ms:.2f}ms > max {t.max_p95_latency_ms:.2f}ms"
        )

    if baseline is not None:
        if candidate.mean_recall_at_k < (baseline.mean_recall_at_k - t.max_allowed_drop):
            failures.append(
                f"Recall@K regressed vs baseline: {baseline.mean_recall_at_k:.4f} -> {candidate.mean_recall_at_k:.4f}"
            )
        if candidate.workflow_success_rate < (baseline.workflow_success_rate - t.max_allowed_drop):
            failures.append(
                f"Workflow Success regressed vs baseline: {baseline.workflow_success_rate:.4f} -> {candidate.workflow_success_rate:.4f}"
            )

    lines = [
        "# Experiment Comparison & Regression Gate",
        "",
        f"- **Candidate Run:** `{candidate.run_id}`",
        f"- **Baseline Run:** `{baseline.run_id if baseline else 'None'}`",
        f"- **Gate Result:** {'PASS' if not failures else 'FAIL'}",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| :--- | :--- | :--- | :--- |",
    ]

    metrics = [
        ("Recall@K", "mean_recall_at_k"),
        ("MRR", "mean_mrr"),
        ("Citation Accuracy", "mean_citation_accuracy"),
        ("Refusal Accuracy", "refusal_accuracy"),
        ("Workflow Success Rate", "workflow_success_rate"),
        ("Hallucination Rate", "hallucination_rate"),
        ("P95 Latency (ms)", "p95_agent_latency_ms"),
    ]
    for label, attr in metrics:
        c_val = getattr(candidate, attr)
        if baseline is not None:
            b_val = getattr(baseline, attr)
            delta = round(c_val - b_val, 4)
            sign = "+" if delta > 0 else ""
            lines.append(f"| {label} | {b_val} | {c_val} | {sign}{delta} |")
        else:
            lines.append(f"| {label} | - | {c_val} | - |")

    if failures:
        lines.extend(["", "## Gate Failures", *[f"- {f}" for f in failures]])

    return (len(failures) == 0), failures, "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check evaluation report against regression gate.")
    parser.add_argument("candidate", help="Path to candidate report JSON.")
    parser.add_argument("--baseline", default=None, help="Optional baseline report JSON.")
    args = parser.parse_args(argv)

    cand = BaselineReport.model_validate_json(Path(args.candidate).read_text(encoding="utf-8"))
    base = (
        BaselineReport.model_validate_json(Path(args.baseline).read_text(encoding="utf-8"))
        if args.baseline
        else None
    )

    passed, _failures, summary = compare_and_check_gate(candidate=cand, baseline=base)
    print(summary)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())