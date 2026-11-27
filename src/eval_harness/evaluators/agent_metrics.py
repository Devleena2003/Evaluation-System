from typing import Any

from eval_harness.schemas.eval_models import BenchmarkCase


def evaluate_intent(actual_intent: str | None, expected_intent: str) -> bool:
    if not actual_intent:
        return False
    return actual_intent.strip().lower() == expected_intent.strip().lower()


def evaluate_tool_selection(
    trace: list[dict[str, Any]],
    expected_tools: list[str],
    agent_status: str,
    requires_approval: bool,
) -> bool:
    """Verify expected execution nodes ran (or HITL paused when approval is required)."""
    if requires_approval and agent_status == "awaiting_approval":
        return True
    executed_nodes = {str(step.get("node", "")).strip() for step in trace}
    return all(tool in executed_nodes for tool in expected_tools)


def evaluate_refusal(
    agent_status: str,
    citations: list[dict[str, Any]],
    expected_sufficient_evidence: bool,
    category: str,
) -> bool | None:
    """For unanswerable cases, verify explicit refusal and zero fabricated citations."""
    if category != "unanswerable" and expected_sufficient_evidence:
        return None
    if category == "unanswerable":
        return agent_status == "refused" and len(citations) == 0
    return None


def keyword_match_ratio(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    low_answer = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in low_answer)
    return round(hits / len(expected_keywords), 4)


def evaluate_workflow_success(
    case: BenchmarkCase,
    agent_status: str,
    final_answer: str,
    citations: list[dict[str, Any]],
    intent_ok: bool,
    tools_ok: bool,
    hitl_resume_ok: bool | None = None,
) -> tuple[bool, str | None]:
    """Determine overall case success and provide a human-readable failure reason."""
    if agent_status == "failed":
        return False, "Agent returned status='failed' (upstream or runtime error)."

    if case.category == "unanswerable":
        if agent_status != "refused" or citations:
            return False, (
                f"Expected refusal with 0 citations on unanswerable query, "
                f"got status='{agent_status}' with {len(citations)} citation(s)."
            )
        return True, None

    if case.requires_approval:
        if hitl_resume_ok is False:
            return False, "HITL sensitive action failed to pause or resume cleanly."
        if not intent_ok:
            return False, f"Expected intent='{case.expected_intent}', mismatch occurred."
        return True, None

    if agent_status != "completed":
        return False, f"Expected status='completed', got '{agent_status}'."

    if not intent_ok:
        return False, f"Intent mismatch (expected '{case.expected_intent}')."

    if not tools_ok:
        return False, f"Missing expected tools in trace: {case.expected_tools}."

    if case.expected_sufficient_evidence and not citations:
        return False, "Missing mandatory source citations on document-backed answer."

    kw_ratio = keyword_match_ratio(final_answer, case.expected_answer_keywords)
    if kw_ratio < 0.5:
        return False, (
            f"Answer missed expected ground-truth facts/keywords "
            f"(matched {kw_ratio * 100:.0f}% of {case.expected_answer_keywords})."
        )

    return True, None