import math
from typing import Any


def _is_relevant_item(
    item: dict[str, Any], expected_doc: str | None, expected_pages: list[int]
) -> bool:
    if not expected_doc:
        return False
    doc_match = item.get("document_name") == expected_doc
    if not doc_match:
        return False
    if not expected_pages:
        return True
    p_start = int(item.get("page_number", -1))
    p_end = int(item.get("page_end") or p_start)
    return any(p_start <= ep <= p_end for ep in expected_pages)


def recall_at_k(
    retrieved: list[dict[str, Any]],
    expected_doc: str | None,
    expected_pages: list[int],
    k: int = 5,
) -> float:
    """Fraction of expected (doc, page) targets retrieved in the top-K results."""
    if not expected_doc:
        return 1.0
    top = retrieved[:k]
    if not expected_pages:
        return 1.0 if any(r.get("document_name") == expected_doc for r in top) else 0.0

    hits = 0
    for ep in expected_pages:
        if any(_is_relevant_item(item, expected_doc, [ep]) for item in top):
            hits += 1
    return round(hits / len(expected_pages), 4)


def precision_at_k(
    retrieved: list[dict[str, Any]],
    expected_doc: str | None,
    expected_pages: list[int],
    k: int = 5,
) -> float:
    """Fraction of top-K retrieved items that point to expected ground-truth evidence."""
    top = retrieved[:k]
    if not top:
        return 0.0
    relevant = sum(
        1 for item in top if _is_relevant_item(item, expected_doc, expected_pages)
    )
    return round(relevant / len(top), 4)


def mean_reciprocal_rank(
    retrieved: list[dict[str, Any]],
    expected_doc: str | None,
    expected_pages: list[int],
) -> float:
    """1 / rank of the first relevant item (0.0 if none found)."""
    if not expected_doc:
        return 1.0
    for rank, item in enumerate(retrieved, start=1):
        if _is_relevant_item(item, expected_doc, expected_pages):
            return round(1.0 / rank, 4)
    return 0.0


def citation_accuracy(
    citations: list[dict[str, Any]],
    expected_doc: str | None,
    expected_pages: list[int],
) -> float:
    """
    1.0 if at least one returned citation matches expected document+page
    and every citation carries mandatory fields (document_name, page_number, chunk_id).
    """
    if not citations:
        return 0.0

    for c in citations:
        if not c.get("document_name") or not c.get("page_number") or not c.get("chunk_id"):
            return 0.0

    has_expected = any(
        _is_relevant_item(c, expected_doc, expected_pages) for c in citations
    )
    return 1.0 if has_expected else 0.0


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (e.g., pct=50 or pct=95)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    idx = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    frac = idx - lo
    return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 2)