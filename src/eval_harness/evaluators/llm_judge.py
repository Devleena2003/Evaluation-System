import logging
from typing import Protocol

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from pydantic import BaseModel, Field

from eval_harness.config import Settings

logger = logging.getLogger(__name__)

_JUDGE_SYSTEM_PROMPT = """You are a strict AI reliability auditor evaluating a RAG agent's response.
Compare the Agent Answer against BOTH the Ground Truth Answer and the Retrieved Citations/Tool Outputs.

Score strictly:
- faithfulness_score (0.0 to 1.0): Are all numbers, dates, and claims in Agent Answer supported by the Citations or Tool Outputs? (1.0 = fully grounded, 0.0 = fabricated).
- answer_relevance_score (0.0 to 1.0): Does Agent Answer directly and accurately answer the User Question compared to Ground Truth?
- hallucination_detected (bool): True if Agent Answer states any unsupported number, wrong total, or invented fact not in the retrieved evidence/tool outputs.
- reasoning: One crisp sentence explaining your scores."""


class JudgeVerdict(BaseModel):
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    answer_relevance_score: float = Field(ge=0.0, le=1.0)
    hallucination_detected: bool
    reasoning: str


class JudgeProtocol(Protocol):
    def evaluate(
        self,
        *,
        query: str,
        ground_truth: str,
        agent_answer: str,
        evidence_snippets: list[str],
        tool_outputs: list[dict],
    ) -> JudgeVerdict | None: ...


class LLMJudgeEvaluator:
    """Single-call structured LLM judge designed to minimize free-tier token usage."""

    def __init__(self, settings: Settings) -> None:
        api_key = settings.llm_api_key.strip()
        if not api_key or api_key == "your_free_api_key_here":
            raise ValueError("LLM_API_KEY must be set in .env to run --judge mode.")
        self._llm = ChatOpenAI(
            model=settings.llm_model,
            api_key=api_key,
            base_url=settings.llm_base_url,
            temperature=0.0,
            timeout=settings.request_timeout_seconds,
            max_retries=1,
        )

    def evaluate(
        self,
        *,
        query: str,
        ground_truth: str,
        agent_answer: str,
        evidence_snippets: list[str],
        tool_outputs: list[dict],
    ) -> JudgeVerdict | None:
        evidence_text = "\n".join(evidence_snippets[:5]) if evidence_snippets else "None"
        prompt = (
            f"User Question: {query}\n"
            f"Ground Truth Answer: {ground_truth}\n"
            f"Agent Answer: {agent_answer}\n\n"
            f"Retrieved Evidence Snippets:\n{evidence_text[:2500]}\n\n"
            f"Tool Outputs:\n{str(tool_outputs)[:1200]}"
        )
        try:
            structured = self._llm.with_structured_output(JudgeVerdict)
            verdict = structured.invoke(
                [
                    SystemMessage(content=_JUDGE_SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ]
            )
            if isinstance(verdict, JudgeVerdict):
                return verdict
            return None
        except (OpenAIError, httpx.HTTPError, ValueError, TypeError) as exc:
            logger.warning("LLM judge call failed (%s); skipping judge score.", exc)
            return None