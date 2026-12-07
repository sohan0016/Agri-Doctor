"""
Abstract base class for all Agri Doctor agents.

Enforces the run(context) -> AgentResult contract.
Provides retry logic, execution timing, and structured error handling.
"""

from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from typing import Optional

from database.models import AgentContext, AgentLog, AgentResult
from utils.llm_client import LLMClient, LLMClientError
from utils.logger import get_logger

logger = get_logger(__name__)


class BaseAgent(ABC):
    """
    Every agent subclasses BaseAgent and implements _execute().

    The public run() method handles:
    - Retry logic with exponential backoff
    - Execution timing
    - Structured error capture
    - AgentLog creation for database persistence
    """

    name: str = "base_agent"

    def __init__(self, llm_client: LLMClient, max_retries: int = 3) -> None:
        self._llm = llm_client
        self._max_retries = max_retries

    @abstractmethod
    def _execute(self, context: AgentContext) -> AgentResult:
        """
        Core agent logic. Subclasses implement this.
        Should raise LLMClientError or return AgentResult.
        """
        ...

    def run(self, context: AgentContext) -> AgentResult:
        """
        Execute the agent with retry logic and timing.

        Returns AgentResult with success=True on success, success=False on
        exhausted retries.
        """
        last_error: Optional[str] = None
        attempt = 0

        while attempt < self._max_retries:
            attempt += 1
            t0 = time.perf_counter()
            try:
                result = self._execute(context)
                result.retry_count = attempt - 1
                latency = (time.perf_counter() - t0) * 1000
                if result.latency_ms == 0.0:
                    result.latency_ms = latency
                logger.info(
                    "Agent %s succeeded (attempt %d/%d, %.0f ms)",
                    self.name,
                    attempt,
                    self._max_retries,
                    latency,
                )
                return result
            except LLMClientError as exc:
                last_error = str(exc)
                latency = (time.perf_counter() - t0) * 1000
                logger.warning(
                    "Agent %s attempt %d/%d failed: %s (%.0f ms)",
                    self.name,
                    attempt,
                    self._max_retries,
                    type(exc).__name__,
                    latency,
                )
                if attempt < self._max_retries:
                    backoff = 2 ** (attempt - 1)  # 1s, 2s, 4s
                    logger.info("Retrying %s in %ds...", self.name, backoff)
                    time.sleep(backoff)
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                logger.error("Agent %s unexpected error: %s", self.name, type(exc).__name__)
                break  # Non-LLM errors are not retried

        logger.error("Agent %s exhausted all retries. Last error: %s", self.name, last_error)
        return AgentResult(
            agent_name=self.name,
            success=False,
            error_message=last_error or "Unknown error",
            retry_count=attempt,
        )

    def build_agent_log(self, result: AgentResult, session_id: str) -> AgentLog:
        """Build a AgentLog record from an AgentResult for database persistence."""
        return AgentLog(
            session_id=session_id,
            agent_name=self.name,
            success=result.success,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            latency_ms=result.latency_ms,
            llm_model=self._get_model_id(),
            error_message=result.error_message,
            retry_count=result.retry_count,
        )

    def _get_model_id(self) -> str:
        try:
            return self._llm._provider._text_model_id  # type: ignore[attr-defined]
        except AttributeError:
            return self._llm.provider_name

    @staticmethod
    def _hash_prompt(prompt: str) -> str:
        """Return SHA256 hash of a prompt for logging (never the prompt itself)."""
        return hashlib.sha256(prompt.encode()).hexdigest()[:16]
