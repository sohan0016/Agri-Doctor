"""
Database models (Pydantic v2) and SQLite schema for Agri Doctor.

All records are validated through these models before insertion.
Images are NEVER stored — only their SHA256 hash.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


def _new_uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.utcnow()


# ── Session ─────────────────────────────────────────────────────────────────

class Session(BaseModel):
    session_id: str = Field(default_factory=_new_uuid)
    created_at: datetime = Field(default_factory=_utcnow)
    completed_at: Optional[datetime] = None
    status: str = "pending"
    llm_provider: str
    text_model: str
    vision_model: str
    image_hash: Optional[str] = None
    image_mime: Optional[str] = None
    image_size_bytes: Optional[int] = None

    @field_validator("status")
    @classmethod
    def validate_status(cls, v: str) -> str:
        allowed = {"pending", "completed", "failed", "needs_clearer_image", "partial"}
        if v not in allowed:
            raise ValueError(f"status must be one of {allowed}")
        return v


# ── Diagnosis ────────────────────────────────────────────────────────────────

class Diagnosis(BaseModel):
    diagnosis_id: str = Field(default_factory=_new_uuid)
    session_id: str
    created_at: datetime = Field(default_factory=_utcnow)
    disease_name: Optional[str] = None
    scientific_name: Optional[str] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    symptoms: Optional[list[str]] = None
    alternatives: Optional[list[str]] = None
    advisory_text: Optional[str] = None
    research_text: Optional[str] = None
    safety_approved: bool = False
    risk_level: Optional[str] = None
    full_report_text: Optional[str] = None
    image_quality: Optional[str] = None

    @property
    def symptoms_json(self) -> Optional[str]:
        return json.dumps(self.symptoms) if self.symptoms else None

    @property
    def alternatives_json(self) -> Optional[str]:
        return json.dumps(self.alternatives) if self.alternatives else None


# ── AgentLog ─────────────────────────────────────────────────────────────────

class AgentLog(BaseModel):
    log_id: str = Field(default_factory=_new_uuid)
    session_id: str
    agent_name: str
    timestamp: datetime = Field(default_factory=_utcnow)
    success: bool
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    llm_model: Optional[str] = None
    error_message: Optional[str] = None
    retry_count: int = 0
    raw_prompt_hash: Optional[str] = None


# ── GuardrailEvent ───────────────────────────────────────────────────────────

class GuardrailEvent(BaseModel):
    event_id: str = Field(default_factory=_new_uuid)
    session_id: str
    timestamp: datetime = Field(default_factory=_utcnow)
    guardrail_category: str
    guardrail_name: str
    passed: bool = True
    violations: Optional[list[str]] = None
    input_modified: bool = False
    output_modified: bool = False
    agent_name: Optional[str] = None

    @property
    def violations_json(self) -> Optional[str]:
        return json.dumps(self.violations) if self.violations else None


# ── Metric ───────────────────────────────────────────────────────────────────

class Metric(BaseModel):
    metric_id: str = Field(default_factory=_new_uuid)
    session_id: str
    recorded_at: datetime = Field(default_factory=_utcnow)
    metric_name: str
    metric_category: str
    agent_name: Optional[str] = None
    metric_value: float
    metric_unit: Optional[str] = None


# ── GuardrailResult (used in-memory, not persisted directly) ──────────────────

class GuardrailResult(BaseModel):
    passed: bool
    violations: list[str] = Field(default_factory=list)
    sanitized_data: Any = None
    modified: bool = False
    guardrail_name: str = ""
    guardrail_category: str = ""


# ── AgentContext ──────────────────────────────────────────────────────────────

class AgentContext(BaseModel):
    session_id: str
    image_bytes: Optional[bytes] = None
    image_mime: Optional[str] = None
    user_query: str = ""
    crop_type: Optional[str] = None
    location: Optional[str] = None
    growth_stage: Optional[str] = None
    symptoms_description: Optional[str] = None
    prior_results: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    class Config:
        arbitrary_types_allowed = True


# ── AgentResult ───────────────────────────────────────────────────────────────

class AgentResult(BaseModel):
    agent_name: str
    success: bool
    output: dict[str, Any] = Field(default_factory=dict)
    raw_text: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    guardrail_flags: list[str] = Field(default_factory=list)
    error_message: Optional[str] = None
    timestamp: datetime = Field(default_factory=_utcnow)
    retry_count: int = 0


# ── FinalReport ───────────────────────────────────────────────────────────────

class FinalReport(BaseModel):
    session_id: str
    timestamp: datetime = Field(default_factory=_utcnow)
    diagnosis: Optional[dict[str, Any]] = None
    advisory: Optional[dict[str, Any]] = None
    research: Optional[dict[str, Any]] = None
    safety: Optional[dict[str, Any]] = None
    agent_results: dict[str, AgentResult] = Field(default_factory=dict)
    downloadable_text: str = ""
    success: bool = False
    error_message: Optional[str] = None
    evaluation_metadata: dict[str, Any] = Field(default_factory=dict)
    guardrail_flags: list[str] = Field(default_factory=list)
    human_review_required: bool = False
    human_review_reasons: list[str] = Field(default_factory=list)
    execution_trace: list[Any] = Field(default_factory=list)   # list[AgentExecutionEvent]


# ── AgentExecutionEvent ───────────────────────────────────────────────────────

class AgentHandoff(BaseModel):
    """Describes a data handoff from one agent to the next."""
    from_agent: str
    to_agent: str
    payload_summary: str          # concise description of what was passed
    payload_keys: list[str] = Field(default_factory=list)   # top-level keys sent
    timestamp: datetime = Field(default_factory=_utcnow)


class AgentExecutionEvent(BaseModel):
    """
    One auditable event in the multi-agent execution trace.

    event_type values:
      pipeline_start       — Supervisor started the pipeline
      input_validated      — Input guardrails passed
      task_assigned        — Supervisor dispatched a task to an agent
      agent_started        — Agent began processing
      agent_completed      — Agent finished successfully
      agent_failed         — Agent finished with an error
      agent_retrying       — Agent retrying after failure
      handoff              — Agent output transferred to next agent
      conflict_detected    — Agents produced inconsistent outputs
      conflict_resolved    — Conflict resolved (one source took precedence)
      human_review_flagged — Output flagged for human expert review
      synthesis_started    — Supervisor began final synthesis
      pipeline_complete    — Pipeline finished, final report ready
    """
    event_id: str = Field(default_factory=_new_uuid)
    session_id: str
    sequence: int                      # 1-based execution order
    event_type: str
    agent_name: str                    # "supervisor" for pipeline-level events
    task_description: str = ""
    status: str = ""                   # pending | running | completed | failed | retrying
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    duration_ms: Optional[float] = None
    input_summary: str = ""
    output_summary: str = ""
    handoff: Optional[AgentHandoff] = None
    tokens_in: int = 0
    tokens_out: int = 0
    retry_count: int = 0
    error_detail: Optional[str] = None
    decisions: list[str] = Field(default_factory=list)   # key decisions made
    evidence: list[str] = Field(default_factory=list)    # supporting facts
    structured_input: Optional[dict[str, Any]] = None    # sanitised input snapshot
    structured_output: Optional[dict[str, Any]] = None   # sanitised output snapshot


# ── AgentExecutionTracker ─────────────────────────────────────────────────────

import threading  # noqa: E402  (placed here to avoid circular import at module top)


class AgentExecutionTracker:
    """
    Thread-safe in-memory log of AgentExecutionEvent objects for one session.

    The supervisor writes events here as the pipeline progresses.
    The UI reads them (after pipeline completion) to render the activity view.
    """

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self._events: list[AgentExecutionEvent] = []
        self._lock = threading.Lock()
        self._counter = 0

    def emit(self, **kwargs) -> AgentExecutionEvent:
        """Create, record, and return an AgentExecutionEvent."""
        with self._lock:
            self._counter += 1
            event = AgentExecutionEvent(
                session_id=self.session_id,
                sequence=self._counter,
                **kwargs,
            )
            self._events.append(event)
        return event

    def update_event(self, event: AgentExecutionEvent, **kwargs) -> None:
        """Update fields on an already-emitted event (e.g., set completed_at)."""
        with self._lock:
            for k, v in kwargs.items():
                object.__setattr__(event, k, v)

    def get_events(self) -> list[AgentExecutionEvent]:
        """Return a snapshot of all events in emission order."""
        with self._lock:
            return list(self._events)

    def get_events_for_agent(self, agent_name: str) -> list[AgentExecutionEvent]:
        with self._lock:
            return [e for e in self._events if e.agent_name == agent_name]
