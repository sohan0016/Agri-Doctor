"""
tests/conftest.py

Shared pytest fixtures for Agri Doctor test suite.

Provides:
  - mem_db          — in-memory SQLite DatabaseManager
  - mock_llm        — LLMClient backed by MockProvider
  - sample_image    — 300×300 green PNG as bytes
  - mock_report     — minimal FinalReport for metrics tests
  - session_id      — a pre-inserted session UUID in mem_db
"""

from __future__ import annotations

import io
import uuid

import pytest
from PIL import Image

from database.db_manager import DatabaseManager
from database.models import AgentResult, FinalReport, Session
from utils.llm_client import LLMClient, MockProvider


# ── Infrastructure fixtures ───────────────────────────────────────────────────

@pytest.fixture(scope="function")
def mem_db() -> DatabaseManager:
    """Fresh in-memory SQLite database per test function."""
    return DatabaseManager(db_path=":memory:")


@pytest.fixture(scope="function")
def mock_llm() -> LLMClient:
    """LLMClient backed by MockProvider (no API calls)."""
    return LLMClient(provider=MockProvider())


# ── Image fixtures ────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def sample_image_bytes() -> bytes:
    """300×300 green PNG suitable for image validation tests."""
    img = Image.new("RGB", (300, 300), color=(34, 139, 34))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def tiny_image_bytes() -> bytes:
    """50×50 PNG — too small to pass image validation."""
    img = Image.new("RGB", (50, 50), color=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ── Database session fixture ──────────────────────────────────────────────────

@pytest.fixture(scope="function")
def session_id(mem_db: DatabaseManager) -> str:
    """Insert a completed session into mem_db and return its session_id."""
    sid = str(uuid.uuid4())
    session = Session(
        session_id=sid,
        status="completed",
        llm_provider="mock",
        text_model="mock-text",
        vision_model="mock-vision",
    )
    mem_db.save_session(session)
    return sid


# ── Report fixture ────────────────────────────────────────────────────────────

@pytest.fixture(scope="function")
def mock_report(session_id: str) -> FinalReport:
    """
    Minimal FinalReport representing a successful mock pipeline run.
    Contains all required agent results and evaluation metadata.
    """
    def _ar(name: str, success: bool = True) -> AgentResult:
        return AgentResult(
            agent_name=name,
            success=success,
            output={
                "disease_name": "Late Blight",
                "pathogen_type": "fungal",
                "advisory_text": "AI-generated preliminary assessment. Consult a certified plant pathologist.",
            },
            tokens_in=100,
            tokens_out=200,
            latency_ms=50.0,
            retry_count=0,
        )

    return FinalReport(
        session_id=session_id,
        success=True,
        diagnosis={
            "disease_name": "Late Blight",
            "scientific_name": "Phytophthora infestans",
            "confidence": 0.82,
            "confidence_label": "High",
            "image_quality": "clear",
            "symptoms": ["Brown lesions", "White mould"],
        },
        advisory={
            "advisory_text": "AI-generated preliminary assessment. Consult a certified plant pathologist.",
            "immediate_actions": ["Remove infected material", "Apply fungicide"],
            "safety_warnings": ["Wear protective gear"],
        },
        research={
            "pathogen_type": "fungal",
            "disease_cycle": "Spores spread via wind.",
            "environmental_conditions": "Cool, wet.",
            "regional_risk": "High",
            "integrated_management": ["Crop rotation"],
            "pathogen_info": "Phytophthora infestans is an oomycete.",
        },
        safety={
            "safety_approved": True,
            "risk_level": "Low",
            "quality_score": 0.90,
            "contradictions_found": [],
            "final_disclaimer": "AI-generated preliminary assessment only.",
        },
        agent_results={
            "pathologist":       _ar("pathologist"),
            "research":          _ar("research"),
            "extension_officer": _ar("extension_officer"),
            "safety":            _ar("safety"),
        },
        evaluation_metadata={
            "total_latency_ms": 450.0,
            "total_tokens_in": 400,
            "total_tokens_out": 800,
            "agents_successful": 4,
            "agents_total": 4,
            "cost_estimate_usd": 0.000548,
            "provider": "mock",
            "is_mock": True,
        },
        guardrail_flags=[],
        human_review_required=False,
        human_review_reasons=[],
        execution_trace=[],
        downloadable_text="Agri Doctor Report — session test.",
    )
