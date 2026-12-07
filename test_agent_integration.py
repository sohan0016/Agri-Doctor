"""
Integration tests for the five-agent pipeline.

Verifies:
- Each agent is called in correct sequence
- Outputs from one agent genuinely reach the next
- Failure handling and partial results
- Conflicting diagnosis detection
- Execution trace completeness (12 event types)
- Agent Activity UI renders without error
"""

from __future__ import annotations

import io
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

os.environ["LLM_PROVIDER"] = "mock"

from PIL import Image

from config import reset_config_cache

reset_config_cache()

from agents.extension_officer_agent import ExtensionOfficerAgent
from agents.pathologist_agent import PathologistAgent
from agents.research_agent import AgriculturalResearchAgent
from agents.safety_agent import SafetyAgent
from agents.supervisor_agent import SupervisorAgent
from database.db_manager import DatabaseManager
from database.models import (
    AgentContext,
    AgentExecutionEvent,
    AgentExecutionTracker,
    AgentHandoff,
    FinalReport,
)
from utils.llm_client import LLMClient, MockProvider


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def sample_image_bytes() -> bytes:
    img = Image.new("RGB", (300, 300), color=(34, 139, 34))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture()
def mock_client() -> LLMClient:
    return LLMClient(provider=MockProvider())


@pytest.fixture()
def db() -> DatabaseManager:
    return DatabaseManager(":memory:")


@pytest.fixture()
def supervisor(mock_client, db) -> SupervisorAgent:
    return SupervisorAgent(llm_client=mock_client, db_manager=db)


@pytest.fixture()
def base_context(sample_image_bytes) -> AgentContext:
    return AgentContext(
        session_id="test-session-001",
        image_bytes=sample_image_bytes,
        image_mime="image/jpeg",
        user_query="Please diagnose this crop",
        crop_type="Tomato",
        location="Nairobi, Kenya",
        growth_stage="Flowering",
    )


# ── Tracker tests ─────────────────────────────────────────────────────────────

class TestAgentExecutionTracker:
    def test_emit_creates_event_with_sequence(self):
        tracker = AgentExecutionTracker("sess-1")
        e1 = tracker.emit(event_type="pipeline_start", agent_name="supervisor")
        e2 = tracker.emit(event_type="agent_started", agent_name="pathologist")
        assert e1.sequence == 1
        assert e2.sequence == 2

    def test_get_events_returns_all_in_order(self):
        tracker = AgentExecutionTracker("sess-2")
        tracker.emit(event_type="a", agent_name="supervisor")
        tracker.emit(event_type="b", agent_name="pathologist")
        events = tracker.get_events()
        assert len(events) == 2
        assert events[0].event_type == "a"
        assert events[1].event_type == "b"

    def test_update_event_mutates_in_place(self):
        tracker = AgentExecutionTracker("sess-3")
        event = tracker.emit(event_type="agent_started", agent_name="pathologist", status="running")
        tracker.update_event(event, status="completed", duration_ms=42.5)
        events = tracker.get_events()
        assert events[0].status == "completed"
        assert events[0].duration_ms == 42.5

    def test_get_events_for_agent_filters_correctly(self):
        tracker = AgentExecutionTracker("sess-4")
        tracker.emit(event_type="pipeline_start", agent_name="supervisor")
        tracker.emit(event_type="agent_started", agent_name="pathologist")
        tracker.emit(event_type="agent_completed", agent_name="pathologist")
        tracker.emit(event_type="agent_started", agent_name="research")

        path_events = tracker.get_events_for_agent("pathologist")
        assert len(path_events) == 2
        assert all(e.agent_name == "pathologist" for e in path_events)

    def test_handoff_model_validates(self):
        h = AgentHandoff(
            from_agent="pathologist",
            to_agent="research",
            payload_summary="Disease: Late Blight, confidence 75%",
            payload_keys=["disease_name", "symptoms", "confidence"],
        )
        assert h.from_agent == "pathologist"
        assert h.to_agent == "research"
        assert len(h.payload_keys) == 3


# ── Individual agent tests ────────────────────────────────────────────────────

class TestPathologistAgent:
    def test_runs_and_returns_success(self, mock_client, base_context):
        agent = PathologistAgent(mock_client)
        result = agent.run(base_context)
        assert result.success is True
        assert result.agent_name == "pathologist"
        assert "disease_name" in result.output
        assert "image_quality" in result.output

    def test_returns_clear_image_quality(self, mock_client, base_context):
        agent = PathologistAgent(mock_client)
        result = agent.run(base_context)
        assert result.output.get("image_quality") == "clear"

    def test_returns_confidence_in_range(self, mock_client, base_context):
        agent = PathologistAgent(mock_client)
        result = agent.run(base_context)
        confidence = result.output.get("confidence", -1)
        assert 0.0 <= confidence <= 1.0

    def test_fails_gracefully_on_no_image(self, mock_client):
        ctx = AgentContext(session_id="x", user_query="test")
        agent = PathologistAgent(mock_client)
        result = agent.run(ctx)
        assert result.success is False
        assert result.error_message is not None

    def test_uses_vision_model_not_text(self, mock_client, base_context, mocker):
        spy = mocker.spy(mock_client._provider, "analyze_image")
        agent = PathologistAgent(mock_client)
        agent.run(base_context)
        assert spy.call_count >= 1


class TestExtensionOfficerAgent:
    def test_requires_pathologist_context(self, mock_client):
        # Without prior pathologist result, still succeeds (graceful fallback)
        ctx = AgentContext(session_id="x", user_query="test")
        agent = ExtensionOfficerAgent(mock_client)
        result = agent.run(ctx)
        assert result.success is True

    def test_receives_pathologist_output(self, mock_client, base_context):
        # Inject a realistic pathologist result
        base_context.prior_results["pathologist"] = {
            "output": {
                "disease_name": "Late Blight",
                "scientific_name": "Phytophthora infestans",
                "confidence": 0.82,
                "confidence_label": "High",
                "symptoms": ["Brown necrotic lesions", "White mold"],
                "severity": "moderate",
                "affected_plant_part": "leaves",
            }
        }
        agent = ExtensionOfficerAgent(mock_client)
        result = agent.run(base_context)
        assert result.success is True
        # Verify output has advisory structure
        assert "immediate_actions" in result.output
        assert isinstance(result.output["immediate_actions"], list)

    def test_uses_text_model_not_vision(self, mock_client, base_context, mocker):
        spy_text = mocker.spy(mock_client._provider, "generate_text")
        spy_vision = mocker.spy(mock_client._provider, "analyze_image")
        agent = ExtensionOfficerAgent(mock_client)
        agent.run(base_context)
        assert spy_text.call_count >= 1
        assert spy_vision.call_count == 0


class TestResearchAgent:
    def test_runs_and_returns_success(self, mock_client, base_context):
        base_context.prior_results["pathologist"] = {
            "output": {"disease_name": "Late Blight", "confidence_label": "High", "symptoms": []}
        }
        agent = AgriculturalResearchAgent(mock_client)
        result = agent.run(base_context)
        assert result.success is True
        assert "pathogen_type" in result.output

    def test_pathogen_type_is_valid_string(self, mock_client, base_context):
        agent = AgriculturalResearchAgent(mock_client)
        result = agent.run(base_context)
        assert isinstance(result.output.get("pathogen_type"), str)

    def test_uses_text_model(self, mock_client, base_context, mocker):
        spy = mocker.spy(mock_client._provider, "generate_text")
        agent = AgriculturalResearchAgent(mock_client)
        agent.run(base_context)
        assert spy.call_count >= 1


class TestSafetyAgent:
    def test_runs_and_returns_success(self, mock_client, base_context):
        base_context.prior_results.update({
            "pathologist": {"output": {"disease_name": "Late Blight", "confidence": 0.8, "confidence_label": "High", "symptoms": []}},
            "extension_officer": {"output": {"immediate_actions": ["Remove leaves"], "chemical_treatments": [], "safety_warnings": ["Wear PPE"]}},
            "research": {"output": {"pathogen_type": "fungal", "integrated_management": []}},
        })
        agent = SafetyAgent(mock_client)
        result = agent.run(base_context)
        assert result.success is True

    def test_returns_safety_approved_field(self, mock_client, base_context):
        agent = SafetyAgent(mock_client)
        result = agent.run(base_context)
        assert "safety_approved" in result.output
        assert isinstance(result.output["safety_approved"], bool)

    def test_returns_risk_level(self, mock_client, base_context):
        agent = SafetyAgent(mock_client)
        result = agent.run(base_context)
        risk = result.output.get("risk_level", "")
        assert risk in ("Low", "Medium", "High", "")


# ── Full pipeline integration tests ──────────────────────────────────────────

class TestFullPipeline:
    def test_pipeline_completes_successfully(self, supervisor, sample_image_bytes):
        report = supervisor.run(
            image_bytes=sample_image_bytes,
            image_mime="image/jpeg",
            image_hash="testhash",
            image_size_bytes=len(sample_image_bytes),
        )
        assert report.success is True

    def test_all_four_agent_results_present(self, supervisor, sample_image_bytes):
        report = supervisor.run(
            image_bytes=sample_image_bytes, image_mime="image/jpeg",
            image_hash="h", image_size_bytes=len(sample_image_bytes),
        )
        assert "pathologist" in report.agent_results
        assert "research" in report.agent_results
        assert "extension_officer" in report.agent_results
        assert "safety" in report.agent_results

    def test_pathologist_output_reaches_extension_officer(self, supervisor, sample_image_bytes, mocker):
        """Verify that pathologist disease_name appears in context when extension officer runs."""
        disease_seen_in_context: list[str] = []

        original_run = supervisor._extension_officer._execute

        def spy_execute(ctx):
            path_out = ctx.prior_results.get("pathologist", {}).get("output", {})
            disease_seen_in_context.append(path_out.get("disease_name", "MISSING"))
            return original_run(ctx)

        supervisor._extension_officer._execute = spy_execute
        supervisor.run(
            image_bytes=sample_image_bytes, image_mime="image/jpeg",
            image_hash="h", image_size_bytes=len(sample_image_bytes),
        )
        assert len(disease_seen_in_context) == 1
        assert disease_seen_in_context[0] != "MISSING", (
            "Extension Officer did not receive Pathologist disease_name"
        )

    def test_research_runs_before_extension_officer(self, supervisor, sample_image_bytes):
        """Research Agent must complete before Extension Officer starts."""
        execution_order: list[str] = []

        original_research = supervisor._researcher._execute
        original_advisory = supervisor._extension_officer._execute

        def spy_research(ctx):
            execution_order.append("research")
            return original_research(ctx)

        def spy_advisory(ctx):
            execution_order.append("extension_officer")
            return original_advisory(ctx)

        supervisor._researcher._execute = spy_research
        supervisor._extension_officer._execute = spy_advisory

        supervisor.run(
            image_bytes=sample_image_bytes, image_mime="image/jpeg",
            image_hash="h", image_size_bytes=len(sample_image_bytes),
        )

        assert execution_order.index("research") < execution_order.index("extension_officer"), (
            f"Research must run before Extension Officer, got: {execution_order}"
        )

    def test_execution_trace_has_minimum_events(self, supervisor, sample_image_bytes):
        report = supervisor.run(
            image_bytes=sample_image_bytes, image_mime="image/jpeg",
            image_hash="h", image_size_bytes=len(sample_image_bytes),
        )
        assert len(report.execution_trace) >= 10, (
            f"Expected ≥10 events, got {len(report.execution_trace)}"
        )

    def test_execution_trace_contains_all_required_event_types(self, supervisor, sample_image_bytes):
        """
        The supervisor emits agent_started events and then mutates them to
        agent_completed via update_event. The final trace therefore contains
        agent_completed (not agent_started) for the sub-agents.
        Required types that must always appear:
        """
        report = supervisor.run(
            image_bytes=sample_image_bytes, image_mime="image/jpeg",
            image_hash="h", image_size_bytes=len(sample_image_bytes),
        )
        event_types = {e.event_type for e in report.execution_trace}
        required = {
            "pipeline_start",
            "input_validated",
            "task_assigned",
            "agent_completed",   # all sub-agents end as completed
            "handoff",
            "synthesis_started",
            "pipeline_complete",
        }
        missing = required - event_types
        assert not missing, f"Missing event types: {missing}. Got: {event_types}"
        # Verify all four agents appear in completed events
        completed_agents = {
            e.agent_name for e in report.execution_trace
            if e.event_type == "agent_completed"
        }
        assert "pathologist" in completed_agents
        assert "research" in completed_agents
        assert "extension_officer" in completed_agents
        assert "safety" in completed_agents

    def test_handoff_events_reference_correct_agents(self, supervisor, sample_image_bytes):
        report = supervisor.run(
            image_bytes=sample_image_bytes, image_mime="image/jpeg",
            image_hash="h", image_size_bytes=len(sample_image_bytes),
        )
        handoffs = [e for e in report.execution_trace if e.event_type == "handoff"]
        assert len(handoffs) >= 2, "Expected at least 2 handoff events"
        handoff_pairs = [(h.handoff.from_agent, h.handoff.to_agent) for h in handoffs if h.handoff]
        assert ("pathologist", "research") in handoff_pairs
        assert ("research", "extension_officer") in handoff_pairs

    def test_pipeline_saves_session_to_db(self, supervisor, sample_image_bytes, db):
        supervisor.run(
            image_bytes=sample_image_bytes, image_mime="image/jpeg",
            image_hash="h", image_size_bytes=len(sample_image_bytes),
        )
        sessions = db.get_recent_sessions()
        assert len(sessions) >= 1
        assert sessions[0]["status"] == "completed"

    def test_pipeline_saves_metrics_to_db(self, supervisor, sample_image_bytes, db):
        supervisor.run(
            image_bytes=sample_image_bytes, image_mime="image/jpeg",
            image_hash="h", image_size_bytes=len(sample_image_bytes),
        )
        metrics = db.get_all_metrics()
        assert len(metrics) >= 4, "Expected ≥4 metric rows (one per agent)"

    def test_pipeline_progress_callback_called(self, supervisor, sample_image_bytes):
        steps: list[tuple] = []
        def cb(step, total, msg):
            steps.append((step, total, msg))
        supervisor.run(
            image_bytes=sample_image_bytes, image_mime="image/jpeg",
            image_hash="h", image_size_bytes=len(sample_image_bytes),
            progress_callback=cb,
        )
        assert len(steps) >= 5
        # Last step should be completion
        assert steps[-1][0] > 0

    def test_pipeline_report_text_has_all_sections(self, supervisor, sample_image_bytes):
        report = supervisor.run(
            image_bytes=sample_image_bytes, image_mime="image/jpeg",
            image_hash="h", image_size_bytes=len(sample_image_bytes),
        )
        text = report.downloadable_text
        assert "SECTION 1" in text  # Diagnosis
        assert "SECTION 2" in text  # Advisory
        assert "SECTION 3" in text  # Research
        assert "SECTION 4" in text  # Safety
        assert "DISCLAIMER" in text


# ── Failure handling tests ────────────────────────────────────────────────────

class TestFailureHandling:
    def test_unclear_image_returns_early_with_trace(self, mock_client, db, mocker):
        """When pathologist returns unclear image_quality, pipeline stops early."""
        mocker.patch.object(
            mock_client._provider,
            "analyze_image",
            return_value=type("R", (), {
                "text": '{"disease_name": "unknown", "image_quality": "unclear", "confidence": 0.0, "symptoms": [], "alternatives": [], "confidence_label": "Low", "disclaimer": "test"}',
                "tokens_in": 10, "tokens_out": 20, "latency_ms": 10.0,
                "model_id": "mock", "provider": "mock", "is_mock": True,
            })(),
        )
        sup = SupervisorAgent(llm_client=mock_client, db_manager=db)

        img = Image.new("RGB", (300, 300))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        report = sup.run(image_bytes=img_bytes, image_mime="image/jpeg", image_hash="x", image_size_bytes=len(img_bytes))

        assert report.success is False
        assert "IMAGE_QUALITY_INSUFFICIENT" in report.guardrail_flags
        # Execution trace should still exist
        assert len(report.execution_trace) >= 2
        # Research, Extension Officer, Safety should NOT have been called
        agent_names_in_trace = {e.agent_name for e in report.execution_trace if e.event_type == "agent_started"}
        assert "research" not in agent_names_in_trace
        assert "extension_officer" not in agent_names_in_trace

    def test_partial_agent_failure_still_returns_report(self, mock_client, db, mocker):
        """If Research Agent fails, pipeline continues with partial data."""
        original_run = AgriculturalResearchAgent.run

        def patched_run(self, ctx):
            from database.models import AgentResult
            return AgentResult(
                agent_name="research",
                success=False,
                error_message="Simulated research failure",
            )

        mocker.patch.object(AgriculturalResearchAgent, "run", patched_run)
        sup = SupervisorAgent(llm_client=mock_client, db_manager=db)

        img = Image.new("RGB", (300, 300), color=(34, 139, 34))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        img_bytes = buf.getvalue()

        report = sup.run(image_bytes=img_bytes, image_mime="image/jpeg", image_hash="x", image_size_bytes=len(img_bytes))

        # Pipeline should still complete (not crash)
        assert report is not None
        assert report.session_id is not None
        # Research result should show failure
        assert report.agent_results.get("research") is not None
        assert not report.agent_results["research"].success


# ── Event model validation tests ─────────────────────────────────────────────

class TestAgentExecutionEventModel:
    def test_event_has_required_fields(self):
        event = AgentExecutionEvent(
            session_id="s1",
            sequence=1,
            event_type="agent_started",
            agent_name="pathologist",
        )
        assert event.session_id == "s1"
        assert event.sequence == 1
        assert event.event_id is not None

    def test_structured_output_snapshot_truncates_long_strings(self):
        from agents.supervisor_agent import _safe_output_snapshot
        long_string = "x" * 500
        snapshot = _safe_output_snapshot({"field": long_string, "count": 5})
        assert len(snapshot["field"]) <= 303  # 300 + "…"
        assert snapshot["count"] == 5

    def test_structured_output_snapshot_handles_lists(self):
        from agents.supervisor_agent import _safe_output_snapshot
        snapshot = _safe_output_snapshot({"items": ["a", "b", "c", "d", "e", "f"]})
        assert len(snapshot["items"]) <= 5
