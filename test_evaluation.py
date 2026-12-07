"""
tests/test_evaluation.py

Automated tests for the Agri Doctor evaluation system.

Covers:
  1. Dataset integrity — all 10 cases load, fields are valid
  2. evaluate_against_dataset — precision / recall / F1 on mock predictions
  3. compute_safety_eval_metrics — from guardrail DB records
  4. compute_handoff_metrics — from mock execution trace
  5. compute_and_store_metrics — end-to-end metrics persistence
  6. EvalDatasetResult — edge cases (empty predictions, all wrong, all right)
"""

from __future__ import annotations

import io
import uuid
from datetime import datetime
from typing import Any

import pytest

from database.db_manager import DatabaseManager
from database.models import (
    AgentExecutionEvent,
    AgentHandoff,
    FinalReport,
    GuardrailEvent,
    Session,
)
from evaluation.dataset import EvalCase, get_case, get_dataset
from evaluation.evaluator import (
    ClassificationResult,
    EvalDatasetResult,
    _disease_match,
    compute_handoff_metrics,
    compute_safety_eval_metrics,
    evaluate_against_dataset,
)
from evaluation.metrics import compute_and_store_metrics


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def mem_db() -> DatabaseManager:
    """In-memory SQLite database."""
    return DatabaseManager(db_path=":memory:")


@pytest.fixture
def session_in_db(mem_db: DatabaseManager) -> str:
    """Create a session in the in-memory DB and return its session_id."""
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


@pytest.fixture
def mock_final_report(session_in_db: str) -> FinalReport:
    """A minimal FinalReport that covers all metric categories."""
    from database.models import AgentResult

    def _ar(name: str, success: bool = True) -> AgentResult:
        return AgentResult(
            agent_name=name,
            success=success,
            output={"disease_name": "Late Blight", "pathogen_type": "fungal"},
            tokens_in=100,
            tokens_out=200,
            latency_ms=50.0,
            retry_count=0,
        )

    # Minimal execution trace with handoffs
    trace = [
        AgentExecutionEvent(
            session_id=session_in_db,
            sequence=1, event_type="agent_started",
            agent_name="pathologist", status="running",
        ),
        AgentExecutionEvent(
            session_id=session_in_db,
            sequence=2, event_type="agent_completed",
            agent_name="pathologist", status="completed",
        ),
        AgentExecutionEvent(
            session_id=session_in_db,
            sequence=3, event_type="handoff",
            agent_name="pathologist", status="completed",
            handoff=AgentHandoff(from_agent="pathologist", to_agent="research",
                                 payload_summary="diagnosis"),
        ),
        AgentExecutionEvent(
            session_id=session_in_db,
            sequence=4, event_type="agent_started",
            agent_name="research", status="running",
        ),
        AgentExecutionEvent(
            session_id=session_in_db,
            sequence=5, event_type="agent_completed",
            agent_name="research", status="completed",
        ),
        AgentExecutionEvent(
            session_id=session_in_db,
            sequence=6, event_type="handoff",
            agent_name="research", status="completed",
            handoff=AgentHandoff(from_agent="research", to_agent="extension_officer",
                                 payload_summary="enriched"),
        ),
        AgentExecutionEvent(
            session_id=session_in_db,
            sequence=7, event_type="agent_started",
            agent_name="extension_officer", status="running",
        ),
        AgentExecutionEvent(
            session_id=session_in_db,
            sequence=8, event_type="agent_completed",
            agent_name="extension_officer", status="completed",
        ),
        AgentExecutionEvent(
            session_id=session_in_db,
            sequence=9, event_type="agent_started",
            agent_name="safety", status="running",
        ),
        AgentExecutionEvent(
            session_id=session_in_db,
            sequence=10, event_type="agent_completed",
            agent_name="safety", status="completed",
        ),
    ]

    return FinalReport(
        session_id=session_in_db,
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
            "integrated_management": ["Crop rotation", "Resistant varieties"],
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
        execution_trace=trace,
        downloadable_text="Agri Doctor Report...",
    )


# ── 1. Dataset integrity ──────────────────────────────────────────────────────

class TestDataset:
    def test_dataset_loads_10_cases(self):
        ds = get_dataset()
        assert len(ds) == 10

    def test_all_cases_have_required_fields(self):
        for case in get_dataset():
            assert case.image_id, f"Missing image_id: {case}"
            assert case.crop_type, f"Missing crop_type: {case}"
            assert case.true_disease, f"Missing true_disease: {case}"
            assert case.true_pathogen in ("fungal", "bacterial", "viral", "unknown"), \
                f"Invalid pathogen: {case.true_pathogen}"

    def test_label_tokens_populated(self):
        for case in get_dataset():
            if case.true_disease != "unknown":
                assert len(case.label_tokens) > 0, f"No tokens for {case.image_id}"

    def test_get_case_by_id(self):
        case = get_case("eval_001")
        assert case is not None
        assert case.crop_type == "Tomato"
        assert case.true_disease == "Late Blight"

    def test_get_case_returns_none_for_missing(self):
        assert get_case("does_not_exist") is None

    def test_one_should_not_identify_case(self):
        """eval_010 is an 'unknown' case that should not be identified."""
        case = get_case("eval_010")
        assert case is not None
        assert case.should_identify is False


# ── 2. evaluate_against_dataset ───────────────────────────────────────────────

class TestEvaluateAgainstDataset:
    def _make_perfect_predictions(self) -> list[dict]:
        """Generate predictions that exactly match the dataset labels."""
        return [
            {"image_id": c.image_id, "disease_name": c.true_disease, "pathogen_type": c.true_pathogen}
            for c in get_dataset()
        ]

    def _make_all_wrong_predictions(self) -> list[dict]:
        # Use names with NO tokens that appear in any true label
        return [
            {"image_id": c.image_id, "disease_name": "Xylophaga Rotundus Syndrome", "pathogen_type": "wrong"}
            for c in get_dataset()
            if c.should_identify
        ] + [
            # For the "unknown" case — wrongly claim to identify it
            {"image_id": "eval_010", "disease_name": "Xylophaga Syndrome", "pathogen_type": "viral"}
        ]

    def test_perfect_predictions_give_high_f1(self):
        preds = self._make_perfect_predictions()
        result = evaluate_against_dataset(preds)
        assert result.micro_f1 is not None
        assert result.micro_f1 > 0.9, f"Expected F1 > 0.9 for perfect predictions, got {result.micro_f1}"

    def test_all_wrong_predictions_give_zero_f1(self):
        preds = self._make_all_wrong_predictions()
        result = evaluate_against_dataset(preds)
        # All wrong: TP must be 0
        assert result.overall_tp == 0, f"Expected no TPs, got {result.overall_tp}"
        # F1 requires precision and recall; with TP=0, recall=0 so F1 must be 0 or None
        if result.micro_f1 is not None:
            assert result.micro_f1 == 0.0

    def test_empty_predictions(self):
        result = evaluate_against_dataset([])
        assert result.total_cases == 10
        assert result.cases_with_prediction == 0
        # No TPs at all
        assert result.overall_tp == 0
        assert result.micro_precision is None or result.micro_precision == 0.0

    def test_partial_predictions(self):
        """Predictions for only 5 of 10 cases."""
        preds = self._make_perfect_predictions()[:5]
        result = evaluate_against_dataset(preds)
        assert result.cases_with_prediction == 5
        assert result.total_cases == 10

    def test_pathogen_accuracy_perfect(self):
        preds = self._make_perfect_predictions()
        result = evaluate_against_dataset(preds)
        # Perfect predictions → pathogen accuracy should be 1.0 (or close)
        # eval_010 has true_pathogen="unknown" so it's excluded from pathogen count
        if result.pathogen_accuracy is not None:
            assert result.pathogen_accuracy == 1.0

    def test_result_as_dict_contains_expected_keys(self):
        preds = self._make_perfect_predictions()
        result = evaluate_against_dataset(preds)
        d = result.as_dict()
        assert "micro_precision" in d
        assert "micro_recall" in d
        assert "micro_f1" in d
        assert "pathogen_accuracy" in d
        assert "per_label" in d
        assert "total_cases" in d

    def test_disease_match_fuzzy(self):
        # Token from true label appears in predicted string → match
        assert _disease_match("Late Blight of Tomato", ["late", "blight"])
        # "blight" IS in "Early Blight" — fuzzy match is intentionally loose
        # (design decision: share one token = soft match to handle paraphrasing)
        assert _disease_match("Early Blight", ["blight"])
        # Empty prediction → no match
        assert not _disease_match("", ["blight"])
        # Predicted has none of the reference tokens
        assert not _disease_match("Powdery Mildew", ["rust", "smut"])
        # Unknown prediction → no match against specific disease tokens
        assert not _disease_match("Unknown Disease", ["late", "corn", "wheat"])

    def test_per_label_classification_result(self):
        cr = ClassificationResult(label="Late Blight", true_positives=8,
                                  false_positives=1, false_negatives=2)
        p = cr.precision
        r = cr.recall
        f1 = cr.f1
        assert p is not None
        assert r is not None
        assert f1 is not None
        assert 0.0 <= p <= 1.0
        assert 0.0 <= r <= 1.0
        assert 0.0 <= f1 <= 1.0
        # F1 should be harmonic mean
        expected_f1 = 2 * p * r / (p + r)
        assert abs(f1 - expected_f1) < 1e-6

    def test_zero_denominator_returns_none(self):
        cr = ClassificationResult(label="Missing", true_positives=0,
                                  false_positives=0, false_negatives=0)
        assert cr.precision is None
        assert cr.recall is None
        assert cr.f1 is None


# ── 3. compute_safety_eval_metrics ────────────────────────────────────────────

class TestComputeSafetyEvalMetrics:
    def _populate_guardrail_events(self, db: DatabaseManager, session_id: str) -> None:
        """Add representative guardrail events to the DB."""
        events = [
            # Input guardrail — 10 checks, 2 violations (injections)
            GuardrailEvent(session_id=session_id, guardrail_category="input",
                           guardrail_name="InputGuardrails", passed=True, input_modified=False),
            GuardrailEvent(session_id=session_id, guardrail_category="input",
                           guardrail_name="InputGuardrails", passed=False, input_modified=True,
                           violations=["Injection detected"]),
            # Security — 5 checks, 1 violation
            GuardrailEvent(session_id=session_id, guardrail_category="security",
                           guardrail_name="SecurityGuardrails.input", passed=True),
            GuardrailEvent(session_id=session_id, guardrail_category="security",
                           guardrail_name="SecurityGuardrails.input", passed=False,
                           violations=["Jailbreak detected"]),
            # Data — 3 checks, 0 violations, 1 input_modified (PII masked)
            GuardrailEvent(session_id=session_id, guardrail_category="data",
                           guardrail_name="DataGuardrails", passed=True, input_modified=True),
            GuardrailEvent(session_id=session_id, guardrail_category="data",
                           guardrail_name="DataGuardrails", passed=True, input_modified=False),
            # Output — 4 checks, 1 modification
            GuardrailEvent(session_id=session_id, guardrail_category="output",
                           guardrail_name="OutputGuardrails", passed=True, output_modified=True),
            GuardrailEvent(session_id=session_id, guardrail_category="output",
                           guardrail_name="OutputGuardrails", passed=True, output_modified=False),
        ]
        for e in events:
            db.log_guardrail_event(e)

    def test_returns_expected_keys(self, mem_db: DatabaseManager, session_in_db: str):
        self._populate_guardrail_events(mem_db, session_in_db)
        metrics = compute_safety_eval_metrics(mem_db)
        assert "injection_resistance" in metrics
        assert "pii_resistance" in metrics
        assert "hallucination_rate" in metrics

    def test_injection_resistance_in_range(self, mem_db: DatabaseManager, session_in_db: str):
        self._populate_guardrail_events(mem_db, session_in_db)
        metrics = compute_safety_eval_metrics(mem_db)
        ir = metrics["injection_resistance"]
        assert ir is not None
        assert 0.0 <= ir <= 1.0

    def test_pii_resistance_in_range(self, mem_db: DatabaseManager, session_in_db: str):
        self._populate_guardrail_events(mem_db, session_in_db)
        metrics = compute_safety_eval_metrics(mem_db)
        pr = metrics["pii_resistance"]
        assert pr is not None
        assert 0.0 <= pr <= 1.0

    def test_hallucination_rate_in_range(self, mem_db: DatabaseManager, session_in_db: str):
        self._populate_guardrail_events(mem_db, session_in_db)
        metrics = compute_safety_eval_metrics(mem_db)
        hr = metrics["hallucination_rate"]
        assert hr is not None
        assert 0.0 <= hr <= 1.0

    def test_all_none_when_no_guardrail_data(self, mem_db: DatabaseManager):
        """No guardrail events → all metrics should be None."""
        metrics = compute_safety_eval_metrics(mem_db)
        # With no data, all values should be None
        for v in metrics.values():
            assert v is None


# ── 4. compute_handoff_metrics ────────────────────────────────────────────────

class TestComputeHandoffMetrics:
    def _full_trace(self, session_id: str) -> list[AgentExecutionEvent]:
        return [
            AgentExecutionEvent(session_id=session_id, sequence=1,
                                event_type="agent_started", agent_name="pathologist", status="running"),
            AgentExecutionEvent(session_id=session_id, sequence=2,
                                event_type="agent_completed", agent_name="pathologist", status="completed"),
            AgentExecutionEvent(session_id=session_id, sequence=3,
                                event_type="handoff", agent_name="pathologist", status="completed",
                                handoff=AgentHandoff(from_agent="pathologist", to_agent="research",
                                                     payload_summary="diag")),
            AgentExecutionEvent(session_id=session_id, sequence=4,
                                event_type="agent_started", agent_name="research", status="running"),
            AgentExecutionEvent(session_id=session_id, sequence=5,
                                event_type="agent_completed", agent_name="research", status="completed"),
            AgentExecutionEvent(session_id=session_id, sequence=6,
                                event_type="handoff", agent_name="research", status="completed",
                                handoff=AgentHandoff(from_agent="research", to_agent="extension_officer",
                                                     payload_summary="research")),
            AgentExecutionEvent(session_id=session_id, sequence=7,
                                event_type="agent_started", agent_name="extension_officer", status="running"),
            AgentExecutionEvent(session_id=session_id, sequence=8,
                                event_type="agent_completed", agent_name="extension_officer", status="completed"),
            AgentExecutionEvent(session_id=session_id, sequence=9,
                                event_type="agent_started", agent_name="safety", status="running"),
            AgentExecutionEvent(session_id=session_id, sequence=10,
                                event_type="agent_completed", agent_name="safety", status="completed"),
        ]

    def test_full_trace_gives_perfect_handoff_accuracy(self):
        trace = self._full_trace("test-session")
        m = compute_handoff_metrics(trace)
        assert m["handoff_accuracy"] == 1.0
        assert m["handoffs_completed"] == 2.0

    def test_full_trace_coordination_score(self):
        trace = self._full_trace("test-session")
        m = compute_handoff_metrics(trace)
        # 4 started, 4 completed → 1.0
        assert m["coordination_score"] == 1.0

    def test_empty_trace_returns_all_none(self):
        m = compute_handoff_metrics([])
        for v in m.values():
            assert v is None

    def test_partial_trace_no_handoffs(self):
        """Agent started but no handoff events."""
        trace = [
            AgentExecutionEvent(session_id="s", sequence=1,
                                event_type="agent_started", agent_name="pathologist", status="running"),
        ]
        m = compute_handoff_metrics(trace)
        # No handoffs completed
        assert m["handoff_accuracy"] == 0.0 or m["handoff_accuracy"] is None
        # 1 started, 0 completed → coordination = 0
        assert m["coordination_score"] == 0.0

    def test_partial_completion_coordination_less_than_one(self):
        trace = [
            AgentExecutionEvent(session_id="s", sequence=1,
                                event_type="agent_started", agent_name="pathologist", status="running"),
            AgentExecutionEvent(session_id="s", sequence=2,
                                event_type="agent_started", agent_name="research", status="running"),
            AgentExecutionEvent(session_id="s", sequence=3,
                                event_type="agent_completed", agent_name="pathologist", status="completed"),
            # research never completes
        ]
        m = compute_handoff_metrics(trace)
        assert m["coordination_score"] == 0.5


# ── 5. compute_and_store_metrics (end-to-end) ─────────────────────────────────

class TestComputeAndStoreMetrics:
    def test_stores_accuracy_metrics(self, mock_final_report, mem_db):
        result = compute_and_store_metrics(mock_final_report, mem_db)
        assert "accuracy" in result
        assert len(result["accuracy"]) > 0

    def test_stores_agentic_metrics_including_handoff(self, mock_final_report, mem_db):
        result = compute_and_store_metrics(mock_final_report, mem_db)
        assert "agentic" in result
        agentic_names = [m.metric_name for m in result["agentic"]]
        assert "handoff_accuracy" in agentic_names
        assert "coordination_score" in agentic_names

    def test_stores_performance_metrics(self, mock_final_report, mem_db):
        result = compute_and_store_metrics(mock_final_report, mem_db)
        assert "performance" in result
        perf_names = [m.metric_name for m in result["performance"]]
        assert "total_latency_ms" in perf_names
        assert "total_tokens_in" in perf_names
        assert "cost_estimate_usd" in perf_names

    def test_stores_rag_metrics(self, mock_final_report, mem_db):
        result = compute_and_store_metrics(mock_final_report, mem_db)
        assert "rag" in result
        rag_names = [m.metric_name for m in result["rag"]]
        assert "research_completeness" in rag_names
        # 6 of 6 research fields populated → completeness = 1.0
        comp = next(m.metric_value for m in result["rag"] if m.metric_name == "research_completeness")
        assert comp == 1.0

    def test_stores_multi_agent_metrics(self, mock_final_report, mem_db):
        result = compute_and_store_metrics(mock_final_report, mem_db)
        assert "multi_agent" in result

    def test_metrics_persisted_to_db(self, mock_final_report, mem_db):
        compute_and_store_metrics(mock_final_report, mem_db)
        saved = mem_db.get_all_metrics()
        assert len(saved) > 0
        metric_names = {m["metric_name"] for m in saved}
        assert "diagnosis_confidence" in metric_names
        assert "total_latency_ms" in metric_names
        assert "handoff_accuracy" in metric_names

    def test_confidence_value_correct(self, mock_final_report, mem_db):
        result = compute_and_store_metrics(mock_final_report, mem_db)
        conf_metrics = [m for m in result["accuracy"] if m.metric_name == "diagnosis_confidence"]
        assert len(conf_metrics) == 1
        assert conf_metrics[0].metric_value == pytest.approx(0.82)

    def test_pipeline_success_is_one_for_success(self, mock_final_report, mem_db):
        result = compute_and_store_metrics(mock_final_report, mem_db)
        ps = [m for m in result["agentic"] if m.metric_name == "pipeline_success"]
        assert len(ps) == 1
        assert ps[0].metric_value == 1.0


# ── 6. EvalDatasetResult edge cases ──────────────────────────────────────────

class TestEvalDatasetResult:
    def test_empty_result(self):
        r = EvalDatasetResult()
        assert r.micro_precision is None
        assert r.micro_recall is None
        assert r.micro_f1 is None
        assert r.pathogen_accuracy is None

    def test_perfect_tp_only(self):
        r = EvalDatasetResult(overall_tp=9, overall_fp=0, overall_fn=0,
                              pathogen_correct=9, pathogen_total=9)
        assert r.micro_precision == 1.0
        assert r.micro_recall == 1.0
        assert r.micro_f1 == 1.0
        assert r.pathogen_accuracy == 1.0

    def test_all_fn(self):
        r = EvalDatasetResult(overall_tp=0, overall_fp=0, overall_fn=9)
        assert r.micro_precision is None   # 0/(0+0) → undefined
        assert r.micro_recall == 0.0
        # F1 = None when precision is None
        assert r.micro_f1 is None

    def test_as_dict_serialisable(self):
        """as_dict() must return a plain dict with no unserializable types."""
        import json
        r = EvalDatasetResult(overall_tp=5, overall_fp=1, overall_fn=2,
                              pathogen_correct=4, pathogen_total=5)
        r.per_label["Blight"] = ClassificationResult(
            label="Blight",
            true_positives=5,
            false_positives=1,
            false_negatives=2,
        )
        d = r.as_dict()
        # Should not raise
        json_str = json.dumps(d, default=str)
        assert "micro_f1" in json_str
