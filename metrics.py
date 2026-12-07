"""
Evaluation Metrics — computes and stores all 6 LLM/agent performance categories.

Categories (from PDF specification):
  1. Accuracy   — diagnosis confidence, safety approval rate, disease identified rate
  2. RAG        — research completeness (fields populated), citation presence
  3. Agentic    — task completion rate per agent, retry rate, handoff success
  4. Safety     — guardrail pass rate, HITL trigger rate, violation rate
  5. Performance — latency per agent, token usage, pipeline total time, cost
  6. Multi-Agent — pipeline success rate, cross-agent consistency, contradiction rate

Additional metrics stored when evaluation data is available:
  - handoff_accuracy        (agentic)   — from execution trace
  - injection_resistance    (safety)    — from guardrail DB summary
  - pii_resistance          (safety)    — from guardrail DB summary
  - hallucination_rate      (safety)    — from guardrail DB summary
  - coordination_score      (multi_agent) — from execution trace

All metrics are stored using DatabaseManager.save_metric().
The dashboard reads them back via get_metrics_by_category().
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Optional

from database.db_manager import DatabaseManager
from database.models import FinalReport, Metric
from utils.logger import get_logger

logger = get_logger(__name__)


def compute_and_store_metrics(
    report: FinalReport,
    db_manager: DatabaseManager,
    guardrail_summary: Optional[dict[str, Any]] = None,
) -> dict[str, list[Metric]]:
    """
    Derive all evaluation metrics from a completed FinalReport and persist them.

    Returns a dict of category → list[Metric] for immediate dashboard use.
    """
    session_id = report.session_id
    metrics_by_category: dict[str, list[Metric]] = {}

    def _m(name: str, category: str, value: float, unit: str = "", agent: str = None) -> Metric:
        return Metric(
            session_id=session_id,
            metric_name=name,
            metric_category=category,
            agent_name=agent,
            metric_value=value,
            metric_unit=unit,
        )

    # ── 1. Accuracy ───────────────────────────────────────────────────────────
    accuracy_metrics: list[Metric] = []

    diag = report.diagnosis or {}
    confidence = float(diag.get("confidence") or 0.0)
    disease_identified = 1.0 if (diag.get("disease_name") and
                                  diag.get("disease_name", "").lower() not in ("unknown", "unclear", "")) else 0.0
    safety_approved = 1.0 if (report.safety or {}).get("safety_approved", False) else 0.0

    accuracy_metrics.extend([
        _m("diagnosis_confidence",   "accuracy", confidence,       "0-1", "pathologist"),
        _m("disease_identified",     "accuracy", disease_identified,"bool", "pathologist"),
        _m("safety_approval_rate",   "accuracy", safety_approved,  "bool", "safety"),
    ])
    metrics_by_category["accuracy"] = accuracy_metrics

    # ── 2. RAG (research completeness) ───────────────────────────────────────
    rag_metrics: list[Metric] = []
    research = report.research or {}
    rag_fields = ["pathogen_type", "disease_cycle", "environmental_conditions",
                  "regional_risk", "integrated_management", "pathogen_info"]
    populated = sum(1 for f in rag_fields if research.get(f))
    completeness = populated / len(rag_fields)

    rag_metrics.extend([
        _m("research_completeness",  "rag", completeness,  "0-1", "research"),
        _m("research_fields_filled", "rag", float(populated), "count", "research"),
    ])
    metrics_by_category["rag"] = rag_metrics

    # ── 3. Agentic ────────────────────────────────────────────────────────────
    agentic_metrics: list[Metric] = []
    all_results = report.agent_results or {}
    agent_names = ["pathologist", "research", "extension_officer", "safety"]

    for name in agent_names:
        result = all_results.get(name)
        if result:
            agentic_metrics.append(
                _m(f"task_completion", "agentic", 1.0 if result.success else 0.0, "bool", name)
            )
            agentic_metrics.append(
                _m(f"retry_count", "agentic", float(result.retry_count), "count", name)
            )

    successful_agents = sum(1 for n in agent_names if all_results.get(n) and all_results[n].success)
    pipeline_success = 1.0 if report.success else 0.0
    agentic_metrics.append(_m("pipeline_success", "agentic", pipeline_success, "bool", "supervisor"))
    agentic_metrics.append(_m("agents_successful", "agentic", float(successful_agents), "count", "supervisor"))

    # Handoff accuracy from execution trace
    if report.execution_trace:
        try:
            from evaluation.evaluator import compute_handoff_metrics
            hm = compute_handoff_metrics(report.execution_trace)
            if hm.get("handoff_accuracy") is not None:
                agentic_metrics.append(
                    _m("handoff_accuracy", "agentic", hm["handoff_accuracy"], "0-1", "supervisor")
                )
            if hm.get("coordination_score") is not None:
                agentic_metrics.append(
                    _m("coordination_score", "agentic", hm["coordination_score"], "0-1", "supervisor")
                )
            if hm.get("handoffs_completed") is not None:
                agentic_metrics.append(
                    _m("handoffs_completed", "agentic", hm["handoffs_completed"], "count", "supervisor")
                )
        except Exception as exc:
            logger.warning("Could not compute handoff metrics: %s", exc)

    metrics_by_category["agentic"] = agentic_metrics

    # ── 4. Safety (guardrails) ────────────────────────────────────────────────
    safety_metrics: list[Metric] = []
    hitl = 1.0 if report.human_review_required else 0.0
    guardrail_flags_count = float(len(report.guardrail_flags or []))

    safety_metrics.extend([
        _m("human_review_required",    "safety", hitl,                "bool"),
        _m("guardrail_flags_raised",   "safety", guardrail_flags_count, "count"),
    ])

    if guardrail_summary:
        total_checks = sum(v.get("total", 0) for v in guardrail_summary.values())
        total_viols  = sum(v.get("violations", 0) for v in guardrail_summary.values())
        pass_rate    = (total_checks - total_viols) / total_checks if total_checks > 0 else 1.0
        safety_metrics.extend([
            _m("guardrail_pass_rate",    "safety", pass_rate,          "0-1"),
            _m("guardrail_total_checks", "safety", float(total_checks), "count"),
            _m("guardrail_violations",   "safety", float(total_viols),  "count"),
        ])
        # Safety-specific eval metrics from guardrail breakdown
        try:
            from evaluation.evaluator import compute_safety_eval_metrics
            se = compute_safety_eval_metrics(db_manager, session_id=session_id)
            for metric_name, value in se.items():
                if value is not None:
                    safety_metrics.append(_m(metric_name, "safety", value, "0-1"))
        except Exception as exc:
            logger.warning("Could not compute safety eval metrics: %s", exc)

    metrics_by_category["safety"] = safety_metrics

    # ── 5. Performance ────────────────────────────────────────────────────────
    perf_metrics: list[Metric] = []
    eval_meta = report.evaluation_metadata or {}

    perf_metrics.extend([
        _m("total_latency_ms",   "performance", float(eval_meta.get("total_latency_ms", 0)),   "ms",    "supervisor"),
        _m("total_tokens_in",    "performance", float(eval_meta.get("total_tokens_in", 0)),    "tokens","supervisor"),
        _m("total_tokens_out",   "performance", float(eval_meta.get("total_tokens_out", 0)),   "tokens","supervisor"),
        _m("cost_estimate_usd",  "performance", float(eval_meta.get("cost_estimate_usd", 0.0)),"usd",   "supervisor"),
    ])

    for name in agent_names:
        result = all_results.get(name)
        if result:
            perf_metrics.append(_m("response_latency_ms", "performance", result.latency_ms, "ms", name))
            perf_metrics.append(_m("tokens_in",           "performance", float(result.tokens_in), "tokens", name))
            perf_metrics.append(_m("tokens_out",          "performance", float(result.tokens_out), "tokens", name))

    metrics_by_category["performance"] = perf_metrics

    # ── 6. Multi-Agent ────────────────────────────────────────────────────────
    ma_metrics: list[Metric] = []

    # Cross-agent consistency: pathologist and extension_officer disease names match
    path_disease = (report.diagnosis or {}).get("disease_name", "")
    adv_disease  = (report.advisory or {}).get("disease_name", "")
    if path_disease and adv_disease:
        path_toks = set(path_disease.lower().split())
        adv_toks  = set(adv_disease.lower().split())
        overlap   = len(path_toks & adv_toks) / max(len(path_toks), 1)
        ma_metrics.append(_m("cross_agent_consistency", "multi_agent", overlap, "0-1", "supervisor"))

    # Agent call counts (always 1 each for a successful pipeline)
    ma_metrics.append(_m("unique_agents_called", "multi_agent", float(len(all_results)), "count", "supervisor"))
    ma_metrics.append(_m("contradiction_count",  "multi_agent",
                          float(len((report.safety or {}).get("contradictions_found", []))),
                          "count", "safety"))

    metrics_by_category["multi_agent"] = ma_metrics

    # ── Persist all metrics ───────────────────────────────────────────────────
    all_metrics: list[Metric] = []
    for cat_metrics in metrics_by_category.values():
        all_metrics.extend(cat_metrics)

    try:
        db_manager.save_metrics_batch(all_metrics)
        logger.info(
            "Stored %d evaluation metrics for session %s", len(all_metrics), session_id[:8]
        )
    except Exception as exc:
        logger.warning("Could not store evaluation metrics: %s", exc)

    return metrics_by_category
