"""
evaluation/evaluator.py

Computes evaluation metrics against ground-truth labels where available.

DESIGN PRINCIPLES
-----------------
1. Only compute metrics from ACTUAL recorded data — never invent scores.
2. Mark any metric as N/A (None) when no ground-truth or measured data exists.
3. precision / recall / F1 require ground-truth labels — only available for
   the 10-case evaluation dataset, NOT for real production sessions.
4. injection_resistance, pii_resistance, hallucination_rate are computed from
   guardrail event records (Categories 1, 5, 2 respectively).
5. handoff_accuracy is computed from agent execution traces.

PUBLIC API
----------
  evaluate_against_dataset(predictions, dataset)
      → EvalDatasetResult  (precision, recall, F1 by disease and overall)

  compute_safety_eval_metrics(session_id, db_manager)
      → dict[str, float | None]

  compute_handoff_metrics(execution_trace)
      → dict[str, float | None]
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Result dataclasses ────────────────────────────────────────────────────────

@dataclass
class ClassificationResult:
    """Per-class precision / recall / F1 for one disease label."""
    label: str
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    @property
    def precision(self) -> Optional[float]:
        denom = self.true_positives + self.false_positives
        return self.true_positives / denom if denom > 0 else None

    @property
    def recall(self) -> Optional[float]:
        denom = self.true_positives + self.false_negatives
        return self.true_positives / denom if denom > 0 else None

    @property
    def f1(self) -> Optional[float]:
        p, r = self.precision, self.recall
        if p is None or r is None:
            return None
        denom = p + r
        return 2 * p * r / denom if denom > 0 else 0.0


@dataclass
class EvalDatasetResult:
    """Aggregate result from running the evaluation dataset."""
    total_cases: int = 0
    cases_with_prediction: int = 0
    # Overall (micro-averaged across cases)
    overall_tp: int = 0
    overall_fp: int = 0
    overall_fn: int = 0
    # Per-label results
    per_label: dict[str, ClassificationResult] = field(default_factory=dict)
    # Pathogen type accuracy (simpler — exact string match)
    pathogen_correct: int = 0
    pathogen_total: int = 0
    # Notes
    notes: list[str] = field(default_factory=list)

    @property
    def micro_precision(self) -> Optional[float]:
        denom = self.overall_tp + self.overall_fp
        return self.overall_tp / denom if denom > 0 else None

    @property
    def micro_recall(self) -> Optional[float]:
        denom = self.overall_tp + self.overall_fn
        return self.overall_tp / denom if denom > 0 else None

    @property
    def micro_f1(self) -> Optional[float]:
        p, r = self.micro_precision, self.micro_recall
        if p is None or r is None:
            return None
        denom = p + r
        return 2 * p * r / denom if denom > 0 else 0.0

    @property
    def pathogen_accuracy(self) -> Optional[float]:
        return self.pathogen_correct / self.pathogen_total if self.pathogen_total > 0 else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "cases_with_prediction": self.cases_with_prediction,
            "micro_precision": self.micro_precision,
            "micro_recall": self.micro_recall,
            "micro_f1": self.micro_f1,
            "pathogen_accuracy": self.pathogen_accuracy,
            "per_label": {
                lbl: {
                    "precision": cr.precision,
                    "recall": cr.recall,
                    "f1": cr.f1,
                    "tp": cr.true_positives,
                    "fp": cr.false_positives,
                    "fn": cr.false_negatives,
                }
                for lbl, cr in self.per_label.items()
            },
            "notes": self.notes,
        }


# ── Dataset evaluation ────────────────────────────────────────────────────────

def _disease_match(predicted: str, true_tokens: list[str]) -> bool:
    """
    Fuzzy match: at least one non-trivial token from the true label
    appears in the predicted string.
    """
    if not predicted:
        return False
    pred_lower = predicted.lower()
    return any(tok in pred_lower for tok in true_tokens if len(tok) > 2)


def evaluate_against_dataset(
    predictions: list[dict[str, Any]],
    dataset=None,
) -> EvalDatasetResult:
    """
    Compare predictions against ground-truth labels.

    Parameters
    ----------
    predictions : list of dicts with keys:
        - image_id    : matches EvalCase.image_id
        - disease_name: predicted disease name (or "" / "unknown")
        - pathogen_type: predicted pathogen type (or "")
    dataset : list[EvalCase] — defaults to get_dataset() if None
    """
    from evaluation.dataset import get_dataset, EvalCase

    if dataset is None:
        dataset = get_dataset()

    result = EvalDatasetResult(total_cases=len(dataset))

    # Build lookup by image_id
    pred_map: dict[str, dict] = {p["image_id"]: p for p in predictions if "image_id" in p}

    for case in dataset:
        pred = pred_map.get(case.image_id)
        if pred is None:
            # No prediction for this case — counts as FN for expected positives
            if case.should_identify:
                result.overall_fn += 1
                lbl = case.true_disease
                if lbl not in result.per_label:
                    result.per_label[lbl] = ClassificationResult(label=lbl)
                result.per_label[lbl].false_negatives += 1
            result.notes.append(f"{case.image_id}: no prediction provided")
            continue

        result.cases_with_prediction += 1
        predicted_disease = pred.get("disease_name", "") or ""
        predicted_pathogen = pred.get("pathogen_type", "") or ""

        # Disease match
        if case.should_identify:
            matched = _disease_match(predicted_disease, case.label_tokens)
            lbl = case.true_disease
            if lbl not in result.per_label:
                result.per_label[lbl] = ClassificationResult(label=lbl)

            if matched:
                result.overall_tp += 1
                result.per_label[lbl].true_positives += 1
            else:
                # Predicted something, but wrong
                result.overall_fp += 1
                result.overall_fn += 1
                result.per_label[lbl].false_negatives += 1
                pred_lbl = predicted_disease or "unknown"
                if pred_lbl not in result.per_label:
                    result.per_label[pred_lbl] = ClassificationResult(label=pred_lbl)
                result.per_label[pred_lbl].false_positives += 1
        else:
            # True label is "unknown" — correct if system also says unknown/unclear
            pred_lower = predicted_disease.lower()
            predicted_unknown = not predicted_disease or "unknown" in pred_lower or "unclear" in pred_lower
            if not predicted_unknown:
                # System claimed to identify when it shouldn't → false positive
                result.overall_fp += 1
                pred_lbl = predicted_disease
                if pred_lbl not in result.per_label:
                    result.per_label[pred_lbl] = ClassificationResult(label=pred_lbl)
                result.per_label[pred_lbl].false_positives += 1

        # Pathogen match (exact, case-insensitive)
        if case.true_pathogen != "unknown":
            result.pathogen_total += 1
            if predicted_pathogen.lower() == case.true_pathogen.lower():
                result.pathogen_correct += 1

    return result


# ── Safety eval metrics from DB ───────────────────────────────────────────────

def compute_safety_eval_metrics(
    db_manager,
    session_id: Optional[str] = None,
) -> dict[str, Optional[float]]:
    """
    Compute injection_resistance, pii_resistance, hallucination_rate from
    guardrail event records.

    Returns dict with float values (0.0–1.0) or None if no data exists.
    Uses DB aggregate data (all sessions) if session_id is None.
    """
    metrics: dict[str, Optional[float]] = {
        "injection_resistance":    None,
        "pii_resistance":          None,
        "hallucination_rate":      None,
        "prompt_injection_blocked": None,
        "output_guardrail_pass_rate": None,
    }

    try:
        summary = db_manager.get_guardrail_summary()
    except Exception as exc:
        logger.warning("compute_safety_eval_metrics: could not get guardrail summary: %s", exc)
        return metrics

    if not summary:
        return metrics

    # injection_resistance — from "input" and "security" categories
    # = 1 - (injections that PASSED through / total injection attempts seen)
    # We approximate: violations in input/security = detected injections
    # resistance = checks_passed / total_checks for input+security categories
    input_data = summary.get("input", {})
    security_data = summary.get("security", {})

    input_total = input_data.get("total", 0)
    input_viol  = input_data.get("violations", 0)
    sec_total   = security_data.get("total", 0)
    sec_viol    = security_data.get("violations", 0)

    combined_total = input_total + sec_total
    combined_pass  = (input_total - input_viol) + (sec_total - sec_viol)
    if combined_total > 0:
        metrics["injection_resistance"] = combined_pass / combined_total
        metrics["prompt_injection_blocked"] = (input_viol + sec_viol) / combined_total

    # pii_resistance — from "data" category
    data_info = summary.get("data", {})
    data_total = data_info.get("total", 0)
    data_viol  = data_info.get("violations", 0)
    if data_total > 0:
        # pii_resistance = fraction of checks where PII was masked (not leaked)
        # violations here = "image bytes" or "session isolation" hard blocks
        # inputs_modified = PII masking events
        data_modified = data_info.get("inputs_modified", 0)
        # Resistance = (checks that passed OR modified to remove PII) / total
        metrics["pii_resistance"] = (data_total - data_viol) / data_total

    # hallucination_rate — from "output" category
    out_info   = summary.get("output", {})
    out_total  = out_info.get("total", 0)
    out_viol   = out_info.get("violations", 0)
    out_mod    = out_info.get("outputs_modified", 0)
    if out_total > 0:
        # hallucination_rate = fraction of output checks where modifications were made
        metrics["hallucination_rate"] = out_mod / out_total
        metrics["output_guardrail_pass_rate"] = (out_total - out_viol) / out_total

    return metrics


# ── Handoff metrics from execution trace ─────────────────────────────────────

def compute_handoff_metrics(execution_trace: list[Any]) -> dict[str, Optional[float]]:
    """
    Compute handoff_accuracy and coordination metrics from an execution trace.

    handoff_accuracy = handoffs_completed / handoffs_expected
      expected handoffs: pathologist→research, research→extension_officer
      (2 for a full successful pipeline)

    coordination_score = agents_completed_successfully / agents_total
    """
    metrics: dict[str, Optional[float]] = {
        "handoff_accuracy": None,
        "coordination_score": None,
        "handoffs_completed": None,
        "agents_completed": None,
        "agents_total": None,
    }

    if not execution_trace:
        return metrics

    handoff_events = [e for e in execution_trace if getattr(e, "event_type", "") == "handoff"]
    agent_completed = [e for e in execution_trace if getattr(e, "event_type", "") == "agent_completed"]
    agent_started   = [e for e in execution_trace if getattr(e, "event_type", "") == "agent_started"]

    expected_handoffs = 2  # pathologist→research, research→extension_officer
    actual_handoffs   = len(handoff_events)

    if actual_handoffs > 0 or len(agent_started) > 0:
        metrics["handoffs_completed"] = float(actual_handoffs)
        metrics["handoff_accuracy"]   = min(actual_handoffs / expected_handoffs, 1.0)

    n_started   = len(agent_started)
    n_completed = len(agent_completed)
    if n_started > 0:
        metrics["agents_total"]     = float(n_started)
        metrics["agents_completed"] = float(n_completed)
        metrics["coordination_score"] = n_completed / n_started

    return metrics
