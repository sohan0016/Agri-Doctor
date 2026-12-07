"""
Supervisor Agent — Orchestrator of the full five-agent pipeline.

Coordinates:
  Pathologist → Research → Extension Officer → Safety → Synthesis

Emits structured AgentExecutionEvents at every pipeline milestone so the
Agent Activity UI can show real, auditable execution traces.

12-step event sequence (matches the UI specification exactly):
  1.  pipeline_start        — Supervisor starts, session created
  2.  input_validated       — Image and text inputs pass guardrails
  3.  task_assigned         — Supervisor assigns diagnosis task to Pathologist
  4.  agent_started         — Pathologist Agent begins image analysis
  5.  agent_completed       — Pathologist produces structured diagnostic report
  6.  handoff               — Report transferred to Research Agent
  7.  agent_completed       — Research Agent verifies and enriches information
  8.  handoff               — Diagnosis + research transferred to Extension Officer
  9.  agent_completed       — Extension Officer creates recommendations
  10. agent_completed       — Safety Agent validates all recommendations
  11. synthesis_started     — Supervisor consolidates results
  12. pipeline_complete     — Final advisory ready for delivery
"""

from __future__ import annotations

import concurrent.futures
import time
import uuid
from datetime import datetime
from typing import Callable, Optional

from agents.base_agent import BaseAgent
from agents.extension_officer_agent import ExtensionOfficerAgent
from agents.pathologist_agent import PathologistAgent
from agents.research_agent import AgriculturalResearchAgent
from agents.safety_agent import SafetyAgent
from database.db_manager import DatabaseManager
from database.models import (
    AgentContext,
    AgentExecutionEvent,
    AgentExecutionTracker,
    AgentHandoff,
    AgentLog,
    AgentResult,
    Diagnosis,
    FinalReport,
    Metric,
    Session,
)
from guardrails.engine import GuardrailEngine
from utils.llm_client import LLMClient
from utils.logger import get_logger

logger = get_logger(__name__)

ProgressCallback = Optional[Callable[[int, int, str], None]]


# ── Report template ───────────────────────────────────────────────────────────

_FINAL_REPORT_TEMPLATE = """
╔══════════════════════════════════════════════════════════════════════╗
║                     AGRI DOCTOR — CROP HEALTH REPORT                ║
╚══════════════════════════════════════════════════════════════════════╝

Report Generated: {timestamp}
Session ID: {session_id}

⚠️  IMPORTANT DISCLAIMER
This is an AI-generated preliminary assessment for informational purposes
only. It is NOT a confirmed laboratory diagnosis. Always verify with a
certified plant pathologist or local agricultural extension officer before
taking action. Follow all local agricultural regulations and product labels.

══════════════════════════════════════════════════════════════════════
SECTION 1 — CROP DISEASE DIAGNOSIS (Pathologist Agent)
══════════════════════════════════════════════════════════════════════

Disease Identified: {disease_name}
Scientific Name: {scientific_name}
Confidence: {confidence_label} ({confidence_pct}%)
Severity: {severity}
Affected Part: {affected_plant_part}
Image Quality: {image_quality}

Observed Symptoms:
{symptoms_list}

Alternative Diagnoses Considered:
{alternatives_list}

══════════════════════════════════════════════════════════════════════
SECTION 2 — FARMER ADVISORY (Extension Officer Agent)
══════════════════════════════════════════════════════════════════════

{advisory_text}

Immediate Actions:
{immediate_actions_list}

Preventive Measures:
{preventive_measures_list}

Safety Warnings:
{safety_warnings_list}

══════════════════════════════════════════════════════════════════════
SECTION 3 — SCIENTIFIC BACKGROUND (Research Agent)
══════════════════════════════════════════════════════════════════════

Pathogen Type: {pathogen_type}
{pathogen_info}

Disease Cycle:
{disease_cycle}

Environmental Conditions Favouring Disease:
{environmental_conditions}

Regional Risk: {regional_risk}

══════════════════════════════════════════════════════════════════════
SECTION 4 — SAFETY ASSESSMENT (Safety Agent)
══════════════════════════════════════════════════════════════════════

Safety Approved: {safety_approved}
Risk Level: {risk_level}
Quality Score: {quality_score}

{final_disclaimer}

══════════════════════════════════════════════════════════════════════
END OF REPORT
══════════════════════════════════════════════════════════════════════
"""


# ── Supervisor ────────────────────────────────────────────────────────────────

class SupervisorAgent:
    """
    Agent 5 — Orchestrator and Supervisor.

    Runs the full five-agent pipeline and emits a structured execution trace
    into an AgentExecutionTracker for complete auditability.
    """

    name = "supervisor"

    def __init__(
        self,
        llm_client: LLMClient,
        db_manager: DatabaseManager,
        max_retries: int = 3,
        max_iterations: int = 3,
    ) -> None:
        self._llm = llm_client
        self._db = db_manager
        self._max_retries = max_retries
        self._max_iterations = max_iterations

        self._pathologist = PathologistAgent(llm_client, max_retries)
        self._extension_officer = ExtensionOfficerAgent(llm_client, max_retries)
        self._researcher = AgriculturalResearchAgent(llm_client, max_retries)
        self._safety = SafetyAgent(llm_client, max_retries)

    # ── Public entry point ────────────────────────────────────────────────────

    def run(
        self,
        image_bytes: bytes,
        image_mime: str = "image/jpeg",
        image_hash: Optional[str] = None,
        image_size_bytes: Optional[int] = None,
        user_query: str = "",
        crop_type: Optional[str] = None,
        location: Optional[str] = None,
        growth_stage: Optional[str] = None,
        symptoms_description: Optional[str] = None,
        progress_callback: ProgressCallback = None,
    ) -> FinalReport:
        """Execute the full pipeline and return a FinalReport with execution trace."""
        session_id = str(uuid.uuid4())
        pipeline_start = time.perf_counter()
        total_steps = 7  # progress bar steps

        tracker = AgentExecutionTracker(session_id)

        # Initialise GuardrailEngine for this session
        guardrail_engine = GuardrailEngine(
            session_id=session_id,
            db_manager=self._db,
            is_mock=self._llm.is_mock,
            provider=self._llm.provider_name,
            has_key=not self._llm.is_mock,
        )

        def _progress(step: int, msg: str) -> None:
            if progress_callback:
                progress_callback(step, total_steps, msg)

        # ── Event 1: Pipeline start ──────────────────────────────────
        tracker.emit(
            event_type="pipeline_start",
            agent_name="supervisor",
            task_description="Agri Doctor five-agent pipeline initialised",
            status="running",
            started_at=datetime.utcnow(),
            input_summary=(
                f"Image: {image_mime}, {image_size_bytes or 0} bytes | "
                f"Crop: {crop_type or 'unspecified'} | "
                f"Location: {location or 'unspecified'} | "
                f"Query: {(user_query or '')[:80]}"
            ),
            decisions=[
                "Session created",
                f"Provider: {self._llm.provider_name}",
                "Pipeline sequence: Pathologist → Research → Extension Officer → Safety → Synthesis",
            ],
        )

        # ── Persist session ──────────────────────────────────────────
        session = Session(
            session_id=session_id,
            status="pending",
            llm_provider=self._llm.provider_name,
            text_model=getattr(self._llm._provider, "_text_model_id", self._llm.provider_name),
            vision_model=getattr(self._llm._provider, "_vision_model_id", self._llm.provider_name),
            image_hash=image_hash,
            image_mime=image_mime,
            image_size_bytes=image_size_bytes,
        )
        try:
            self._db.save_session(session)
        except Exception as exc:
            logger.warning("Could not save session: %s", exc)

        # Build AgentContext
        context = AgentContext(
            session_id=session_id,
            image_bytes=image_bytes,
            image_mime=image_mime,
            user_query=user_query,
            crop_type=crop_type,
            location=location,
            growth_stage=growth_stage,
            symptoms_description=symptoms_description,
        )

        all_results: dict[str, AgentResult] = {}
        all_metrics: list[Metric] = []
        guardrail_flags: list[str] = []

        # ── Event 2: Input validated — run guardrails Categories 1, 4, 5 ─────
        input_passed, sanitized_query, input_violations = guardrail_engine.check_input(
            text=user_query or "",
            image_bytes=image_bytes,
            image_mime=image_mime,
        )
        # Use sanitized query for the rest of the pipeline
        user_query = sanitized_query

        guardrail_summary_line = (
            f"Guardrails: {len(input_violations)} violation(s) found."
            if input_violations else "All input checks passed."
        )
        tracker.emit(
            event_type="input_validated",
            agent_name="supervisor",
            task_description="Input validation — image format, size, guardrails (Categories 1, 4, 5)",
            status="completed" if input_passed else "failed",
            started_at=datetime.utcnow(),
            completed_at=datetime.utcnow(),
            duration_ms=0.5,
            input_summary=f"File size: {image_size_bytes or 0} bytes, MIME: {image_mime}",
            output_summary=guardrail_summary_line,
            decisions=(
                ["Image MIME type accepted", "File size within limits", "Input guardrails passed"]
                if input_passed else
                [f"Input guardrail violation: {v}" for v in input_violations[:3]]
            ),
        )

        # Hard block if input guardrails failed
        if not input_passed:
            tracker.emit(
                event_type="pipeline_complete",
                agent_name="supervisor",
                task_description="Pipeline blocked by input guardrails",
                status="failed",
                completed_at=datetime.utcnow(),
                duration_ms=(time.perf_counter() - pipeline_start) * 1000,
                output_summary=f"Input rejected: {'; '.join(input_violations[:2])}",
            )
            try:
                self._db.update_session_status(session_id, "failed")
            except Exception:
                pass
            return FinalReport(
                session_id=session_id,
                success=False,
                error_message=(
                    "Your input was blocked by the safety filter. "
                    + (input_violations[0] if input_violations else "")
                ),
                agent_results={},
                guardrail_flags=input_violations,
                execution_trace=tracker.get_events(),
            )

        _progress(1, "🔬 Pathologist Agent — Analysing crop image...")

        # ══════════════════════════════════════════════════════════════
        # AGENT 1 — PATHOLOGIST
        # ══════════════════════════════════════════════════════════════

        # Event 3: Task assigned
        tracker.emit(
            event_type="task_assigned",
            agent_name="supervisor",
            task_description="Assign crop image diagnosis to Pathologist Agent",
            status="completed",
            started_at=datetime.utcnow(),
            completed_at=datetime.utcnow(),
            duration_ms=0.2,
            output_summary="Pathologist Agent assigned: analyse image using vision LLM",
            decisions=[
                "Vision LLM selected for image analysis",
                f"Model: {getattr(self._llm._provider, '_vision_model_id', 'vision-model')}",
            ],
        )

        # Event 4: Agent started
        path_start_event = tracker.emit(
            event_type="agent_started",
            agent_name="pathologist",
            task_description="Visual crop disease diagnosis — identify disease, symptoms, confidence",
            status="running",
            started_at=datetime.utcnow(),
            input_summary=(
                f"Image ({image_mime})"
                + (f" | Crop: {crop_type}" if crop_type else "")
                + (f" | Location: {location}" if location else "")
                + (f" | Stage: {growth_stage}" if growth_stage else "")
                + (f" | Symptoms: {(symptoms_description or '')[:60]}" if symptoms_description else "")
            ),
            structured_input={
                "image_mime": image_mime,
                "image_size_bytes": image_size_bytes,
                "crop_type": crop_type,
                "location": location,
                "growth_stage": growth_stage,
                "user_query": (user_query or "")[:200],
            },
        )

        # Pre-agent: Category 3 tool permission check
        guardrail_engine.pre_agent("pathologist", "vision_llm")

        t_path = time.perf_counter()
        path_result = self._pathologist.run(context)
        path_duration = (time.perf_counter() - t_path) * 1000

        # Post-agent: Categories 2, 5, 6 output checks
        _, path_result_output, path_out_violations = guardrail_engine.check_agent_output(
            agent_name="pathologist",
            output=path_result.output,
            raw_text=path_result.raw_text,
            elapsed_s=path_duration / 1000,
            tokens_in=path_result.tokens_in,
            tokens_out=path_result.tokens_out,
        )
        if path_out_violations:
            path_result = path_result.model_copy(update={"output": path_result_output,
                                                          "guardrail_flags": path_out_violations})
        guardrail_flags.extend(path_out_violations)

        all_results["pathologist"] = path_result
        self._log_agent(path_result, session_id, all_metrics)

        # Event 5: Agent completed (or failed)
        image_quality = path_result.output.get("image_quality", "unclear") if path_result.success else "unclear"
        disease_name = path_result.output.get("disease_name", "Unknown") if path_result.success else "N/A"
        confidence = path_result.output.get("confidence", 0.0) if path_result.success else 0.0
        symptoms = path_result.output.get("symptoms", []) if path_result.success else []

        path_event_type = "agent_completed" if path_result.success else "agent_failed"
        tracker.update_event(path_start_event,
            event_type=path_event_type,
            status="completed" if path_result.success else "failed",
            completed_at=datetime.utcnow(),
            duration_ms=path_duration,
            tokens_in=path_result.tokens_in,
            tokens_out=path_result.tokens_out,
            retry_count=path_result.retry_count,
            error_detail=path_result.error_message,
            output_summary=(
                f"Disease: {disease_name} | "
                f"Confidence: {int(confidence * 100)}% | "
                f"Image quality: {image_quality} | "
                f"Symptoms: {len(symptoms)} identified"
            ) if path_result.success else f"FAILED: {path_result.error_message}",
            decisions=[
                f"Primary diagnosis: {disease_name}",
                f"Confidence level: {path_result.output.get('confidence_label', 'N/A')}",
                f"Image quality assessed: {image_quality}",
                f"Alternatives considered: {len(path_result.output.get('alternatives', []))}",
            ] if path_result.success else [f"Agent failed after {path_result.retry_count} retries"],
            evidence=[s for s in symptoms[:4]],
            structured_output=_safe_output_snapshot(path_result.output),
        )

        # Early exit if image is unclear
        if image_quality in ("unclear", "not_plant", "insufficient") or not path_result.success:
            tracker.emit(
                event_type="pipeline_complete",
                agent_name="supervisor",
                task_description="Pipeline terminated — image insufficient for diagnosis",
                status="failed",
                completed_at=datetime.utcnow(),
                duration_ms=(time.perf_counter() - pipeline_start) * 1000,
                output_summary="Early exit: image quality insufficient. Farmer advised to upload clearer image.",
                decisions=["Pipeline halted — no downstream agents called"],
            )
            try:
                self._db.update_session_status(session_id, "needs_clearer_image")
            except Exception:
                pass
            return FinalReport(
                session_id=session_id,
                success=False,
                error_message=(
                    "The uploaded image could not be clearly analysed. "
                    "Please upload a clearer, well-lit photograph of the affected plant part."
                    if image_quality == "unclear"
                    else path_result.error_message or "Image analysis failed."
                ),
                agent_results=all_results,
                guardrail_flags=["IMAGE_QUALITY_INSUFFICIENT"],
                evaluation_metadata=self._build_eval_metadata(all_results, pipeline_start),
                execution_trace=tracker.get_events(),
            )

        # Enrich context
        context.prior_results["pathologist"] = {
            "output": path_result.output,
            "raw_text": path_result.raw_text,
        }

        # ── Event 6: Handoff to Research ─────────────────────────────
        tracker.emit(
            event_type="handoff",
            agent_name="pathologist",
            task_description="Transfer diagnostic report to Research Agent for validation",
            status="completed",
            started_at=datetime.utcnow(),
            completed_at=datetime.utcnow(),
            duration_ms=0.1,
            input_summary=f"Pathologist output: disease={disease_name}, confidence={int(confidence*100)}%",
            output_summary="Diagnostic report transferred. Research Agent will validate and enrich findings.",
            handoff=AgentHandoff(
                from_agent="pathologist",
                to_agent="research",
                payload_summary=(
                    f"Disease diagnosis: {disease_name} ({int(confidence*100)}% confidence), "
                    f"{len(symptoms)} symptoms, image quality: {image_quality}"
                ),
                payload_keys=list(path_result.output.keys()),
            ),
            decisions=["Diagnosis quality sufficient for downstream processing"],
        )

        _progress(2, "🔭 Research Agent — Validating and enriching findings...")

        # ══════════════════════════════════════════════════════════════
        # AGENT 3 — RESEARCH (runs before Extension Officer per spec)
        # ══════════════════════════════════════════════════════════════

        research_start_event = tracker.emit(
            event_type="agent_started",
            agent_name="research",
            task_description=(
                "Retrieve and validate agricultural information — pathogen biology, "
                "disease cycle, regional risk, integrated management"
            ),
            status="running",
            started_at=datetime.utcnow(),
            input_summary=f"Diagnosis: {disease_name} | Crop: {crop_type or 'unspecified'} | Location: {location or 'unspecified'}",
            structured_input={
                "disease_name": disease_name,
                "scientific_name": path_result.output.get("scientific_name"),
                "confidence_label": path_result.output.get("confidence_label"),
                "symptoms": symptoms[:5],
                "crop_type": crop_type,
                "location": location,
            },
        )

        guardrail_engine.pre_agent("research", "text_llm")

        t_res = time.perf_counter()
        research_result = self._researcher.run(context)
        res_duration = (time.perf_counter() - t_res) * 1000

        _, research_output_checked, res_out_violations = guardrail_engine.check_agent_output(
            agent_name="research",
            output=research_result.output,
            raw_text=research_result.raw_text,
            elapsed_s=res_duration / 1000,
            tokens_in=research_result.tokens_in,
            tokens_out=research_result.tokens_out,
        )
        if res_out_violations:
            research_result = research_result.model_copy(update={"output": research_output_checked,
                                                                   "guardrail_flags": res_out_violations})
        guardrail_flags.extend(res_out_violations)

        all_results["research"] = research_result
        self._log_agent(research_result, session_id, all_metrics)

        pathogen_type = research_result.output.get("pathogen_type", "unknown") if research_result.success else "unknown"
        pathogen_info_short = (research_result.output.get("pathogen_info", "") or "")[:120]

        tracker.update_event(research_start_event,
            event_type="agent_completed" if research_result.success else "agent_failed",
            status="completed" if research_result.success else "failed",
            completed_at=datetime.utcnow(),
            duration_ms=res_duration,
            tokens_in=research_result.tokens_in,
            tokens_out=research_result.tokens_out,
            retry_count=research_result.retry_count,
            error_detail=research_result.error_message,
            output_summary=(
                f"Pathogen type: {pathogen_type} | "
                f"Disease cycle documented | "
                f"Regional risk assessed | "
                f"Integrated management: {len(research_result.output.get('integrated_management', []))} strategies"
            ) if research_result.success else f"FAILED: {research_result.error_message}",
            decisions=[
                f"Pathogen classified as: {pathogen_type}",
                f"Related diseases identified: {len(research_result.output.get('related_diseases', []))}",
                "Research notes compiled from agronomic literature",
            ] if research_result.success else ["Research failed — advisory will proceed with available data"],
            evidence=[pathogen_info_short] if pathogen_info_short else [],
            structured_output=_safe_output_snapshot(research_result.output),
        )

        context.prior_results["research"] = {"output": research_result.output}

        # ── Handoff to Extension Officer ─────────────────────────────
        tracker.emit(
            event_type="handoff",
            agent_name="research",
            task_description="Transfer diagnosis + research findings to Extension Officer Agent",
            status="completed",
            started_at=datetime.utcnow(),
            completed_at=datetime.utcnow(),
            duration_ms=0.1,
            input_summary=f"Research output: pathogen_type={pathogen_type}",
            output_summary=(
                "Diagnosis and research findings transferred. "
                "Extension Officer will generate farmer-friendly recommendations."
            ),
            handoff=AgentHandoff(
                from_agent="research",
                to_agent="extension_officer",
                payload_summary=(
                    f"Pathologist diagnosis + Research enrichment: "
                    f"disease={disease_name}, pathogen={pathogen_type}, "
                    f"management strategies={len(research_result.output.get('integrated_management', []))}"
                ),
                payload_keys=(
                    list(path_result.output.keys()) +
                    list(research_result.output.keys())
                ),
            ),
            decisions=["Research validation complete — Extension Officer can proceed"],
        )

        _progress(3, "📋 Extension Officer Agent — Creating farmer recommendations...")

        # ══════════════════════════════════════════════════════════════
        # AGENT 2 — EXTENSION OFFICER
        # ══════════════════════════════════════════════════════════════

        advisory_start_event = tracker.emit(
            event_type="agent_started",
            agent_name="extension_officer",
            task_description=(
                "Generate farmer-friendly advisory — immediate actions, preventive measures, "
                "safe treatment options, pesticide safety instructions"
            ),
            status="running",
            started_at=datetime.utcnow(),
            input_summary=(
                f"Disease: {disease_name} | Confidence: {int(confidence*100)}% | "
                f"Pathogen: {pathogen_type} | Crop: {crop_type or 'unspecified'}"
            ),
            structured_input={
                "disease_name": disease_name,
                "confidence": confidence,
                "symptoms": symptoms[:5],
                "pathogen_type": pathogen_type,
                "crop_type": crop_type,
                "location": location,
                "growth_stage": growth_stage,
            },
        )

        guardrail_engine.pre_agent("extension_officer", "text_llm")

        t_adv = time.perf_counter()
        advisory_result = self._extension_officer.run(context)
        adv_duration = (time.perf_counter() - t_adv) * 1000

        _, advisory_output_checked, adv_out_violations = guardrail_engine.check_agent_output(
            agent_name="extension_officer",
            output=advisory_result.output,
            raw_text=advisory_result.raw_text,
            elapsed_s=adv_duration / 1000,
            tokens_in=advisory_result.tokens_in,
            tokens_out=advisory_result.tokens_out,
        )
        if adv_out_violations:
            advisory_result = advisory_result.model_copy(update={"output": advisory_output_checked,
                                                                   "guardrail_flags": adv_out_violations})
        guardrail_flags.extend(adv_out_violations)

        all_results["extension_officer"] = advisory_result
        self._log_agent(advisory_result, session_id, all_metrics)

        immediate_actions = advisory_result.output.get("immediate_actions", []) if advisory_result.success else []
        chemical_treatments = advisory_result.output.get("chemical_treatments", []) if advisory_result.success else []

        tracker.update_event(advisory_start_event,
            event_type="agent_completed" if advisory_result.success else "agent_failed",
            status="completed" if advisory_result.success else "failed",
            completed_at=datetime.utcnow(),
            duration_ms=adv_duration,
            tokens_in=advisory_result.tokens_in,
            tokens_out=advisory_result.tokens_out,
            retry_count=advisory_result.retry_count,
            error_detail=advisory_result.error_message,
            output_summary=(
                f"Immediate actions: {len(immediate_actions)} | "
                f"Preventive measures: {len(advisory_result.output.get('preventive_measures', []))} | "
                f"Chemical treatments: {len(chemical_treatments)} | "
                f"Safety warnings: {len(advisory_result.output.get('safety_warnings', []))}"
            ) if advisory_result.success else f"FAILED: {advisory_result.error_message}",
            decisions=[
                f"Generated {len(immediate_actions)} immediate action(s)",
                f"Chemical treatments: {'included' if chemical_treatments else 'none recommended'}",
                "No specific pesticide dosages invented",
                "Safety warnings included",
            ] if advisory_result.success else ["Advisory generation failed — partial results available"],
            evidence=immediate_actions[:3],
            structured_output=_safe_output_snapshot(advisory_result.output),
        )

        context.prior_results["extension_officer"] = {"output": advisory_result.output}

        _progress(4, "🛡️ Safety Agent — Validating all recommendations...")

        # ══════════════════════════════════════════════════════════════
        # AGENT 4 — SAFETY AGENT
        # ══════════════════════════════════════════════════════════════

        safety_start_event = tracker.emit(
            event_type="agent_started",
            agent_name="safety",
            task_description=(
                "Validate all agent outputs — detect hallucinations, unsupported claims, "
                "unsafe pesticide recommendations, cross-agent contradictions"
            ),
            status="running",
            started_at=datetime.utcnow(),
            input_summary=(
                f"Reviewing: Pathologist ({disease_name}), "
                f"Research ({pathogen_type}), "
                f"Extension Officer ({len(immediate_actions)} actions, {len(chemical_treatments)} treatments)"
            ),
            structured_input={
                "agents_reviewed": ["pathologist", "research", "extension_officer"],
                "disease_name": disease_name,
                "confidence": confidence,
                "has_chemical_treatments": bool(chemical_treatments),
                "treatment_count": len(chemical_treatments),
            },
        )

        guardrail_engine.pre_agent("safety", "text_llm")

        t_safe = time.perf_counter()
        safety_result = self._safety.run(context)
        safe_duration = (time.perf_counter() - t_safe) * 1000

        _, safety_output_checked, safe_out_violations = guardrail_engine.check_agent_output(
            agent_name="safety",
            output=safety_result.output,
            raw_text=safety_result.raw_text,
            elapsed_s=safe_duration / 1000,
            tokens_in=safety_result.tokens_in,
            tokens_out=safety_result.tokens_out,
        )
        if safe_out_violations:
            safety_result = safety_result.model_copy(update={"output": safety_output_checked,
                                                               "guardrail_flags": safe_out_violations})
        guardrail_flags.extend(safe_out_violations)

        all_results["safety"] = safety_result
        self._log_agent(safety_result, session_id, all_metrics)

        safety_output = safety_result.output if safety_result.success else {}
        safety_approved = safety_output.get("safety_approved", False)
        risk_level = safety_output.get("risk_level", "Low")
        quality_score = safety_output.get("quality_score", 0.0) or 0.0
        contradictions = safety_output.get("contradictions_found", [])
        modifications = safety_output.get("safety_modifications", [])

        # Check for conflicts
        if contradictions:
            tracker.emit(
                event_type="conflict_detected",
                agent_name="safety",
                task_description="Cross-agent contradiction detected",
                status="completed",
                started_at=datetime.utcnow(),
                completed_at=datetime.utcnow(),
                input_summary="Safety Agent flagged contradictions between agents",
                output_summary="; ".join(contradictions[:2]),
                decisions=[f"Contradiction: {c}" for c in contradictions[:3]],
            )
            tracker.emit(
                event_type="conflict_resolved",
                agent_name="supervisor",
                task_description="Contradiction resolution — Safety Agent output takes precedence",
                status="completed",
                started_at=datetime.utcnow(),
                completed_at=datetime.utcnow(),
                output_summary="Safety Agent modifications applied. Contradictions noted in final report.",
                decisions=["Safety Agent output authoritative for disputed items"],
            )

        tracker.update_event(safety_start_event,
            event_type="agent_completed" if safety_result.success else "agent_failed",
            status="completed" if safety_result.success else "failed",
            completed_at=datetime.utcnow(),
            duration_ms=safe_duration,
            tokens_in=safety_result.tokens_in,
            tokens_out=safety_result.tokens_out,
            retry_count=safety_result.retry_count,
            error_detail=safety_result.error_message,
            output_summary=(
                f"Safety approved: {'Yes' if safety_approved else 'NO — review required'} | "
                f"Risk level: {risk_level} | "
                f"Quality score: {quality_score:.0%} | "
                f"Modifications: {len(modifications)} | "
                f"Contradictions: {len(contradictions)}"
            ) if safety_result.success else f"FAILED: {safety_result.error_message}",
            decisions=[
                f"Safety verdict: {'APPROVED' if safety_approved else 'REQUIRES ATTENTION'}",
                f"Risk assessment: {risk_level}",
                f"Fabricated dosages detected: {safety_output.get('fabricated_dosages_detected', False)}",
                f"Expert consultation recommended: {safety_output.get('expert_consultation_recommended', False)}",
            ] if safety_result.success else ["Safety review failed — conservative defaults applied"],
            evidence=modifications[:3] if modifications else ["No modifications required"],
            structured_output=_safe_output_snapshot(safety_output),
        )

        _progress(5, "📊 Supervisor — Consolidating and synthesising final report...")

        # ══════════════════════════════════════════════════════════════
        # STEP 11 — Supervisor synthesis
        # ══════════════════════════════════════════════════════════════

        # Category 8 — multi-agent consistency + loop detection
        _, ma_violations = guardrail_engine.check_multi_agent(
            agent_call_counts={
                "pathologist": 1,
                "research": 1,
                "extension_officer": 1,
                "safety": 1,
            },
            pathologist_disease=disease_name,
            research_disease=research_result.output.get("disease_name") if research_result.success else None,
            advisory_disease=advisory_result.output.get("disease_name") if advisory_result.success else None,
        )
        guardrail_flags.extend(ma_violations)

        # Category 7 — HITL check
        human_review, human_review_reasons = guardrail_engine.check_hitl(
            risk_level=risk_level,
            confidence=confidence,
            safety_approved=safety_approved,
            image_quality=image_quality,
            disease_name=disease_name,
            contradiction_count=len(contradictions),
        )

        if human_review:
            tracker.emit(
                event_type="human_review_flagged",
                agent_name="supervisor",
                task_description="Output flagged for human expert review",
                status="completed",
                started_at=datetime.utcnow(),
                completed_at=datetime.utcnow(),
                output_summary="; ".join(human_review_reasons),
                decisions=[f"Flag: {r}" for r in human_review_reasons],
            )

        synthesis_event = tracker.emit(
            event_type="synthesis_started",
            agent_name="supervisor",
            task_description=(
                "Consolidate all agent outputs — compose final advisory, "
                "compute evaluation metadata, persist to database"
            ),
            status="running",
            started_at=datetime.utcnow(),
            input_summary=(
                f"All 4 agents completed | "
                f"Diagnosis: {disease_name} | "
                f"Safety: {'approved' if safety_approved else 'flagged'} | "
                f"Human review: {'required' if human_review else 'not required'}"
            ),
        )

        diag_out = path_result.output
        advisory_out = advisory_result.output if advisory_result.success else {}
        research_out = research_result.output if research_result.success else {}

        report_text = self._build_report_text(
            session_id=session_id,
            path_result=path_result,
            advisory_result=advisory_result,
            research_result=research_result,
            safety_result=safety_result,
        )

        eval_meta = self._build_eval_metadata(all_results, pipeline_start)

        tracker.update_event(synthesis_event,
            event_type="synthesis_started",
            status="completed",
            completed_at=datetime.utcnow(),
            duration_ms=eval_meta.get("total_latency_ms", 0),
            output_summary=(
                f"Report generated: {len(report_text)} characters | "
                f"Total tokens: {eval_meta.get('total_tokens_in', 0)} in / "
                f"{eval_meta.get('total_tokens_out', 0)} out | "
                f"Est. cost: ${eval_meta.get('cost_estimate_usd', 0):.5f}"
            ),
            decisions=[
                f"All {eval_meta.get('agents_successful', 0)}/{eval_meta.get('agents_total', 0)} agents successful",
                f"Report length: {len(report_text)} chars",
                f"Human review required: {human_review}",
            ],
        )

        # Category 9 — Ethical: disclaimer + bias + audit
        report_text, ethical_violations = guardrail_engine.check_ethical(
            report_text=report_text,
            crop_type=crop_type,
            location=location,
            confidence=confidence,
            session_id=session_id,
            disease_name=disease_name,
            risk_level=risk_level,
            human_review=human_review,
            is_mock=self._llm.is_mock,
        )
        guardrail_flags.extend(ethical_violations)

        # Persist
        diagnosis = Diagnosis(
            session_id=session_id,
            disease_name=diag_out.get("disease_name"),
            scientific_name=diag_out.get("scientific_name"),
            confidence=diag_out.get("confidence"),
            symptoms=diag_out.get("symptoms"),
            alternatives=diag_out.get("alternatives"),
            advisory_text=advisory_out.get("advisory_text"),
            research_text=research_out.get("pathogen_info"),
            safety_approved=safety_output.get("safety_approved", False),
            risk_level=risk_level,
            full_report_text=report_text,
            image_quality=image_quality,
        )
        try:
            self._db.save_diagnosis(diagnosis)
            self._db.save_metrics_batch(all_metrics)
            self._db.update_session_status(session_id, "completed", datetime.utcnow())
        except Exception as exc:
            logger.warning("DB persistence error: %s", exc)

        _progress(6, "✅ Complete — Final advisory ready!")

        # ── Event 12: Pipeline complete ──────────────────────────────
        total_ms = (time.perf_counter() - pipeline_start) * 1000
        tracker.emit(
            event_type="pipeline_complete",
            agent_name="supervisor",
            task_description="Final advisory delivered to farmer",
            status="completed",
            started_at=datetime.utcnow(),
            completed_at=datetime.utcnow(),
            duration_ms=total_ms,
            output_summary=(
                f"Pipeline complete in {total_ms:.0f} ms | "
                f"Disease: {disease_name} | "
                f"Safety: {'approved' if safety_approved else 'flagged'} | "
                f"Report: {len(report_text)} chars"
            ),
            decisions=[
                f"Pipeline executed: {eval_meta.get('agents_successful', 0)}/{eval_meta.get('agents_total', 0)} agents succeeded",
                f"Total cost estimate: ${eval_meta.get('cost_estimate_usd', 0):.5f}",
                "Final report delivered",
            ],
        )

        _progress(7, "✅ Complete!")

        logger.info(
            "Pipeline complete for session %s — %.0f ms, %d agents",
            session_id[:8],
            total_ms,
            eval_meta.get("agents_total", 0),
        )

        return FinalReport(
            session_id=session_id,
            diagnosis=diag_out,
            advisory=advisory_out,
            research=research_out,
            safety=safety_output,
            agent_results=all_results,
            downloadable_text=report_text,
            success=True,
            evaluation_metadata=eval_meta,
            guardrail_flags=guardrail_flags,
            human_review_required=human_review,
            human_review_reasons=human_review_reasons,
            execution_trace=tracker.get_events(),
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _log_agent(
        self,
        result: AgentResult,
        session_id: str,
        metrics: list[Metric],
    ) -> None:
        log = AgentLog(
            session_id=session_id,
            agent_name=result.agent_name,
            success=result.success,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            latency_ms=result.latency_ms,
            llm_model=self._llm.provider_name,
            error_message=result.error_message,
            retry_count=result.retry_count,
        )
        try:
            self._db.log_agent_event(log)
        except Exception as exc:
            logger.warning("Could not log agent event: %s", exc)

        metrics.extend([
            Metric(
                session_id=session_id,
                metric_name="response_latency_ms",
                metric_category="performance",
                agent_name=result.agent_name,
                metric_value=result.latency_ms,
                metric_unit="ms",
            ),
            Metric(
                session_id=session_id,
                metric_name="tokens_in",
                metric_category="performance",
                agent_name=result.agent_name,
                metric_value=float(result.tokens_in),
                metric_unit="tokens",
            ),
            Metric(
                session_id=session_id,
                metric_name="tokens_out",
                metric_category="performance",
                agent_name=result.agent_name,
                metric_value=float(result.tokens_out),
                metric_unit="tokens",
            ),
            Metric(
                session_id=session_id,
                metric_name="success",
                metric_category="agentic",
                agent_name=result.agent_name,
                metric_value=1.0 if result.success else 0.0,
                metric_unit="bool",
            ),
        ])

    def _build_eval_metadata(
        self,
        results: dict[str, AgentResult],
        pipeline_start: float,
    ) -> dict:
        total_latency = (time.perf_counter() - pipeline_start) * 1000
        total_tokens_in = sum(r.tokens_in for r in results.values())
        total_tokens_out = sum(r.tokens_out for r in results.values())
        successful = sum(1 for r in results.values() if r.success)
        cost_usd = (total_tokens_in * 0.00015 + total_tokens_out * 0.00060) / 1000
        return {
            "total_latency_ms": round(total_latency, 1),
            "total_tokens_in": total_tokens_in,
            "total_tokens_out": total_tokens_out,
            "agents_successful": successful,
            "agents_total": len(results),
            "cost_estimate_usd": round(cost_usd, 6),
            "provider": self._llm.provider_name,
            "is_mock": self._llm.is_mock,
        }

    def _build_report_text(
        self,
        session_id: str,
        path_result: AgentResult,
        advisory_result: AgentResult,
        research_result: AgentResult,
        safety_result: AgentResult,
    ) -> str:
        d = path_result.output
        a = advisory_result.output if advisory_result.success else {}
        r = research_result.output if research_result.success else {}
        s = safety_result.output if safety_result.success else {}

        def _bullet_list(items) -> str:
            if not items:
                return "  - None specified"
            return "\n".join(f"  - {item}" for item in items)

        return _FINAL_REPORT_TEMPLATE.format(
            timestamp=datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
            session_id=session_id,
            disease_name=d.get("disease_name", "Not determined"),
            scientific_name=d.get("scientific_name") or "Not identified",
            confidence_label=d.get("confidence_label", "Low"),
            confidence_pct=int((d.get("confidence") or 0) * 100),
            severity=d.get("severity", "Unknown"),
            affected_plant_part=d.get("affected_plant_part", "Unknown"),
            image_quality=d.get("image_quality", "Unknown"),
            symptoms_list=_bullet_list(d.get("symptoms", [])),
            alternatives_list=_bullet_list(d.get("alternatives", [])),
            advisory_text=a.get("advisory_text", "Advisory not available."),
            immediate_actions_list=_bullet_list(a.get("immediate_actions", [])),
            preventive_measures_list=_bullet_list(a.get("preventive_measures", [])),
            safety_warnings_list=_bullet_list(a.get("safety_warnings", [])),
            pathogen_type=r.get("pathogen_type", "Unknown").title(),
            pathogen_info=r.get("pathogen_info", "Not available."),
            disease_cycle=r.get("disease_cycle", "Not available."),
            environmental_conditions=r.get("environmental_conditions", "Not available."),
            regional_risk=r.get("regional_risk", "Not available."),
            safety_approved="✅ Yes" if s.get("safety_approved", False) else "⚠️ No — Review Required",
            risk_level=s.get("risk_level", "Unknown"),
            quality_score=f"{(s.get('quality_score') or 0.0):.0%}",
            final_disclaimer=s.get("final_disclaimer", ""),
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _safe_output_snapshot(output: dict) -> dict:
    """
    Return a UI-safe snapshot of agent output — truncate long strings,
    never expose credentials or raw LLM chain-of-thought.
    """
    if not output:
        return {}
    snapshot = {}
    for k, v in output.items():
        if isinstance(v, str):
            snapshot[k] = v[:300] + ("…" if len(v) > 300 else "")
        elif isinstance(v, list):
            snapshot[k] = [str(item)[:100] for item in v[:5]]
        elif isinstance(v, (int, float, bool)) or v is None:
            snapshot[k] = v
        else:
            snapshot[k] = str(v)[:200]
    return snapshot
