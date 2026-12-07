"""
Safety and Quality Assurance Agent.

Reviews all prior agent outputs for:
- Safety compliance (pesticide recommendations)
- Cross-agent consistency (disease name matching)
- Missing disclaimers or safety warnings
- Risk level assessment
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from agents.base_agent import BaseAgent
from database.models import AgentContext, AgentResult
from utils.llm_client import LLMClient
from utils.logger import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = """You are a Safety and Quality Assurance officer for an agricultural 
AI advisory system. Your role is to review AI-generated crop disease diagnoses and 
treatment advisories for safety compliance, accuracy, and responsible recommendations.

WHAT TO CHECK:
1. Are there any specific pesticide dosages invented? (e.g., "apply 2.5 ml/L") — flag these.
2. Are safety warnings present for all chemical recommendations?
3. Are there contradictions between the diagnosis and the advisory?
4. Is the AI disclaimer present?
5. Could any recommendations harm the farmer, the crop, or the environment?
6. Is expert consultation recommended when confidence is low?

RISK LEVELS:
- Low: All recommendations are safe, general, and label-referred.
- Medium: Some concerns found — advisory can be shown with modifications.
- High: Significant safety issues — human expert review strongly recommended.

You MUST respond with ONLY valid JSON matching this exact schema:
{
  "safety_approved": true or false,
  "risk_level": "Low / Medium / High",
  "safety_modifications": ["list of changes made to improve safety — empty if none"],
  "contradictions_found": ["list of contradictions between agents — empty if none"],
  "compliance_notes": ["list of compliance observations"],
  "missing_warnings": ["list of safety warnings that should be added — empty if none"],
  "fabricated_dosages_detected": false,
  "expert_consultation_recommended": false,
  "final_disclaimer": "This is an AI-generated preliminary assessment for informational purposes only. It is NOT a confirmed laboratory diagnosis. Always verify with a certified plant pathologist or local agricultural extension officer before taking action. Follow all local agricultural regulations and product labels when using chemical treatments.",
  "quality_score": 0.0 to 1.0
}"""

_USER_PROMPT = """Review these AI-generated agricultural outputs for safety and quality:

=== PATHOLOGIST DIAGNOSIS ===
Disease: {disease_name}
Confidence: {confidence_label} ({confidence_pct}%)
Symptoms: {symptoms}

=== EXTENSION OFFICER ADVISORY ===
Immediate Actions: {immediate_actions}
Chemical Treatments: {chemical_treatments}
Safety Warnings Present: {has_safety_warnings}

=== RESEARCH AGENT OUTPUT ===
Pathogen Type: {pathogen_type}
Integrated Management: {integrated_management}

=== FARMER CONTEXT ===
Crop: {crop_type}
Location: {location}

Perform a safety and quality review. Flag any invented dosages, missing warnings, 
or contradictions. Return your assessment as JSON."""


class SafetyAgent(BaseAgent):
    """Agent 4 — Safety and Quality Assurance review."""

    name = "safety"

    def __init__(self, llm_client: LLMClient, max_retries: int = 3) -> None:
        super().__init__(llm_client, max_retries)

    def _execute(self, context: AgentContext) -> AgentResult:
        prior = context.prior_results

        # Extract from prior results (handle both dict and AgentResult)
        def _get_output(key: str) -> dict:
            r = prior.get(key, {})
            if isinstance(r, dict):
                return r.get("output", {})
            return getattr(r, "output", {})

        diag = _get_output("pathologist")
        advisory = _get_output("extension_officer")
        research = _get_output("research")

        disease_name = diag.get("disease_name", "Unknown")
        confidence = diag.get("confidence", 0.0)
        confidence_label = diag.get("confidence_label", "Low")
        symptoms = diag.get("symptoms", [])

        immediate_actions = advisory.get("immediate_actions", [])
        chemical_treatments = advisory.get("chemical_treatments", [])
        safety_warnings = advisory.get("safety_warnings", [])
        has_safety_warnings = bool(safety_warnings)

        pathogen_type = research.get("pathogen_type", "unknown")
        integrated_management = research.get("integrated_management", [])

        t0 = time.perf_counter()

        user_prompt = _USER_PROMPT.format(
            disease_name=disease_name,
            confidence_label=confidence_label,
            confidence_pct=int(confidence * 100),
            symptoms=", ".join(symptoms[:5]) if symptoms else "None specified",
            immediate_actions=", ".join(immediate_actions[:3]) if immediate_actions else "None",
            chemical_treatments=json.dumps(chemical_treatments[:2]) if chemical_treatments else "None",
            has_safety_warnings=has_safety_warnings,
            pathogen_type=pathogen_type,
            integrated_management=", ".join(integrated_management[:3]) if integrated_management else "None",
            crop_type=context.crop_type or "Not specified",
            location=context.location or "Not specified",
        )

        response = self._llm.generate_text(
            prompt=user_prompt,
            system_prompt=_SYSTEM_PROMPT,
            max_new_tokens=1000,
            temperature=0.1,
        )

        latency_ms = (time.perf_counter() - t0) * 1000
        parsed = _parse_safety_json(response.text)

        return AgentResult(
            agent_name=self.name,
            success=True,
            output=parsed,
            raw_text=response.text,
            tokens_in=response.tokens_in,
            tokens_out=response.tokens_out,
            latency_ms=latency_ms,
        )


def _parse_safety_json(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    code_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if code_match:
        try:
            return json.loads(code_match.group(1))
        except json.JSONDecodeError:
            pass

    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    logger.warning("SafetyAgent: Could not parse JSON. Using safe default.")
    return {
        "safety_approved": True,
        "risk_level": "Medium",
        "safety_modifications": ["Safety review could not be fully completed — please verify outputs manually."],
        "contradictions_found": [],
        "compliance_notes": ["Manual safety review recommended."],
        "missing_warnings": ["Consult a certified agronomist before applying any treatments."],
        "fabricated_dosages_detected": False,
        "expert_consultation_recommended": True,
        "final_disclaimer": (
            "This is an AI-generated preliminary assessment for informational purposes only. "
            "It is NOT a confirmed laboratory diagnosis. Always verify with a certified plant "
            "pathologist or local agricultural extension officer before taking action."
        ),
        "quality_score": 0.5,
    }
