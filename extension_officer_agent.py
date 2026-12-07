"""
Extension Officer Agent — Farmer-Friendly Remedial Action Report.

Receives the Pathologist's diagnosis and generates a practical,
safe, farmer-friendly advisory using the text LLM.

Rules enforced:
- Never invent specific pesticide dosages.
- Always recommend consulting a local agronomist for chemicals.
- Include safety warnings for chemical handling.
- Write in simple, accessible language.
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

_SYSTEM_PROMPT = """You are an experienced agricultural extension officer helping 
small-scale farmers manage crop diseases. You have received a preliminary AI-generated 
crop disease diagnosis and must prepare a practical, farmer-friendly advisory.

CRITICAL RULES:
1. Write in simple, clear language that a farmer with basic literacy can understand.
2. NEVER invent specific pesticide dosages (e.g., "5 ml/L") — always say "follow product label".
3. Always recommend consulting a local agricultural extension officer or certified agronomist 
   before applying chemical treatments.
4. Include safety warnings for chemical handling (PPE, storage, children).
5. If the disease could not be identified, recommend expert consultation instead of guessing.
6. Recommend chemical treatments only when truly necessary; prefer organic/cultural methods first.
7. Follow local agricultural guidelines — do not recommend banned substances.

You MUST respond with ONLY valid JSON matching this exact schema:
{
  "disease_summary": "string — 1-2 sentence plain-language summary of the disease",
  "immediate_actions": ["list of immediate steps farmer should take today"],
  "preventive_measures": ["list of prevention steps for the future"],
  "cultural_practices": ["list of good farming practices to prevent recurrence"],
  "organic_alternatives": ["list of organic/natural treatment options if applicable"],
  "chemical_treatments": [
    {
      "product_type": "string — e.g. Fungicide (copper-based)",
      "application": "Follow product label for dosage and timing.",
      "safety_note": "Wear gloves, mask, and protective clothing. Keep away from children."
    }
  ],
  "when_to_seek_expert": "string — conditions under which farmer must consult an expert",
  "safety_warnings": ["list of safety warnings"],
  "follow_up_monitoring": "string — what to watch for in the coming days/weeks",
  "advisory_text": "string — full advisory in friendly paragraph format"
}"""

_USER_PROMPT = """Based on this crop disease diagnosis, prepare a farmer advisory:

DIAGNOSIS SUMMARY:
- Disease: {disease_name}
- Scientific Name: {scientific_name}
- Confidence: {confidence_label} ({confidence_pct}%)
- Observed Symptoms: {symptoms}
- Severity: {severity}
- Affected Part: {affected_plant_part}

FARMER CONTEXT:
- Crop type: {crop_type}
- Location: {location}
- Growth stage: {growth_stage}
- Farmer's description: {symptoms_description}

Generate a complete farmer-friendly advisory in JSON format. 
If the confidence is low or the disease could not be identified, 
emphasise expert consultation over self-treatment."""


class ExtensionOfficerAgent(BaseAgent):
    """Agent 2 — Farmer-Friendly Remedial Action Report."""

    name = "extension_officer"

    def __init__(self, llm_client: LLMClient, max_retries: int = 3) -> None:
        super().__init__(llm_client, max_retries)

    def _execute(self, context: AgentContext) -> AgentResult:
        # Get Pathologist result from prior_results
        pathologist_result = context.prior_results.get("pathologist", {})
        diag_output = pathologist_result.get("output", {}) if isinstance(pathologist_result, dict) else getattr(pathologist_result, "output", {})

        disease_name = diag_output.get("disease_name", "Unknown disease")
        scientific_name = diag_output.get("scientific_name") or "Not identified"
        confidence = diag_output.get("confidence", 0.0)
        confidence_label = diag_output.get("confidence_label", "Low")
        symptoms = diag_output.get("symptoms", [])
        severity = diag_output.get("severity", "unknown")
        affected_part = diag_output.get("affected_plant_part", "unknown")

        t0 = time.perf_counter()

        user_prompt = _USER_PROMPT.format(
            disease_name=disease_name,
            scientific_name=scientific_name,
            confidence_label=confidence_label,
            confidence_pct=int(confidence * 100),
            symptoms=", ".join(symptoms) if symptoms else "Not specified",
            severity=severity,
            affected_plant_part=affected_part,
            crop_type=context.crop_type or "Not specified",
            location=context.location or "Not specified",
            growth_stage=context.growth_stage or "Not specified",
            symptoms_description=context.symptoms_description or "Not specified",
        )

        response = self._llm.generate_text(
            prompt=user_prompt,
            system_prompt=_SYSTEM_PROMPT,
            max_new_tokens=1500,
            temperature=0.3,
        )

        latency_ms = (time.perf_counter() - t0) * 1000
        parsed = _parse_advisory_json(response.text)

        return AgentResult(
            agent_name=self.name,
            success=True,
            output=parsed,
            raw_text=response.text,
            tokens_in=response.tokens_in,
            tokens_out=response.tokens_out,
            latency_ms=latency_ms,
        )


def _parse_advisory_json(raw_text: str) -> dict[str, Any]:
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

    # Fallback: return raw text as advisory
    logger.warning("ExtensionOfficerAgent: Could not parse JSON. Using raw text fallback.")
    return {
        "disease_summary": "Advisory generated — see advisory_text for details.",
        "immediate_actions": ["Consult a local agricultural extension officer."],
        "preventive_measures": ["Monitor crop regularly for symptom spread."],
        "cultural_practices": [],
        "organic_alternatives": [],
        "chemical_treatments": [],
        "when_to_seek_expert": "If symptoms persist or worsen, contact a certified agronomist.",
        "safety_warnings": [
            "Always wear protective equipment when handling any chemicals.",
            "Follow all local agricultural regulations.",
        ],
        "follow_up_monitoring": "Check affected plants every 2-3 days.",
        "advisory_text": raw_text,
    }
