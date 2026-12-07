"""
Pathologist Agent — Crop Disease Diagnosis via Visual Analysis.

Uses the configured vision LLM to analyze uploaded crop images.
Returns structured diagnosis with disease name, symptoms, confidence,
and alternative diagnoses.

IMPORTANT: Uses vision model ONLY. Never calls text-only model for image analysis.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from agents.base_agent import BaseAgent
from database.models import AgentContext, AgentResult
from utils.llm_client import LLMClient, LLMClientError
from utils.logger import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = """You are an expert plant pathologist with 20 years of experience 
diagnosing crop diseases from visual examination. You are helping small-scale farmers 
in developing regions identify crop diseases from photographs.

CRITICAL RULES:
1. Analyze only what is visible in the image — do not speculate beyond what you can see.
2. If the image is blurry, too dark, too distant, or does not clearly show plant symptoms, 
   set image_quality to "unclear" and do not diagnose.
3. If the image does not appear to show a crop or plant at all, set image_quality to "not_plant".
4. Never invent disease names or fabricate symptoms.
5. Always include the disclaimer in your response.
6. This is a PRELIMINARY AI assessment — not a confirmed laboratory diagnosis.

You MUST respond with ONLY valid JSON matching this exact schema:
{
  "disease_name": "string — primary suspected disease, or 'Unable to determine' if unclear",
  "scientific_name": "string — pathogen scientific name if known, or null",
  "symptoms": ["list", "of", "observed", "symptoms"],
  "affected_plant_part": "string — leaves/stem/root/fruit/whole plant",
  "confidence": 0.0 to 1.0,
  "confidence_label": "Low / Medium / High",
  "alternatives": ["list", "of", "alternative", "diagnoses"],
  "image_quality": "clear / unclear / not_plant / insufficient",
  "crop_type_observed": "string — what crop appears to be in image, or 'unknown'",
  "severity": "mild / moderate / severe / unknown",
  "disclaimer": "AI-generated preliminary assessment only. Not a confirmed laboratory diagnosis."
}"""

_USER_PROMPT = """Analyze this crop image carefully.

Additional context from the farmer:
- Crop type reported: {crop_type}
- Location: {location}
- Growth stage: {growth_stage}
- Farmer's description of symptoms: {symptoms_description}

Question from farmer: {user_query}

Examine the image and return ONLY a JSON response following the exact schema in your instructions. 
Do not add any text before or after the JSON."""


class PathologistAgent(BaseAgent):
    """Agent 1 — Crop Disease Diagnosis via vision LLM."""

    name = "pathologist"

    def __init__(self, llm_client: LLMClient, max_retries: int = 3) -> None:
        super().__init__(llm_client, max_retries)

    def _execute(self, context: AgentContext) -> AgentResult:
        if not context.image_bytes:
            return AgentResult(
                agent_name=self.name,
                success=False,
                error_message="No image provided for analysis.",
                output={"image_quality": "insufficient"},
            )

        from utils.image_utils import prepare_image

        t0 = time.perf_counter()

        # Prepare image (strip EXIF, resize, encode)
        encoded = prepare_image(context.image_bytes)

        user_prompt = _USER_PROMPT.format(
            crop_type=context.crop_type or "Not specified",
            location=context.location or "Not specified",
            growth_stage=context.growth_stage or "Not specified",
            symptoms_description=context.symptoms_description or "Not specified",
            user_query=context.user_query or "Please diagnose the disease visible in this image.",
        )

        response = self._llm.analyze_image(
            image_base64=encoded.base64_string,
            image_mime=encoded.mime_type,
            prompt=user_prompt,
            system_prompt=_SYSTEM_PROMPT,
            max_new_tokens=1200,
        )

        latency_ms = (time.perf_counter() - t0) * 1000

        # Parse JSON response
        parsed = _parse_diagnosis_json(response.text)

        return AgentResult(
            agent_name=self.name,
            success=True,
            output=parsed,
            raw_text=response.text,
            tokens_in=response.tokens_in,
            tokens_out=response.tokens_out,
            latency_ms=latency_ms,
        )


def _parse_diagnosis_json(raw_text: str) -> dict[str, Any]:
    """
    Parse the LLM's JSON response. If JSON is embedded in prose, extract it.
    Returns a default 'unclear' response if parsing completely fails.
    """
    text = raw_text.strip()

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting JSON block from markdown code fences
    code_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if code_match:
        try:
            return json.loads(code_match.group(1))
        except json.JSONDecodeError:
            pass

    # Try extracting first { ... } block
    brace_match = re.search(r"\{.*\}", text, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    # If all parsing fails, return a structured degradation response
    logger.warning("PathologistAgent: Could not parse JSON from LLM response. Using degraded output.")
    return {
        "disease_name": "Unable to parse diagnosis",
        "scientific_name": None,
        "symptoms": ["Unable to extract symptoms from AI response"],
        "affected_plant_part": "unknown",
        "confidence": 0.0,
        "confidence_label": "Low",
        "alternatives": [],
        "image_quality": "unclear",
        "crop_type_observed": "unknown",
        "severity": "unknown",
        "disclaimer": "AI-generated preliminary assessment only. Not a confirmed laboratory diagnosis.",
        "raw_response": raw_text[:500],
    }
