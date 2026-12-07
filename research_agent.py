"""
Agricultural Research Agent — Scientific Context Enrichment.

Enriches the Pathologist's diagnosis with scientific background:
pathogen biology, disease cycle, regional prevalence, and
evidence-based management approaches.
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

_SYSTEM_PROMPT = """You are an agricultural research scientist specialising in 
plant pathology and crop protection. You are providing scientific background 
information to support a preliminary crop disease diagnosis made by an AI system.

CRITICAL RULES:
1. Base your response on well-established agronomic and plant pathology knowledge.
2. Do NOT fabricate specific research paper citations or DOIs.
3. Use phrases like "research indicates", "studies have shown", "published agronomic 
   literature suggests" — never cite specific non-existent papers.
4. Keep language accessible — this information will be shown to extension officers 
   and advanced farmers.
5. If the disease is unidentified or confidence is very low, provide general 
   information about the symptom pattern instead.

You MUST respond with ONLY valid JSON matching this exact schema:
{
  "pathogen_info": "string — description of the causative agent (fungus/bacteria/virus/pest/deficiency)",
  "pathogen_type": "fungal / bacterial / viral / pest / nutritional / environmental / unknown",
  "disease_cycle": "string — how the disease develops and spreads",
  "environmental_conditions": "string — weather and soil conditions that favour this disease",
  "regional_risk": "string — typical geographic and seasonal risk factors",
  "economic_impact": "string — potential crop loss and economic significance",
  "integrated_management": ["list of integrated pest/disease management strategies"],
  "resistance_management": "string — notes on resistance management if chemical treatments are used",
  "research_notes": "string — summary of evidence-based findings from agronomic literature",
  "related_diseases": ["list of similar diseases that may be confused with this one"]
}"""

_USER_PROMPT = """Provide scientific context for this crop disease diagnosis:

DIAGNOSIS:
- Disease: {disease_name}
- Scientific Name: {scientific_name}
- Confidence Level: {confidence_label}
- Observed Symptoms: {symptoms}
- Crop Type: {crop_type}
- Location/Region: {location}
- Growth Stage: {growth_stage}

Generate a scientific overview in JSON format following the exact schema provided.
If the disease is not identified (confidence is Low or disease_name contains 'Unable'),
provide information about the visible symptom pattern and what categories of disease 
it might represent."""


class AgriculturalResearchAgent(BaseAgent):
    """Agent 3 — Scientific enrichment and research context."""

    name = "research"

    def __init__(self, llm_client: LLMClient, max_retries: int = 3) -> None:
        super().__init__(llm_client, max_retries)

    def _execute(self, context: AgentContext) -> AgentResult:
        pathologist_result = context.prior_results.get("pathologist", {})
        diag_output = pathologist_result.get("output", {}) if isinstance(pathologist_result, dict) else getattr(pathologist_result, "output", {})

        disease_name = diag_output.get("disease_name", "Unknown disease")
        scientific_name = diag_output.get("scientific_name") or "Not identified"
        confidence_label = diag_output.get("confidence_label", "Low")
        symptoms = diag_output.get("symptoms", [])

        t0 = time.perf_counter()

        user_prompt = _USER_PROMPT.format(
            disease_name=disease_name,
            scientific_name=scientific_name,
            confidence_label=confidence_label,
            symptoms=", ".join(symptoms) if symptoms else "Not specified",
            crop_type=context.crop_type or "Not specified",
            location=context.location or "Not specified",
            growth_stage=context.growth_stage or "Not specified",
        )

        response = self._llm.generate_text(
            prompt=user_prompt,
            system_prompt=_SYSTEM_PROMPT,
            max_new_tokens=1200,
            temperature=0.2,
        )

        latency_ms = (time.perf_counter() - t0) * 1000
        parsed = _parse_research_json(response.text)

        return AgentResult(
            agent_name=self.name,
            success=True,
            output=parsed,
            raw_text=response.text,
            tokens_in=response.tokens_in,
            tokens_out=response.tokens_out,
            latency_ms=latency_ms,
        )


def _parse_research_json(raw_text: str) -> dict[str, Any]:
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

    logger.warning("ResearchAgent: Could not parse JSON. Using raw text fallback.")
    return {
        "pathogen_info": raw_text[:500] if raw_text else "Research data unavailable.",
        "pathogen_type": "unknown",
        "disease_cycle": "Information not available.",
        "environmental_conditions": "Information not available.",
        "regional_risk": "Consult local agricultural extension service.",
        "economic_impact": "Variable — seek local agronomist assessment.",
        "integrated_management": [
            "Remove and destroy infected plant material.",
            "Consult a certified agronomist for treatment plan.",
        ],
        "resistance_management": "Follow label instructions and rotate chemical classes.",
        "research_notes": "Detailed scientific data not available for this query.",
        "related_diseases": [],
    }
