"""
Unified LLM client for Agri Doctor.

Provides a single interface over three providers:
  - IBM watsonx.ai  (primary)
  - Google Gemini   (fallback / configurable)
  - Groq            (fallback / configurable)
  - Mock            (development mode — explicitly labelled)

API keys are NEVER logged or included in error messages.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

from utils.logger import get_logger

logger = get_logger(__name__)


# ── Response dataclass ───────────────────────────────────────────────────────

@dataclass
class LLMResponse:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    model_id: str = ""
    provider: str = ""
    is_mock: bool = False


# ── Custom exception ─────────────────────────────────────────────────────────

class LLMClientError(Exception):
    """Raised when an LLM API call fails. Never contains credential data."""
    pass


# ── Abstract base ────────────────────────────────────────────────────────────

class BaseProvider(ABC):
    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> LLMResponse:
        ...

    @abstractmethod
    def analyze_image(
        self,
        image_base64: str,
        image_mime: str,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 1024,
    ) -> LLMResponse:
        ...


# ── IBM watsonx.ai provider ──────────────────────────────────────────────────

class WatsonxProvider(BaseProvider):
    def __init__(
        self,
        api_key: str,
        project_id: str,
        url: str,
        text_model_id: str,
        vision_model_id: str,
    ) -> None:
        self._api_key = api_key
        self._project_id = project_id
        self._url = url
        self._text_model_id = text_model_id
        self._vision_model_id = vision_model_id
        self._text_model = None
        self._vision_model = None

    def _get_text_model(self):
        if self._text_model is None:
            try:
                from ibm_watsonx_ai import Credentials
                from ibm_watsonx_ai.foundation_models import ModelInference

                creds = Credentials(url=self._url, api_key=self._api_key)
                self._text_model = ModelInference(
                    model_id=self._text_model_id,
                    credentials=creds,
                    project_id=self._project_id,
                )
                logger.info("watsonx text model initialised: %s", self._text_model_id)
            except ImportError as exc:
                raise LLMClientError(
                    "ibm-watsonx-ai package is not installed. "
                    "Run: pip install ibm-watsonx-ai"
                ) from exc
            except Exception as exc:
                raise LLMClientError(
                    f"Failed to initialise watsonx text model '{self._text_model_id}'. "
                    f"Check your API key and project ID. Error type: {type(exc).__name__}"
                ) from exc
        return self._text_model

    def _get_vision_model(self):
        if self._vision_model is None:
            try:
                from ibm_watsonx_ai import Credentials
                from ibm_watsonx_ai.foundation_models import ModelInference

                creds = Credentials(url=self._url, api_key=self._api_key)
                self._vision_model = ModelInference(
                    model_id=self._vision_model_id,
                    credentials=creds,
                    project_id=self._project_id,
                )
                logger.info("watsonx vision model initialised: %s", self._vision_model_id)
            except ImportError as exc:
                raise LLMClientError(
                    "ibm-watsonx-ai package is not installed."
                ) from exc
            except Exception as exc:
                raise LLMClientError(
                    f"Failed to initialise watsonx vision model '{self._vision_model_id}'. "
                    f"Error type: {type(exc).__name__}"
                ) from exc
        return self._vision_model

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> LLMResponse:
        model = self._get_text_model()
        t0 = time.perf_counter()
        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            result = model.chat(
                messages=messages,
                params={
                    "max_tokens": max_new_tokens,
                    "temperature": temperature,
                },
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            if isinstance(result, dict):
                text = (
                    result.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                usage = result.get("usage", {})
                tokens_in = usage.get("prompt_tokens", 0)
                tokens_out = usage.get("completion_tokens", 0)
            else:
                text = str(result)
                tokens_in = 0
                tokens_out = 0
            return LLMResponse(
                text=text,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=latency_ms,
                model_id=self._text_model_id,
                provider="watsonx",
            )
        except LLMClientError:
            raise
        except Exception as exc:
            raise LLMClientError(
                f"watsonx text generation failed: {type(exc).__name__}: {str(exc)[:200]}"
            ) from exc

    def analyze_image(
        self,
        image_base64: str,
        image_mime: str,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 1024,
    ) -> LLMResponse:
        model = self._get_vision_model()
        t0 = time.perf_counter()
        try:
            # Build messages list for multimodal inference
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{image_mime};base64,{image_base64}"
                        },
                    },
                    {"type": "text", "text": prompt},
                ],
            })
            result = model.chat(
                messages=messages,
                params={"max_tokens": max_new_tokens, "temperature": 0.2},
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            # Extract text from response
            if isinstance(result, dict):
                text = (
                    result.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                usage = result.get("usage", {})
                tokens_in = usage.get("prompt_tokens", 0)
                tokens_out = usage.get("completion_tokens", 0)
            else:
                text = str(result)
                tokens_in = 0
                tokens_out = 0

            return LLMResponse(
                text=text,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=latency_ms,
                model_id=self._vision_model_id,
                provider="watsonx",
            )
        except LLMClientError:
            raise
        except Exception as exc:
            raise LLMClientError(
                f"watsonx image analysis failed: {type(exc).__name__}: {str(exc)[:200]}"
            ) from exc


# ── Google Gemini provider ───────────────────────────────────────────────────

class GeminiProvider(BaseProvider):
    def __init__(self, api_key: str, model_id: str = "gemini-1.5-pro") -> None:
        self._api_key = api_key
        self._model_id = model_id
        self._model = None

    def _get_model(self):
        if self._model is None:
            try:
                import google.generativeai as genai  # noqa: PLC0415
                genai.configure(api_key=self._api_key)
                self._model = genai.GenerativeModel(self._model_id)
                logger.info("Gemini model initialised: %s", self._model_id)
            except ImportError as exc:
                raise LLMClientError(
                    "google-generativeai package is not installed. "
                    "Run: pip install google-generativeai"
                ) from exc
            except Exception as exc:
                raise LLMClientError(
                    f"Failed to initialise Gemini model. Error type: {type(exc).__name__}"
                ) from exc
        return self._model

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> LLMResponse:
        import google.generativeai as genai  # noqa: PLC0415
        model = self._get_model()
        full = f"{system_prompt}\n\n{prompt}".strip() if system_prompt else prompt
        t0 = time.perf_counter()
        try:
            response = model.generate_content(
                full,
                generation_config=genai.GenerationConfig(
                    max_output_tokens=max_new_tokens, temperature=temperature
                ),
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            text = response.text
            return LLMResponse(
                text=text,
                tokens_in=0,
                tokens_out=0,
                latency_ms=latency_ms,
                model_id=self._model_id,
                provider="gemini",
            )
        except Exception as exc:
            raise LLMClientError(
                f"Gemini text generation failed: {type(exc).__name__}: {str(exc)[:200]}"
            ) from exc

    def analyze_image(
        self,
        image_base64: str,
        image_mime: str,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 1024,
    ) -> LLMResponse:
        import base64
        import google.generativeai as genai  # noqa: PLC0415

        model = self._get_model()
        t0 = time.perf_counter()
        try:
            image_data = base64.b64decode(image_base64)
            image_part = {"mime_type": image_mime, "data": image_data}
            full_prompt = f"{system_prompt}\n\n{prompt}".strip() if system_prompt else prompt
            response = model.generate_content(
                [image_part, full_prompt],
                generation_config=genai.GenerationConfig(
                    max_output_tokens=max_new_tokens, temperature=0.2
                ),
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            return LLMResponse(
                text=response.text,
                latency_ms=latency_ms,
                model_id=self._model_id,
                provider="gemini",
            )
        except Exception as exc:
            raise LLMClientError(
                f"Gemini image analysis failed: {type(exc).__name__}: {str(exc)[:200]}"
            ) from exc


# ── Groq provider ────────────────────────────────────────────────────────────

class GroqProvider(BaseProvider):
    def __init__(self, api_key: str, model_id: str = "llama3-70b-8192") -> None:
        self._api_key = api_key
        self._model_id = model_id
        self._client = None

    def _get_client(self):
        if self._client is None:
            try:
                from groq import Groq  # noqa: PLC0415
                self._client = Groq(api_key=self._api_key)
                logger.info("Groq client initialised, model: %s", self._model_id)
            except ImportError as exc:
                raise LLMClientError(
                    "groq package is not installed. Run: pip install groq"
                ) from exc
            except Exception as exc:
                raise LLMClientError(
                    f"Failed to initialise Groq client. Error type: {type(exc).__name__}"
                ) from exc
        return self._client

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> LLMResponse:
        client = self._get_client()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        t0 = time.perf_counter()
        try:
            completion = client.chat.completions.create(
                model=self._model_id,
                messages=messages,
                max_tokens=max_new_tokens,
                temperature=temperature,
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            text = completion.choices[0].message.content or ""
            usage = completion.usage
            return LLMResponse(
                text=text,
                tokens_in=usage.prompt_tokens if usage else 0,
                tokens_out=usage.completion_tokens if usage else 0,
                latency_ms=latency_ms,
                model_id=self._model_id,
                provider="groq",
            )
        except Exception as exc:
            raise LLMClientError(
                f"Groq text generation failed: {type(exc).__name__}: {str(exc)[:200]}"
            ) from exc

    def analyze_image(
        self,
        image_base64: str,
        image_mime: str,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 1024,
    ) -> LLMResponse:
        # Use llama-3.2-11b-vision-preview for image analysis on Groq
        vision_model = "llama-3.2-11b-vision-preview"
        client = self._get_client()
        t0 = time.perf_counter()
        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{image_mime};base64,{image_base64}"},
                    },
                    {"type": "text", "text": prompt},
                ],
            })
            completion = client.chat.completions.create(
                model=vision_model,
                messages=messages,
                max_tokens=max_new_tokens,
                temperature=0.2,
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            text = completion.choices[0].message.content or ""
            usage = completion.usage
            return LLMResponse(
                text=text,
                tokens_in=usage.prompt_tokens if usage else 0,
                tokens_out=usage.completion_tokens if usage else 0,
                latency_ms=latency_ms,
                model_id=vision_model,
                provider="groq",
            )
        except Exception as exc:
            raise LLMClientError(
                f"Groq image analysis failed: {type(exc).__name__}: {str(exc)[:200]}"
            ) from exc


# ── Mock provider (development mode) ────────────────────────────────────────

_MOCK_DISCLAIMER = (
    "\n\n⚠️ [DEVELOPMENT MOCK MODE — NOT REAL AI OUTPUT] "
    "No LLM credentials are configured. This response is a placeholder "
    "for development and testing only."
)

_MOCK_DIAGNOSIS = """{
  "disease_name": "Late Blight (Mock)",
  "scientific_name": "Phytophthora infestans (Mock)",
  "symptoms": ["Brown necrotic lesions on leaves", "White fungal growth on underside", "Dark water-soaked spots"],
  "affected_plant_part": "leaves",
  "confidence": 0.75,
  "confidence_label": "Medium (Mock)",
  "alternatives": ["Early Blight", "Septoria Leaf Spot"],
  "image_quality": "clear",
  "disclaimer": "⚠️ DEVELOPMENT MOCK MODE — This is NOT a real AI diagnosis."
}"""

_MOCK_ADVISORY = """{
  "disease_summary": "DEVELOPMENT MOCK — This is NOT real agricultural advice. A fungal disease has been tentatively identified based on the uploaded image.",
  "immediate_actions": ["Remove and destroy infected plant material immediately", "Avoid overhead irrigation which spreads spores", "Improve air circulation around plants"],
  "preventive_measures": ["Rotate crops each season", "Use certified disease-free seed", "Maintain proper plant spacing"],
  "cultural_practices": ["Avoid working with plants when wet", "Remove crop debris after harvest"],
  "organic_alternatives": ["Neem oil spray (follow product label)", "Compost tea application"],
  "chemical_treatments": [{"product_type": "Fungicide (copper-based)", "application": "Follow product label for dosage and timing.", "safety_note": "Wear gloves, mask, and protective clothing. Keep away from children."}],
  "when_to_seek_expert": "If more than 30% of crop is affected, contact a certified plant pathologist immediately.",
  "safety_warnings": ["Always wear protective equipment when handling chemicals", "Follow all local agricultural regulations", "Store chemicals safely away from children and food"],
  "follow_up_monitoring": "Check affected plants every 2-3 days for symptom progression.",
  "advisory_text": "DEVELOPMENT MOCK MODE: Configure valid API credentials for real AI output. Based on the preliminary diagnosis, immediate action is recommended to prevent disease spread."
}"""

_MOCK_RESEARCH = """{
  "pathogen_info": "DEVELOPMENT MOCK — Phytophthora infestans is an oomycete pathogen that causes late blight on solanaceous crops. This is placeholder data.",
  "pathogen_type": "fungal",
  "disease_cycle": "Spores spread via wind and rain splash under cool, wet conditions (10-25 degrees C, >90% humidity).",
  "environmental_conditions": "Favours cool, moist weather. Symptoms worsen after rain events.",
  "regional_risk": "High in highland tropical zones during rainy season. Moderate risk in drier regions.",
  "economic_impact": "Can cause significant crop loss if untreated.",
  "integrated_management": ["Use resistant varieties", "Crop rotation", "Fungicide rotation to prevent resistance", "Remove and destroy infected material"],
  "resistance_management": "Rotate between fungicide chemical classes. Follow label instructions strictly.",
  "research_notes": "DEVELOPMENT MOCK MODE: Configure valid API credentials for real AI output.",
  "related_diseases": ["Early Blight (Alternaria solani)", "Septoria Leaf Spot", "Gray Leaf Spot"]
}"""

_MOCK_SAFETY = """{
  "safety_approved": true,
  "risk_level": "Low",
  "safety_modifications": [],
  "contradictions_found": [],
  "compliance_notes": ["All recommendations are general and label-referred", "No specific dosages were invented"],
  "missing_warnings": [],
  "fabricated_dosages_detected": false,
  "expert_consultation_recommended": false,
  "final_disclaimer": "DEVELOPMENT MOCK MODE: This is an AI-generated preliminary assessment for informational purposes only. It is NOT a confirmed laboratory diagnosis.",
  "quality_score": 0.85
}"""


class MockProvider(BaseProvider):
    """
    Explicitly labelled mock provider for development when no credentials exist.
    Every response includes a prominent warning that it is not real AI output.
    """

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> LLMResponse:
        logger.warning("MOCK MODE: returning mock text response (no credentials configured)")
        # Choose mock based on agent system_prompt identity (most reliable signal)
        sp_lower = system_prompt.lower()
        if "safety and quality assurance officer" in sp_lower:
            text = _MOCK_SAFETY
        elif "research scientist" in sp_lower or "plant pathology" in sp_lower:
            text = _MOCK_RESEARCH
        elif "extension officer" in sp_lower:
            text = _MOCK_ADVISORY
        # Fallback: use prompt keywords
        elif "safety" in sp_lower and "compliance" in sp_lower:
            text = _MOCK_SAFETY
        elif "research" in sp_lower or "pathogen" in sp_lower:
            text = _MOCK_RESEARCH
        elif "advisory" in prompt.lower() or "farmer" in prompt.lower():
            text = _MOCK_ADVISORY
        else:
            text = f"Mock response for: {prompt[:100]}{_MOCK_DISCLAIMER}"
        return LLMResponse(
            text=text,
            tokens_in=100,
            tokens_out=200,
            latency_ms=50.0,
            model_id="mock-model",
            provider="mock",
            is_mock=True,
        )

    def analyze_image(
        self,
        image_base64: str,
        image_mime: str,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 1024,
    ) -> LLMResponse:
        logger.warning("MOCK MODE: returning mock vision response (no credentials configured)")
        return LLMResponse(
            text=_MOCK_DIAGNOSIS,
            tokens_in=150,
            tokens_out=250,
            latency_ms=80.0,
            model_id="mock-vision-model",
            provider="mock",
            is_mock=True,
        )


# ── LLMClient facade ─────────────────────────────────────────────────────────

class LLMClient:
    """
    Provider-agnostic facade over all LLM providers.

    Agents reference only LLMClient — never a provider directly.
    """

    def __init__(self, provider: Optional[BaseProvider] = None) -> None:
        self._provider = provider

    @classmethod
    def from_config(cls, config) -> "LLMClient":
        """Build LLMClient from AppConfig, selecting appropriate provider."""
        p = config.llm_provider

        if p == "mock" or config.is_mock_mode:
            logger.warning(
                "⚠️  DEVELOPMENT MOCK MODE active — real API calls are disabled. "
                "Set LLM_PROVIDER=watsonx (or gemini/groq) with valid credentials to use real AI."
            )
            return cls(provider=MockProvider())

        if p == "watsonx":
            if not config.has_watsonx_credentials:
                logger.warning(
                    "watsonx provider selected but credentials are missing. "
                    "Falling back to MOCK MODE."
                )
                return cls(provider=MockProvider())
            return cls(
                provider=WatsonxProvider(
                    api_key=config.watsonx_api_key,
                    project_id=config.watsonx_project_id,
                    url=config.watsonx_url,
                    text_model_id=config.watsonx_model_id,
                    vision_model_id=config.watsonx_vision_model,
                )
            )

        if p == "gemini":
            if not config.has_gemini_credentials:
                logger.warning("Gemini credentials missing — falling back to MOCK MODE.")
                return cls(provider=MockProvider())
            return cls(
                provider=GeminiProvider(
                    api_key=config.gemini_api_key,
                    model_id=config.gemini_model_id,
                )
            )

        if p == "groq":
            if not config.has_groq_credentials:
                logger.warning("Groq credentials missing — falling back to MOCK MODE.")
                return cls(provider=MockProvider())
            return cls(
                provider=GroqProvider(
                    api_key=config.groq_api_key,
                    model_id=config.groq_model_id,
                )
            )

        # Unknown provider — safe fallback
        logger.error("Unknown provider '%s' — falling back to MOCK MODE.", p)
        return cls(provider=MockProvider())

    @property
    def is_mock(self) -> bool:
        return isinstance(self._provider, MockProvider)

    @property
    def provider_name(self) -> str:
        if isinstance(self._provider, WatsonxProvider):
            return "watsonx"
        if isinstance(self._provider, GeminiProvider):
            return "gemini"
        if isinstance(self._provider, GroqProvider):
            return "groq"
        return "mock"

    def generate_text(
        self,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> LLMResponse:
        if self._provider is None:
            raise LLMClientError("LLMClient has no provider configured.")
        return self._provider.generate_text(
            prompt=prompt,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    def analyze_image(
        self,
        image_base64: str,
        image_mime: str,
        prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 1024,
    ) -> LLMResponse:
        if self._provider is None:
            raise LLMClientError("LLMClient has no provider configured.")
        if isinstance(self._provider, WatsonxProvider):
            # Ensure we're using the vision model, not the text model
            pass
        return self._provider.analyze_image(
            image_base64=image_base64,
            image_mime=image_mime,
            prompt=prompt,
            system_prompt=system_prompt,
            max_new_tokens=max_new_tokens,
        )
