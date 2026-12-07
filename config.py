"""
Centralised configuration loader for Agri Doctor.

Reads from:
1. Streamlit secrets (st.secrets) when running on Streamlit Cloud
2. Environment variables / .env file (local development)

API keys are NEVER logged or printed.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── IBM watsonx.ai ──────────────────────────────────────────────
    watsonx_api_key: str = Field(default="", alias="WATSONX_API_KEY")
    watsonx_project_id: str = Field(default="", alias="WATSONX_PROJECT_ID")
    watsonx_url: str = Field(
        default="https://us-south.ml.cloud.ibm.com", alias="WATSONX_URL"
    )
    watsonx_model_id: str = Field(
        default="ibm/granite-4-h-small", alias="WATSONX_MODEL_ID"
    )
    watsonx_vision_model: str = Field(
        default="mistralai/mistral-small-3-1-24b-instruct-2503",
        alias="WATSONX_VISION_MODEL",
    )

    # ── Provider selection ──────────────────────────────────────────
    llm_provider: str = Field(default="watsonx", alias="LLM_PROVIDER")

    # ── Google Gemini ───────────────────────────────────────────────
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model_id: str = Field(default="gemini-1.5-pro", alias="GEMINI_MODEL_ID")

    # ── Groq ────────────────────────────────────────────────────────
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model_id: str = Field(default="llama3-70b-8192", alias="GROQ_MODEL_ID")

    # ── Operational guardrails ──────────────────────────────────────
    max_agent_timeout_seconds: int = Field(default=30, alias="MAX_AGENT_TIMEOUT_SECONDS")
    max_tokens_per_request: int = Field(default=2000, alias="MAX_TOKENS_PER_REQUEST")
    max_requests_per_minute: int = Field(default=20, alias="MAX_REQUESTS_PER_MINUTE")
    max_agent_iterations: int = Field(default=3, alias="MAX_AGENT_ITERATIONS")
    max_cost_per_session_usd: float = Field(
        default=0.10, alias="MAX_COST_PER_SESSION_USD"
    )
    max_retries: int = Field(default=3, alias="MAX_RETRIES")

    # ── Guardrail toggles ───────────────────────────────────────────
    guardrails_input_enabled: bool = Field(default=True, alias="GUARDRAILS_INPUT_ENABLED")
    guardrails_output_enabled: bool = Field(default=True, alias="GUARDRAILS_OUTPUT_ENABLED")
    guardrails_tool_enabled: bool = Field(default=True, alias="GUARDRAILS_TOOL_ENABLED")
    guardrails_data_enabled: bool = Field(default=True, alias="GUARDRAILS_DATA_ENABLED")
    guardrails_security_enabled: bool = Field(
        default=True, alias="GUARDRAILS_SECURITY_ENABLED"
    )
    guardrails_operational_enabled: bool = Field(
        default=True, alias="GUARDRAILS_OPERATIONAL_ENABLED"
    )
    guardrails_human_in_loop_enabled: bool = Field(
        default=True, alias="GUARDRAILS_HUMAN_IN_LOOP_ENABLED"
    )
    guardrails_multi_agent_enabled: bool = Field(
        default=True, alias="GUARDRAILS_MULTI_AGENT_ENABLED"
    )
    guardrails_ethical_enabled: bool = Field(
        default=True, alias="GUARDRAILS_ETHICAL_ENABLED"
    )

    # ── Database ────────────────────────────────────────────────────
    db_path: str = Field(default="database/agri_doctor.db", alias="DB_PATH")

    # ── Image validation ────────────────────────────────────────────
    max_image_size_mb: float = Field(default=10.0)
    min_image_dimension: int = Field(default=100)
    allowed_image_types: list[str] = Field(
        default=["image/jpeg", "image/png", "image/jpg"]
    )

    @field_validator("llm_provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        allowed = {"watsonx", "gemini", "groq", "mock"}
        v_lower = v.lower().strip()
        if v_lower not in allowed:
            raise ValueError(f"LLM_PROVIDER must be one of {allowed}, got '{v}'")
        return v_lower

    @property
    def is_mock_mode(self) -> bool:
        return self.llm_provider == "mock"

    @property
    def has_watsonx_credentials(self) -> bool:
        return bool(self.watsonx_api_key and self.watsonx_project_id)

    @property
    def has_gemini_credentials(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def has_groq_credentials(self) -> bool:
        return bool(self.groq_api_key)

    def safe_summary(self) -> dict:
        """Return config summary WITHOUT any secrets for display/logging."""
        return {
            "llm_provider": self.llm_provider,
            "text_model": self.watsonx_model_id if self.llm_provider == "watsonx" else (
                self.gemini_model_id if self.llm_provider == "gemini" else self.groq_model_id
            ),
            "vision_model": self.watsonx_vision_model,
            "max_tokens": self.max_tokens_per_request,
            "max_retries": self.max_retries,
            "db_path": self.db_path,
            "is_mock_mode": self.is_mock_mode,
            "has_watsonx_creds": self.has_watsonx_credentials,
            "has_gemini_creds": self.has_gemini_credentials,
            "has_groq_creds": self.has_groq_credentials,
        }


def _load_from_streamlit_secrets() -> Optional[AppConfig]:
    """
    Try to build AppConfig from Streamlit secrets.
    Returns None if not running on Streamlit Cloud or secrets unavailable.
    """
    try:
        import streamlit as st  # noqa: PLC0415

        secrets = st.secrets
        if not secrets or len(secrets) == 0:
            return None

        overrides: dict = {}
        mapping = {
            "WATSONX_API_KEY": "watsonx_api_key",
            "WATSONX_PROJECT_ID": "watsonx_project_id",
            "WATSONX_URL": "watsonx_url",
            "WATSONX_MODEL_ID": "watsonx_model_id",
            "WATSONX_VISION_MODEL": "watsonx_vision_model",
            "LLM_PROVIDER": "llm_provider",
            "GEMINI_API_KEY": "gemini_api_key",
            "GEMINI_MODEL_ID": "gemini_model_id",
            "GROQ_API_KEY": "groq_api_key",
            "GROQ_MODEL_ID": "groq_model_id",
        }
        for secret_key, field_name in mapping.items():
            if secret_key in secrets:
                overrides[field_name] = secrets[secret_key]

        if overrides:
            return AppConfig(**overrides)
    except Exception:  # noqa: BLE001
        pass
    return None


@lru_cache(maxsize=1)
def get_config() -> AppConfig:
    """
    Return the singleton AppConfig instance.
    Checks Streamlit secrets first, then .env / environment variables.
    """
    st_config = _load_from_streamlit_secrets()
    if st_config is not None:
        return st_config
    return AppConfig()


def reset_config_cache() -> None:
    """Call this in tests to reset the cached config."""
    get_config.cache_clear()
