# Agri Doctor — Implementation Plan

## Top-Level Overview

**Goal:** Build a production-quality Agentic AI web application called **Agri Doctor** that helps farmers diagnose crop diseases from uploaded images and receive actionable, safe remediation advice.

**Scope:** Five-agent architecture powered by IBM watsonx.ai (Granite 4 H Small for text, configurable vision model for image analysis), delivered via a Streamlit UI, backed by SQLite persistence, protected by nine categories of guardrails, and monitored via an LLM/Agent performance dashboard.

**Approach:** Greenfield Python project structured in discrete, testable layers — agents → guardrails → database → UI → dashboard → tests → deployment.

**Primary LLM Provider:** IBM watsonx.ai  
**Primary Text Model:** `ibm/granite-4-h-small`  
**Primary Vision Model:** `mistralai/mistral-small-3-1-24b-instruct-2503` (configurable)  
**Secondary/Fallback Providers:** Google Gemini, Groq (configurable via `.env`)

---

## Project Structure

```
agri_doctor/
├── .env                        # API credentials (never committed)
├── .env.example                # Template with placeholder values
├── requirements.txt
├── app.py                      # Streamlit entry point
├── config.py                   # Centralised configuration loader
├── agents/
│   ├── __init__.py
│   ├── base_agent.py           # Abstract base class for all agents
│   ├── pathologist_agent.py    # Agent 1 — Crop Disease Diagnosis
│   ├── extension_officer_agent.py  # Agent 2 — Remedial Action Report
│   ├── research_agent.py       # Agent 3 — Agricultural Research
│   ├── safety_agent.py         # Agent 4 — Safety and Quality Assurance
│   └── supervisor_agent.py     # Agent 5 — Orchestrator
├── guardrails/
│   ├── __init__.py
│   ├── input_guardrails.py
│   ├── output_guardrails.py
│   ├── tool_guardrails.py
│   ├── data_guardrails.py
│   ├── security_guardrails.py
│   ├── operational_guardrails.py
│   ├── human_in_loop_guardrails.py
│   ├── multi_agent_guardrails.py
│   └── ethical_guardrails.py
├── database/
│   ├── __init__.py
│   ├── models.py               # Pydantic models + SQLite schema
│   ├── db_manager.py           # CRUD operations
│   └── agri_doctor.db          # SQLite file (auto-created)
├── evaluation/
│   ├── __init__.py
│   ├── metrics_collector.py    # Collects raw metrics per agent call
│   ├── evaluator.py            # Computes evaluation scores
│   └── dashboard.py            # Streamlit dashboard components
├── ui/
│   ├── __init__.py
│   ├── components.py           # Reusable Streamlit widgets
│   ├── sidebar.py              # API key input, model selector
│   └── report_exporter.py      # Download advisory as .txt
├── utils/
│   ├── __init__.py
│   ├── image_utils.py          # Image validation, encoding
│   ├── llm_client.py           # Unified watsonx.ai / Gemini / Groq client
│   └── logger.py               # Structured logging
└── tests/
    ├── conftest.py
    ├── test_agents.py
    ├── test_guardrails.py
    ├── test_database.py
    ├── test_evaluation.py
    └── test_ui.py
```

---

## Sub-Tasks

---

### Sub-Task 1 — Project Scaffolding and Configuration

**Intent:** Establish the project skeleton, dependency management, and configuration layer so every subsequent sub-task has a stable foundation.

**Expected Outcomes:**
- `requirements.txt` lists all dependencies with pinned versions.
- `.env.example` documents all required environment variables.
- `config.py` loads and validates configuration via Pydantic `BaseSettings`.
- Directory structure with `__init__.py` files is in place.

**Todo List:**
1. Create directory tree with all `__init__.py` files.
2. Write `requirements.txt` (ibm-watsonx-ai, streamlit, pydantic, pydantic-settings, pillow, python-dotenv, pytest, pytest-mock, rouge-score, scikit-learn, pandas, plotly).
3. Write `.env.example` with all variables documented.
4. Write `config.py` using `pydantic_settings.BaseSettings` to validate `WATSONX_API_KEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL`, `WATSONX_MODEL_ID`, `WATSONX_VISION_MODEL`, and optional Gemini/Groq keys.
5. Write `utils/logger.py` for structured logging.

**Required Python Modules:** `pydantic-settings`, `python-dotenv`  
**Dependencies:** None (foundational)  
**API Requirements:** None  
**Testing Approach:** Assert `config.py` raises `ValidationError` when required keys are missing.  
**Status:** `[ ] pending`

---

### Sub-Task 2 — LLM Client (Unified Provider Abstraction)

**Intent:** Create a single `llm_client.py` that wraps IBM watsonx.ai, Google Gemini, and Groq behind a common interface so agents never reference a provider directly.

**Expected Outcomes:**
- `LLMClient.generate_text(prompt, system_prompt)` works with watsonx.ai.
- `LLMClient.analyze_image(image_bytes, prompt)` works with the configured vision model.
- Provider is selected by `LLM_PROVIDER` env var (default: `watsonx`).
- API errors raise `LLMClientError` with safe messages (no key exposure).

**Todo List:**
1. Implement `WatsonxProvider` using `ibm_watsonx_ai.foundation_models.ModelInference`.
2. Implement vision call using `ibm_watsonx_ai` multimodal endpoint (or fallback to Gemini if model is non-IBM).
3. Implement `GeminiProvider` using `google-generativeai`.
4. Implement `GroqProvider` using `groq` SDK.
5. Write provider factory and `LLMClient` facade.
6. Add token counting and latency measurement to every call (feeds evaluation metrics).

**Required Python Modules:** `ibm-watsonx-ai`, `google-generativeai`, `groq`  
**Dependencies:** Sub-Task 1  
**API Requirements:** `WATSONX_API_KEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL`  
**Testing Approach:** Mock provider calls; assert correct model routing; assert no key in error messages.  
**Status:** `[ ] pending`

---

### Sub-Task 3 — Database Layer

**Intent:** Persist all diagnoses, advisories, agent interactions, guardrail events, and metrics in SQLite for auditability and dashboard queries.

**Expected Outcomes:**
- Tables: `sessions`, `diagnoses`, `agent_logs`, `guardrail_events`, `metrics`.
- Pydantic models validate every record before insert.
- `db_manager.py` exposes typed CRUD functions.
- Database is auto-created on first run.

**Todo List:**
1. Define SQLite schema (see `database_design.md`).
2. Write Pydantic models in `models.py`.
3. Implement `DatabaseManager` with connection pooling via `sqlite3.connect`.
4. Add `save_session`, `save_diagnosis`, `log_agent_event`, `log_guardrail_event`, `save_metric` methods.
5. Add `get_recent_sessions`, `get_metrics_by_agent`, `get_guardrail_summary` for dashboard.

**Required Python Modules:** `sqlite3` (stdlib), `pydantic`  
**Dependencies:** Sub-Task 1  
**API Requirements:** None  
**Testing Approach:** In-memory SQLite fixture; assert round-trip save/retrieve; assert Pydantic validation rejects bad data.  
**Status:** `[ ] pending`

---

### Sub-Task 4 — Base Agent and Five Agent Implementations

**Intent:** Implement the five-agent system with clear responsibilities, structured inputs/outputs, and agent-to-agent message passing.

**Expected Outcomes:**
- `BaseAgent` enforces `run(context: AgentContext) -> AgentResult` contract.
- `PathologistAgent` analyzes crop image and returns structured diagnosis.
- `ExtensionOfficerAgent` generates farmer-friendly remediation from diagnosis.
- `AgriculturalResearchAgent` enriches diagnosis with scientific context.
- `SafetyAgent` validates all outputs for safety compliance.
- `SupervisorAgent` orchestrates the pipeline and resolves conflicts.

**Todo List:**
1. Define `AgentContext` and `AgentResult` Pydantic models.
2. Implement `BaseAgent` abstract class with retry logic and execution-time tracking.
3. Implement `PathologistAgent` — vision LLM call, structured output parsing.
4. Implement `ExtensionOfficerAgent` — text LLM call with diagnosis as context.
5. Implement `AgriculturalResearchAgent` — text LLM call for scientific enrichment.
6. Implement `SafetyAgent` — validates chemical recommendations, adds disclaimers.
7. Implement `SupervisorAgent` — sequentially calls agents 1→2→3→4, aggregates results, calls safety check, returns final report.

**Required Python Modules:** `pydantic`, `abc`  
**Dependencies:** Sub-Tasks 1, 2, 3  
**API Requirements:** watsonx.ai text + vision  
**Testing Approach:** Mock LLMClient; assert each agent produces a valid `AgentResult`; assert supervisor correctly sequences calls.  
**Status:** `[ ] pending`

---

### Sub-Task 5 — Guardrails (All Nine Categories)

**Intent:** Implement all nine guardrail categories as a middleware layer that wraps agent inputs and outputs.

**Expected Outcomes:**
- Each guardrail module exposes `validate_input(data)` and/or `validate_output(data)` returning `GuardrailResult`.
- Guardrail violations are logged to the `guardrail_events` table.
- All nine categories function and can be individually enabled/disabled via config.

**Todo List:**
1. Define `GuardrailResult` Pydantic model with `passed: bool`, `violations: list[str]`, `sanitized_data: Any`.
2. Implement `InputGuardrails` — prompt injection detection, PII masking, content filter.
3. Implement `OutputGuardrails` — hallucination flag, toxicity score, format validation.
4. Implement `ToolGuardrails` — API call permission checks.
5. Implement `DataGuardrails` — PII masking on stored records, role-based access stubs.
6. Implement `SecurityGuardrails` — jailbreak heuristics, SQL injection check, credential scan.
7. Implement `OperationalGuardrails` — token budget, execution timeout, iteration cap, rate limit counter.
8. Implement `HumanInLoopGuardrails` — flag critical outputs for manual review in UI.
9. Implement `MultiAgentGuardrails` — loop detection, cross-agent output consistency check.
10. Implement `EthicalGuardrails` — bias detection stub, explainability tagging, audit trail appender.

**Required Python Modules:** `re`, `time`, `hashlib`, `pydantic`  
**Dependencies:** Sub-Tasks 1, 3  
**API Requirements:** None (rule-based; LLM-based toxicity is optional)  
**Testing Approach:** Unit tests with crafted malicious/benign inputs; assert guardrail blocks or passes appropriately.  
**Status:** `[ ] pending`

---

### Sub-Task 6 — Evaluation and Metrics Dashboard

**Intent:** Collect per-call metrics and render an LLM and Agent Performance Dashboard in Streamlit.

**Expected Outcomes:**
- `MetricsCollector` captures latency, token counts, cost estimates, guardrail events per agent call.
- `Evaluator` computes ROUGE, semantic similarity, hallucination rate, task completion rate, and other metrics defined in the spec.
- Dashboard tab in Streamlit shows charts for all six metric categories from the spec.

**Todo List:**
1. Implement `MetricsCollector` class that wraps each agent call.
2. Implement `Evaluator.compute_rouge`, `compute_task_completion_rate`, `compute_guardrail_intervention_rate`, `compute_cost_per_request`.
3. Implement `dashboard.py` with Plotly charts using `st.plotly_chart`.
4. Add a "Dashboard" tab to the Streamlit app.
5. Populate dashboard from live SQLite metrics data.

**Required Python Modules:** `rouge-score`, `scikit-learn`, `pandas`, `plotly`  
**Dependencies:** Sub-Tasks 1, 3, 4, 5  
**API Requirements:** None  
**Testing Approach:** Assert `MetricsCollector` records correct latency; assert `Evaluator` returns expected scores on fixture data.  
**Status:** `[ ] pending`

---

### Sub-Task 7 — Streamlit User Interface

**Intent:** Build the complete Streamlit UI following the spec: image uploader, diagnosis display, advisory report, download button, and dashboard tab.

**Expected Outcomes:**
- `app.py` runs with `streamlit run app.py` with no errors.
- Sidebar collects API key (password field), LLM provider selection, and model name.
- Main area: image uploader → Diagnose button → progress bar → tabbed output (Diagnosis, Advisory, Research, Safety, Full Report).
- Download button exports full report as `.txt`.
- Dashboard tab renders all metric charts.
- Clear error messages for missing API key, invalid image, or agent failure.

**Todo List:**
1. Write `ui/sidebar.py` with API key field and provider selector.
2. Write `ui/components.py` with reusable result cards.
3. Write `ui/report_exporter.py` to generate downloadable `.txt` report.
4. Write `app.py` wiring everything together.
5. Add AI disclaimer banner at top of every page.
6. Add session state management for multi-step workflow.

**Required Python Modules:** `streamlit`, `pillow`  
**Dependencies:** Sub-Tasks 1–6  
**API Requirements:** Credentials entered by user at runtime  
**Testing Approach:** Streamlit testing with `streamlit.testing.v1`; mock agent calls; assert UI elements render.  
**Status:** `[ ] pending`

---

### Sub-Task 8 — Tests, CI, and GitHub

**Intent:** Achieve full unit and integration test coverage and configure GitHub Actions CI.

**Expected Outcomes:**
- `pytest` runs all tests from `tests/` without real API calls.
- Coverage report generated.
- `.github/workflows/ci.yml` runs lint (flake8) and tests on every push.
- `README.md` documents setup, run instructions, and architecture summary.

**Todo List:**
1. Write `tests/conftest.py` with shared fixtures (mock LLMClient, in-memory DB, sample image).
2. Write `tests/test_agents.py` covering all five agents.
3. Write `tests/test_guardrails.py` covering all nine guardrail categories.
4. Write `tests/test_database.py` covering CRUD and schema validation.
5. Write `tests/test_evaluation.py` covering metric computations.
6. Write `.github/workflows/ci.yml`.
7. Write `README.md`.

**Required Python Modules:** `pytest`, `pytest-mock`, `flake8`  
**Dependencies:** Sub-Tasks 1–7  
**API Requirements:** None (all mocked)  
**Testing Approach:** This is the testing sub-task; target >80% coverage.  
**Status:** `[ ] pending`

---

### Sub-Task 9 — Deployment

**Intent:** Prepare the application for Streamlit Cloud deployment and document the full deployment procedure.

**Expected Outcomes:**
- `requirements.txt` is Streamlit Cloud compatible.
- `.streamlit/config.toml` configures theme and server settings.
- `secrets.toml` template documents how to inject credentials in Streamlit Cloud.
- `deployment_plan.md` provides step-by-step deployment instructions.

**Todo List:**
1. Write `.streamlit/config.toml`.
2. Write `.streamlit/secrets.toml.example`.
3. Update `config.py` to read from `st.secrets` when env vars are absent.
4. Verify `requirements.txt` has no Windows-only or platform-specific packages.
5. Document deployment steps in `deployment_plan.md`.

**Required Python Modules:** `streamlit`  
**Dependencies:** Sub-Tasks 1–8  
**API Requirements:** All credentials injected via Streamlit Cloud Secrets  
**Testing Approach:** Manual smoke test after deploy; assert app loads without errors.  
**Status:** `[ ] pending`

---

## External Credentials Required

| Credential | Source | Required |
|---|---|---|
| `WATSONX_API_KEY` | IBM Cloud IAM | Yes |
| `WATSONX_PROJECT_ID` | IBM watsonx.ai project | Yes |
| `WATSONX_URL` | `https://us-south.ml.cloud.ibm.com` | Yes |
| `WATSONX_MODEL_ID` | `ibm/granite-4-h-small` | Yes |
| `WATSONX_VISION_MODEL` | `mistralai/mistral-small-3-1-24b-instruct-2503` | Yes |
| `GEMINI_API_KEY` | Google AI Studio | Optional |
| `GROQ_API_KEY` | console.groq.com | Optional |

---

## Technical Limitations and Notes

1. **Vision on watsonx.ai:** `mistralai/mistral-small-3-1-24b-instruct-2503` supports image inputs via the watsonx.ai multimodal inference endpoint. If unavailable in the target region, `gemini-1.5-pro` or `llava-v1.5-7b` on Groq are the fallbacks.
2. **`ibm/granite-4-h-small`:** Text-only model. All image analysis must route through the vision model.
3. **SQLite concurrency:** Single-writer; sufficient for a single-instance Streamlit app.
4. **Guardrail accuracy:** Rule-based guardrails (regex, heuristics). No secondary LLM-based toxicity scoring is required unless explicitly enabled.
5. **Cost estimation:** Based on published watsonx.ai token pricing; computed at runtime from token counts.

---

## Phase-Wise Implementation Checklist

### Phase 1 — Foundation
- [ ] Sub-Task 1: Project scaffolding and configuration
- [ ] Sub-Task 2: LLM client (unified provider abstraction)
- [ ] Sub-Task 3: Database layer

### Phase 2 — Core Intelligence
- [ ] Sub-Task 4: Five-agent implementations

### Phase 3 — Safety and Quality
- [ ] Sub-Task 5: All nine guardrail categories
- [ ] Sub-Task 6: Evaluation and metrics dashboard

### Phase 4 — User Interface
- [ ] Sub-Task 7: Streamlit user interface

### Phase 5 — Delivery
- [ ] Sub-Task 8: Tests, CI, and GitHub
- [ ] Sub-Task 9: Deployment
