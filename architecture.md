# Agri Doctor — System Architecture

## 1. Architecture Overview

Agri Doctor is a layered Agentic AI application. Each layer has a single responsibility and communicates only with its adjacent layers via typed Pydantic interfaces.

```
┌─────────────────────────────────────────────────────────────┐
│                   Streamlit User Interface                  │
│         (app.py + ui/ — sidebar, components, exporter)      │
└───────────────────────────┬─────────────────────────────────┘
                            │  AgentRequest (image + text)
┌───────────────────────────▼─────────────────────────────────┐
│              Supervisor & Orchestrator Agent                │
│     (coordinates pipeline, resolves conflicts, aggregates)  │
└──┬──────────────┬────────────────────┬──────────────────────┘
   │              │                    │
   ▼              ▼                    ▼
Pathologist   Extension Officer    Agricultural
  Agent           Agent            Research Agent
(image →      (diagnosis →         (enriches with
 diagnosis)    advisory)            science refs)
   │              │                    │
   └──────────────┴──────────┬─────────┘
                             ▼
                    Safety & QA Agent
              (validates all outputs for safety)
                             │
                    GuardrailMiddleware
              (9 categories wrap all agent calls)
                             │
                   Database Layer (SQLite)
              (sessions, diagnoses, logs, metrics)
                             │
                    LLM Client (Unified)
           (watsonx.ai primary | Gemini | Groq fallback)
```

---

## 2. Technology Stack

| Layer | Technology | Version |
|---|---|---|
| Language | Python | 3.11+ |
| Web Framework | Streamlit | 1.35+ |
| Primary LLM | IBM watsonx.ai | — |
| Text Model | `ibm/granite-4-h-small` | Granite 4 |
| Vision Model | `mistralai/mistral-small-3-1-24b-instruct-2503` | configurable |
| Fallback LLM | Google Gemini | 1.5 Pro |
| Fallback LLM 2 | Groq (LLaMA 3) | 70b |
| Data Validation | Pydantic | 2.x |
| Configuration | pydantic-settings | 2.x |
| Database | SQLite | stdlib |
| Visualisation | Plotly | 5.x |
| Data Processing | Pandas | 2.x |
| Image Processing | Pillow | 10.x |
| Testing | Pytest + pytest-mock | 8.x |
| Metrics | rouge-score, scikit-learn | — |
| Logging | Python stdlib logging | — |

---

## 3. Five-Agent Architecture

### Agent 1 — Pathologist Agent

| Property | Value |
|---|---|
| **Responsibility** | Analyze a crop/plant-leaf image to identify disease, symptoms, confidence level, and alternative diagnoses. |
| **Input** | `AgentContext` with `image_bytes: bytes`, `image_mime: str`, `user_query: str` |
| **Output** | `AgentResult` with `disease_name`, `symptoms: list[str]`, `confidence: float`, `alternatives: list[str]`, `is_clear_image: bool` |
| **LLM Call** | Vision model (multimodal) |
| **Guardrails** | Input (image format, PII), Output (hallucination flag, format validation) |
| **Fallback** | If image is unclear, returns structured `needs_clearer_image` flag instead of guessing |

### Agent 2 — Extension Officer Agent

| Property | Value |
|---|---|
| **Responsibility** | Generate a farmer-friendly advisory from the Pathologist's diagnosis. |
| **Input** | `AgentContext` including Pathologist's `AgentResult` |
| **Output** | `AgentResult` with `immediate_actions: list[str]`, `preventive_measures: list[str]`, `chemical_treatments: list[str]`, `safety_warnings: list[str]`, `advisory_text: str` |
| **LLM Call** | Text model (`ibm/granite-4-h-small`) |
| **Guardrails** | Output (no invented dosages, disclaimer present, toxicity check) |
| **Fallback** | If disease unidentified, recommends expert consultation |

### Agent 3 — Agricultural Research Agent

| Property | Value |
|---|---|
| **Responsibility** | Enrich diagnosis with scientific context — pathogen biology, crop susceptibility, regional prevalence, and research-backed treatment options. |
| **Input** | `AgentContext` including Pathologist's diagnosis |
| **Output** | `AgentResult` with `pathogen_info: str`, `scientific_name: str`, `regional_risk: str`, `research_references: list[str]` |
| **LLM Call** | Text model |
| **Guardrails** | Output (factual accuracy tag, hallucination flag) |
| **Notes** | Runs in parallel with Extension Officer when Supervisor supports concurrency |

### Agent 4 — Safety and Quality Assurance Agent

| Property | Value |
|---|---|
| **Responsibility** | Review all previous agents' outputs for safety compliance — pesticide safety, label accuracy, regulatory warnings, chemical handling instructions. |
| **Input** | `AgentContext` with all prior `AgentResult` objects |
| **Output** | `AgentResult` with `safety_approved: bool`, `safety_modifications: list[str]`, `compliance_notes: list[str]`, `final_disclaimer: str` |
| **LLM Call** | Text model |
| **Guardrails** | Multi-agent (cross-output consistency), Ethical (bias, audit trail) |

### Agent 5 — Supervisor and Orchestrator Agent

| Property | Value |
|---|---|
| **Responsibility** | Coordinate the full pipeline. Dispatch tasks to agents 1–4 in correct order, aggregate results, detect loops, resolve conflicts, and produce the unified final report. |
| **Input** | Raw `AgentRequest` from UI |
| **Output** | `FinalReport` Pydantic model with all agent outputs, evaluation metadata, and downloadable text |
| **LLM Call** | Text model (for final synthesis only) |
| **Guardrails** | All nine categories applied at the orchestration level |
| **Notes** | Maintains execution state machine; enforces max iteration limit (default: 3) |

---

## 4. Agent Communication Architecture

### Message Passing Protocol

All inter-agent communication uses typed Pydantic models. No raw strings or dicts are passed between agents.

```python
# Core types
class AgentContext(BaseModel):
    session_id: str
    image_bytes: bytes | None
    image_mime: str | None
    user_query: str
    prior_results: dict[str, AgentResult]  # keyed by agent name
    metadata: dict[str, Any]

class AgentResult(BaseModel):
    agent_name: str
    success: bool
    output: dict[str, Any]       # agent-specific structured output
    raw_text: str                 # full LLM response
    tokens_in: int
    tokens_out: int
    latency_ms: float
    guardrail_flags: list[str]
    timestamp: datetime
```

### Execution Sequence

```
Supervisor receives AgentRequest
    │
    ├─► Guardrail: InputGuardrails.validate_input(request)
    │
    ├─► PathologistAgent.run(context)
    │       └─► Guardrail: validate_input + validate_output
    │
    ├─► [context enriched with Pathologist result]
    │
    ├─► ExtensionOfficerAgent.run(context)   ─── parallel ───►  ResearchAgent.run(context)
    │       └─► Guardrail: validate_output           └─► Guardrail: validate_output
    │
    ├─► [context enriched with both results]
    │
    ├─► SafetyAgent.run(context)
    │       └─► Guardrail: validate_output + EthicalGuardrails
    │
    ├─► Supervisor synthesizes FinalReport
    │       └─► Guardrail: MultiAgentGuardrails.check_consistency
    │
    └─► Return FinalReport to UI
```

---

## 5. IBM watsonx.ai Integration

### Authentication

```
IBM IAM Token  ←── WATSONX_API_KEY
       │
       └──► ibm_watsonx_ai.credentials.Credentials(url, apikey)
                   │
                   └──► ModelInference(model_id, credentials, project_id)
```

### Text Generation Call

- **Client:** `ibm_watsonx_ai.foundation_models.ModelInference`
- **Method:** `model.generate_text(prompt, params=TextGenParameters(...))`
- **Parameters:** `max_new_tokens`, `temperature`, `top_p`, `repetition_penalty`

### Vision / Multimodal Call

- **Model:** `mistralai/mistral-small-3-1-24b-instruct-2503` on watsonx.ai
- **Method:** `model.generate(messages=[{"role": "user", "content": [{"type": "image_url", ...}, {"type": "text", ...}]}])`
- **Image encoding:** Base64-encoded JPEG/PNG passed as `data:image/jpeg;base64,...`

### Configurable Provider Architecture

The `LLM_PROVIDER` environment variable selects the active provider:

| `LLM_PROVIDER` | Text Model Used | Vision Model Used |
|---|---|---|
| `watsonx` (default) | `ibm/granite-4-h-small` | `mistralai/mistral-small-3-1-24b-instruct-2503` on watsonx |
| `gemini` | `gemini-1.5-pro` | `gemini-1.5-pro` (native multimodal) |
| `groq` | `llama3-70b-8192` | Groq LLaVA endpoint |

The `LLMClient` facade exposes provider-agnostic methods. Agents reference only `LLMClient`; they have zero knowledge of which provider is active.

---

## 6. Image Analysis Pipeline

```
User uploads image (JPG/JPEG/PNG)
        │
        ▼
ImageValidator (utils/image_utils.py)
  • Checks MIME type
  • Checks file size (max 10 MB)
  • Checks minimum resolution (100×100 px)
  • Checks image is not corrupt
        │
        ▼
InputGuardrails
  • Checks for embedded PII metadata (EXIF GPS stripping)
  • Checks for adversarial pixel patterns (heuristic)
        │
        ▼
ImageEncoder
  • Resizes to max 1024×1024 for cost efficiency
  • Encodes to Base64
  • Returns (base64_string, mime_type)
        │
        ▼
PathologistAgent
  • Sends multimodal prompt to vision LLM
  • Requests structured JSON output:
    {
      "disease": str,
      "symptoms": [str],
      "confidence": float (0–1),
      "alternatives": [str],
      "image_quality": "clear" | "unclear" | "insufficient"
    }
  • Parses and validates via Pydantic
        │
        ▼
If image_quality != "clear":
  → Return early with needs_clearer_image message
Else:
  → Continue to agents 2, 3, 4
```

---

## 7. Streamlit UI Architecture

```
app.py
  │
  ├── st.set_page_config(title="Agri Doctor", layout="wide")
  │
  ├── Sidebar (ui/sidebar.py)
  │     ├── API key input (st.text_input type="password")
  │     ├── Provider selector (st.selectbox)
  │     ├── Model name inputs (text + vision)
  │     └── Session info
  │
  ├── Main Area
  │     ├── AI disclaimer banner (st.warning)
  │     ├── st.file_uploader (jpg, jpeg, png)
  │     ├── st.image (preview)
  │     ├── st.button("Diagnose Crop")
  │     ├── st.progress (pipeline progress)
  │     │
  │     └── st.tabs(["Diagnosis", "Advisory", "Research", "Safety", "Full Report", "Dashboard"])
  │           ├── Tab 1: Diagnosis — disease, symptoms, confidence, alternatives
  │           ├── Tab 2: Advisory — immediate actions, prevention, treatments
  │           ├── Tab 3: Research — scientific context, pathogen info
  │           ├── Tab 4: Safety — safety approval, modifications, compliance
  │           ├── Tab 5: Full Report — combined output + download button
  │           └── Tab 6: Dashboard — LLM/agent performance metrics (Plotly charts)
  │
  └── Error handling via st.error / st.warning
```

---

## 8. Data Flow Summary

```
[Farmer] → uploads image + enters API key
     ↓
[UI] validates image format, shows preview
     ↓
[Supervisor] receives request, starts session in DB
     ↓
[Guardrails] validate input
     ↓
[Pathologist] → vision LLM → structured diagnosis
     ↓
[Extension Officer] + [Research Agent] (parallel) → advisory + science
     ↓
[Safety Agent] → validated outputs
     ↓
[Supervisor] → final synthesis → FinalReport saved to DB
     ↓
[Metrics] recorded (latency, tokens, cost, guardrail events)
     ↓
[UI] renders tabbed output, enables download
     ↓
[Dashboard] reads metrics from DB, renders Plotly charts
```

---

## 9. Configuration and Secrets Management

- All credentials live in `.env` (local) or Streamlit Cloud Secrets (deployed).
- `config.py` reads via `pydantic_settings.BaseSettings` with `env_file=".env"`.
- In Streamlit Cloud, `config.py` checks `st.secrets` as fallback.
- **API keys are NEVER logged, printed, or included in any agent prompt or output.**
- The `SecurityGuardrails` module scans all outgoing text for credential pattern leakage.
