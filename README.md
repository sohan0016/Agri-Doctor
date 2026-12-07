# 🌿 Agri Doctor — Crop Disease AI

> **AI-powered crop disease diagnosis for farmers, powered by IBM watsonx.ai.**

Agri Doctor is a production-quality Agentic AI web application that helps farmers diagnose crop diseases from photographs and receive safe, actionable treatment advice — with full guardrail protection, audit trail, and a live performance dashboard.

---

## 🚀 Live Demo

Deploy to Streamlit Cloud in minutes — see [Deployment](#deployment) below.

---

## 🤖 Five-Agent Architecture

| Agent | Role | Model |
|---|---|---|
| 🔬 **Pathologist Agent** | Visual crop disease diagnosis from image | Vision LLM (Mistral Small 3.1) |
| 🔭 **Research Agent** | Scientific context — pathogen biology, disease cycle | IBM Granite 4 H Small |
| 📋 **Extension Officer Agent** | Farmer-friendly treatment advisory | IBM Granite 4 H Small |
| 🛡️ **Safety Agent** | Safety compliance, contradiction detection, disclaimers | IBM Granite 4 H Small |
| 🎯 **Supervisor Agent** | Orchestrates the pipeline, synthesises the final report | Orchestrator |

**Pipeline sequence:** Pathologist → Research → Extension Officer → Safety → Supervisor synthesis

All agent-to-agent communication uses typed Pydantic models — no raw string passing.

---

## 🛡️ Nine Guardrail Categories

| # | Category | What It Enforces |
|---|---|---|
| 1 | Input | Prompt injection, PII masking, shell/SQL commands, content filter |
| 2 | Output | Dosage hallucination removal, credential leak scan, toxicity filter |
| 3 | Tool Execution | Per-agent permission whitelist (Pathologist = vision only, etc.) |
| 4 | Data Privacy | PII masking before DB, session isolation, image never stored |
| 5 | Security | Jailbreak/role-play bypass, SQL injection, credential scan |
| 6 | Operational | 30 s timeout, 20 K token budget, rate limit, iteration cap (3×) |
| 7 | Human-in-the-Loop | Expert review flagged for high risk / low confidence / unclear image |
| 8 | Multi-Agent | Loop detection, cross-agent disease consistency, stale context |
| 9 | Ethical | Mandatory disclaimer, audit trail, bias detection, explainability |

---

## 📊 Evaluation Dashboard

Six metric categories tracked from actual pipeline runs:

| Category | Key Metrics |
|---|---|
| Accuracy | Confidence score, disease identification rate, safety approval rate |
| RAG | Research field completeness (of 6 fields), avg fields populated |
| Agentic | Task completion per agent, handoff accuracy, coordination score |
| Safety | Injection resistance, PII resistance, hallucination rate, guardrail pass rate |
| Performance | Latency per agent, token usage, estimated cost |
| Multi-Agent | Cross-agent consistency, contradiction count, coordination score |

> **Precision / Recall / F1** are marked N/A for production sessions (no ground-truth labels). They are computed against the 10-case evaluation dataset when running `pytest tests/test_evaluation.py`.

---

## 💻 Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| Web Framework | Streamlit 1.35+ |
| Primary LLM | IBM watsonx.ai — `ibm/granite-4-h-small` |
| Vision LLM | IBM watsonx.ai — `mistralai/mistral-small-3-1-24b-instruct-2503` |
| Fallback Providers | Google Gemini, Groq (configurable) |
| Database | SQLite (auto-created) |
| Data Validation | Pydantic v2 |
| Charts | Plotly |
| Tests | Pytest (108 tests, all pass in mock mode) |

---

## ⚡ Quick Start (Local)

### Prerequisites

- Python 3.11 or 3.12
- pip

### Install and Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/AgriDoctor.git
cd AgriDoctor

# 2. Create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure credentials
cp .env.example .env
# Edit .env and fill in your IBM watsonx.ai credentials
# (Leave empty to run in development Mock Mode)

# 5. Run the application
streamlit run app.py
```

The app opens at `http://localhost:8501`.

### Mock Mode (No Credentials Required)

If no API credentials are configured the app runs in **Mock Mode** — all responses are clearly labelled as development placeholders. Mock Mode is useful for UI exploration and testing.

```bash
LLM_PROVIDER=mock streamlit run app.py
```

---

## 🔑 Required Credentials

| Variable | Source | Required |
|---|---|---|
| `WATSONX_API_KEY` | IBM Cloud → Manage → Security → API Keys | Yes |
| `WATSONX_PROJECT_ID` | IBM watsonx.ai → Your project → Manage → General | Yes |
| `WATSONX_URL` | `https://us-south.ml.cloud.ibm.com` | Yes |
| `WATSONX_MODEL_ID` | `ibm/granite-4-h-small` | Yes |
| `WATSONX_VISION_MODEL` | `mistralai/mistral-small-3-1-24b-instruct-2503` | Yes |
| `GEMINI_API_KEY` | Google AI Studio | Optional |
| `GROQ_API_KEY` | console.groq.com | Optional |

---

## 🧪 Running Tests

All 108 tests run in mock mode — no API credentials required.

```bash
# Run the full test suite
python -m pytest tests/ -v

# Run a specific suite
python -m pytest tests/test_guardrails.py -v
python -m pytest tests/test_evaluation.py -v
python -m pytest tests/test_agent_integration.py -v

# Run the end-to-end smoke test
python test_smoke.py
```

### Test Coverage

| Suite | Tests | Coverage |
|---|---|---|
| `test_agent_integration.py` | 35 | Five-agent pipeline, handoffs, execution trace |
| `test_guardrails.py` | 36 | All 9 guardrail categories, 5 adversarial scenarios |
| `test_evaluation.py` | 37 | Dataset, evaluator, metrics persistence, F1 computation |
| **Total** | **108** | **All pass in mock mode** |

---

## 🚢 Deployment

### Streamlit Cloud (Recommended)

1. Push this repository to GitHub (public repository).
2. Go to [streamlit.io](https://streamlit.io/) → Create app → Deploy from GitHub.
3. Set **Main file path** to `app.py`.
4. Under **Advanced settings → Secrets**, paste:

```toml
WATSONX_API_KEY = "your-ibm-api-key"
WATSONX_PROJECT_ID = "your-project-id"
WATSONX_URL = "https://us-south.ml.cloud.ibm.com"
WATSONX_MODEL_ID = "ibm/granite-4-h-small"
WATSONX_VISION_MODEL = "mistralai/mistral-small-3-1-24b-instruct-2503"
LLM_PROVIDER = "watsonx"
```

5. Click **Deploy**. Done — Streamlit Cloud auto-redeploys on every push to `main`.

See [`deployment_plan.md`](deployment_plan.md) for the full step-by-step guide.

---

## 📁 Project Structure

```
agri_doctor/
├── app.py                      # Streamlit entry point
├── config.py                   # Configuration (env vars + st.secrets)
├── requirements.txt
├── .env.example                # Credential template
├── agents/
│   ├── base_agent.py           # Abstract base, retry logic
│   ├── pathologist_agent.py    # Vision diagnosis
│   ├── extension_officer_agent.py
│   ├── research_agent.py
│   ├── safety_agent.py
│   └── supervisor_agent.py     # Pipeline orchestrator
├── guardrails/
│   ├── engine.py               # Unified GuardrailEngine
│   ├── input_guardrails.py     # Category 1
│   ├── output_guardrails.py    # Category 2
│   ├── tool_guardrails.py      # Category 3
│   ├── data_guardrails.py      # Category 4
│   ├── security_guardrails.py  # Category 5
│   ├── operational_guardrails.py # Category 6
│   ├── human_in_loop_guardrails.py # Category 7
│   ├── multi_agent_guardrails.py # Category 8
│   └── ethical_guardrails.py   # Category 9
├── evaluation/
│   ├── metrics.py              # Metric computation + DB persistence
│   ├── dashboard.py            # Streamlit dashboard components
│   ├── evaluator.py            # Precision/recall/F1 on labelled dataset
│   └── dataset.py              # 10-case evaluation dataset
├── database/
│   ├── models.py               # Pydantic models + SQLite schema
│   └── db_manager.py           # Parameterised CRUD
├── ui/
│   ├── components.py           # Result cards
│   ├── sidebar.py              # API key input, model selector
│   ├── agent_activity.py       # Execution trace UI
│   ├── guardrails_dashboard.py # Guardrails tab
│   └── report_exporter.py      # .txt / .pdf download
├── utils/
│   ├── image_utils.py          # Validation, EXIF strip, Base64
│   ├── llm_client.py           # Unified watsonx / Gemini / Groq / Mock
│   └── logger.py               # Credential-sanitising logger
├── tests/
│   ├── conftest.py             # Shared fixtures
│   ├── test_agent_integration.py
│   ├── test_guardrails.py
│   └── test_evaluation.py
└── .github/workflows/ci.yml    # GitHub Actions CI
```

---

## ⚠️ Important Disclaimers

- Agri Doctor provides **preliminary AI-generated assessments only**.
- It is **not a substitute** for a certified plant pathologist or laboratory diagnosis.
- Chemical treatment recommendations must be verified with a certified agronomist.
- Always follow local agricultural regulations and chemical product labels.
- Specific pesticide dosages are intentionally omitted — the system is designed to prevent dosage hallucination.

---

## 🏆 Built For

**Inter-Institute IBM Bob Hackathon** — IBM SkillsBuild

*IBM Agri Doctor v1.0*
