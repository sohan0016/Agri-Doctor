# Agri Doctor — Deployment Plan

## 1. Overview

Agri Doctor is deployed as a **public Streamlit Cloud application** connected to a GitHub repository. The deployment pipeline is:

```
Local development → GitHub repository → Streamlit Cloud (auto-deploy on push to main)
```

No containerization or cloud VM is required for the initial deployment. All credentials are injected via Streamlit Cloud Secrets (never committed to git).

---

## 2. Local Development Setup

### Prerequisites

| Requirement | Minimum Version | Check Command |
|---|---|---|
| Python | 3.11 | `python --version` |
| pip | 23.x | `pip --version` |
| Git | 2.x | `git --version` |

### Step-by-Step Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/AgriDoctor.git
cd AgriDoctor

# 2. Create and activate virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create .env file from template
cp .env.example .env
# Edit .env and fill in your credentials

# 5. Run the application
streamlit run app.py
```

### .env File Template (`.env.example`)

```ini
# ── IBM watsonx.ai ──────────────────────────────────────────────────
WATSONX_API_KEY=PASTE_YOUR_IBM_API_KEY_HERE
WATSONX_PROJECT_ID=PASTE_YOUR_IBM_PROJECT_ID_HERE
WATSONX_URL=https://us-south.ml.cloud.ibm.com
WATSONX_MODEL_ID=ibm/granite-4-h-small
WATSONX_VISION_MODEL=mistralai/mistral-small-3-1-24b-instruct-2503

# ── LLM Provider (watsonx | gemini | groq) ──────────────────────────
LLM_PROVIDER=watsonx

# ── Google Gemini (optional fallback) ───────────────────────────────
GEMINI_API_KEY=PASTE_YOUR_GEMINI_API_KEY_HERE
GEMINI_MODEL_ID=gemini-1.5-pro

# ── Groq (optional fallback) ────────────────────────────────────────
GROQ_API_KEY=PASTE_YOUR_GROQ_API_KEY_HERE
GROQ_MODEL_ID=llama3-70b-8192

# ── Guardrails ──────────────────────────────────────────────────────
MAX_AGENT_TIMEOUT_SECONDS=30
MAX_TOKENS_PER_REQUEST=2000
MAX_REQUESTS_PER_MINUTE=20
MAX_AGENT_ITERATIONS=3
MAX_COST_PER_SESSION_USD=0.10
```

---

## 3. GitHub Repository Setup

### Repository Configuration

| Setting | Value |
|---|---|
| Repository name | `AgriDoctor` (or `AgriDoctorHackathon`) |
| Visibility | Public (required for free Streamlit Cloud deploy) |
| Default branch | `main` |
| `.gitignore` | Python template + `*.db`, `.env`, `.venv/`, `__pycache__/` |

### Files to Commit

```
AgriDoctor/
├── .env.example               ✅ Commit (template only)
├── .gitignore                 ✅ Commit
├── requirements.txt           ✅ Commit
├── app.py                     ✅ Commit
├── config.py                  ✅ Commit
├── README.md                  ✅ Commit
├── .streamlit/
│   └── config.toml            ✅ Commit
├── agents/                    ✅ Commit all .py files
├── guardrails/                ✅ Commit all .py files
├── database/
│   ├── models.py              ✅ Commit
│   ├── db_manager.py          ✅ Commit
│   └── agri_doctor.db         ❌ Do NOT commit (in .gitignore)
├── evaluation/                ✅ Commit all .py files
├── ui/                        ✅ Commit all .py files
├── utils/                     ✅ Commit all .py files
├── tests/                     ✅ Commit all .py files
├── .github/
│   └── workflows/
│       └── ci.yml             ✅ Commit
└── .env                       ❌ Do NOT commit (in .gitignore)
```

### Push Commands

```bash
git init
git remote add origin https://github.com/<your-username>/AgriDoctor.git
git add .
git commit -m "Initial commit: Agri Doctor complete application"
git branch -M main
git push -u origin main
```

---

## 4. Streamlit Cloud Deployment

### Step 1 — Create Streamlit Account
1. Navigate to [https://streamlit.io/](https://streamlit.io/)
2. Sign in with your Google account.

### Step 2 — Create New App
1. Click **"Create app"** → **"Deploy a public app from GitHub"**
2. Connect your GitHub account if not already connected.

### Step 3 — Configure Deployment
Fill in the deployment form:

| Field | Value |
|---|---|
| **Repository** | `https://github.com/<your-username>/AgriDoctor` |
| **Branch** | `main` |
| **Main file path** | `app.py` |
| **App URL (optional)** | `agri-doctor` (creates `agri-doctor.streamlit.app`) |

### Step 4 — Advanced Settings
Click **"Advanced settings"** before deploying:

| Setting | Value |
|---|---|
| **Python version** | `3.11` |
| **Secrets** | Paste all credentials (see Section 4.5) |

### Step 5 — Inject Secrets

Paste the following into the **Secrets** text area in Streamlit Cloud Advanced Settings:

```toml
WATSONX_API_KEY = "your-ibm-api-key"
WATSONX_PROJECT_ID = "your-project-id"
WATSONX_URL = "https://us-south.ml.cloud.ibm.com"
WATSONX_MODEL_ID = "ibm/granite-4-h-small"
WATSONX_VISION_MODEL = "mistralai/mistral-small-3-1-24b-instruct-2503"
LLM_PROVIDER = "watsonx"
MAX_AGENT_TIMEOUT_SECONDS = "30"
MAX_TOKENS_PER_REQUEST = "2000"
MAX_REQUESTS_PER_MINUTE = "20"
MAX_AGENT_ITERATIONS = "3"
```

### Step 6 — Deploy
Click **"Save"** then **"Deploy"**. Streamlit Cloud will:
1. Clone the repository.
2. Install `requirements.txt`.
3. Launch `streamlit run app.py`.

Deployment typically completes in 2–4 minutes.

---

## 5. Streamlit Configuration (`.streamlit/config.toml`)

```toml
[theme]
primaryColor = "#2E7D32"
backgroundColor = "#FAFAFA"
secondaryBackgroundColor = "#E8F5E9"
textColor = "#1A1A1A"
font = "sans serif"

[server]
maxUploadSize = 10
enableCORS = false
enableXsrfProtection = true

[browser]
gatherUsageStats = false
```

---

## 6. How `config.py` Reads Secrets in Deployment

```python
# config.py handles both local (.env) and Streamlit Cloud (st.secrets)
try:
    import streamlit as st
    if hasattr(st, "secrets") and len(st.secrets) > 0:
        # Running on Streamlit Cloud
        WATSONX_API_KEY = st.secrets["WATSONX_API_KEY"]
        # ... other secrets
    else:
        raise AttributeError
except (AttributeError, KeyError):
    # Running locally — use pydantic-settings + .env
    from pydantic_settings import BaseSettings
    # ... BaseSettings class
```

---

## 7. `.gitignore` Contents

```gitignore
# Virtual environment
.venv/
venv/
env/

# Environment variables
.env

# SQLite database
*.db
database/agri_doctor.db

# Python cache
__pycache__/
*.pyc
*.pyo
*.pyd

# Pytest cache
.pytest_cache/
.coverage
coverage.xml
htmlcov/

# Streamlit cache
.streamlit/secrets.toml

# IDE
.vscode/
.idea/

# OS
.DS_Store
Thumbs.db
```

---

## 8. Post-Deployment Smoke Test Checklist

After deployment, verify the following manually:

- [ ] App loads at the Streamlit Cloud URL without errors
- [ ] Sidebar renders with API key input field (password type)
- [ ] Provider selector shows `watsonx`, `gemini`, `groq` options
- [ ] File uploader accepts JPG and PNG files
- [ ] Diagnose button is visible
- [ ] AI disclaimer banner is visible on the main page
- [ ] Upload a sample crop image and click Diagnose
- [ ] Progress bar advances through all five agent steps
- [ ] All five tabs render: Diagnosis, Advisory, Research, Safety, Full Report
- [ ] Download button for `.txt` report works
- [ ] Dashboard tab renders charts
- [ ] No API key is visible in any output, log, or error message

---

## 9. Maintenance and Updates

### Updating the Application
```bash
# Make changes locally, test, then:
git add .
git commit -m "feat: description of change"
git push origin main
# Streamlit Cloud auto-redeploys on push to main
```

### Updating Secrets
Secrets are updated in Streamlit Cloud dashboard under **App settings → Secrets**. The app automatically restarts to pick up new secrets.

### Monitoring
Streamlit Cloud provides basic logs at the app URL under **"Manage app"** → **"Logs"**. All agent calls, guardrail events, and metrics are also queryable from the in-app Dashboard tab.

---

## 10. Required External Credentials Summary

| Credential | Where to Obtain | Required for Deploy |
|---|---|---|
| `WATSONX_API_KEY` | IBM Cloud → Manage → Security → API Keys | Yes |
| `WATSONX_PROJECT_ID` | IBM watsonx.ai → Your project → Manage → General | Yes |
| `WATSONX_URL` | Fixed: `https://us-south.ml.cloud.ibm.com` | Yes |
| GitHub account | github.com | Yes |
| Streamlit account | streamlit.io (Google Sign-In) | Yes |
| `GEMINI_API_KEY` | Google AI Studio → aistudio.google.com | Optional |
| `GROQ_API_KEY` | console.groq.com | Optional |

---

## 11. IBM Cloud Setup Reference

```
1. Login to cloud.ibm.com
2. Create a Watson Studio service (or use existing)
3. Navigate to watsonx.ai → Projects → New Project
4. Note the Project ID from: Project → Manage → General → Details
5. Create an API Key from: Manage (top bar) → Security → API Keys → Create
6. The endpoint URL is always: https://us-south.ml.cloud.ibm.com (for US South)
   (Use https://eu-de.ml.cloud.ibm.com for Frankfurt, etc.)
7. Verify model access: watsonx.ai → Model catalog → search "granite-4-h-small"
8. Verify vision model access: search "mistral-small-3-1-24b"
```
