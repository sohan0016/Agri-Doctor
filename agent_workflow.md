# Agri Doctor — Agent Workflow Design

## 1. Overview

The Agri Doctor multi-agent system follows a **sequential-then-parallel pipeline** pattern orchestrated by the Supervisor Agent. The pipeline is deterministic — no agent calls another agent directly. All coordination flows through the Supervisor.

---

## 2. Agent Roles and Responsibilities

| # | Agent | Role | LLM Type | Input Source |
|---|---|---|---|---|
| 1 | Pathologist Agent | Visual crop disease diagnosis | Vision (multimodal) | Raw image from user |
| 2 | Extension Officer Agent | Farmer-friendly remediation advisory | Text | Pathologist output |
| 3 | Agricultural Research Agent | Scientific enrichment | Text | Pathologist output |
| 4 | Safety and QA Agent | Safety compliance validation | Text | Agents 1 + 2 + 3 outputs |
| 5 | Supervisor Agent | Orchestration, synthesis, reporting | Text | All inputs and outputs |

---

## 3. Full Pipeline Workflow

### Step 0 — UI Request Received

The Streamlit UI collects:
- Uploaded image bytes (JPG/JPEG/PNG, max 10 MB)
- API provider and credentials (from sidebar)
- Optional free-text question from the farmer

The Supervisor Agent is instantiated with an `AgentRequest` Pydantic model containing all inputs.

---

### Step 1 — Input Validation (Pre-Pipeline)

**Who:** Supervisor Agent calls `InputGuardrails` and `SecurityGuardrails`  
**What:**
- Validate image format and size
- Strip EXIF metadata (GPS, device info)
- Detect prompt injection in free-text query
- Scan for PII in the text query
- Check API key is present (not inspected, only existence check)

**Outcome:** `GuardrailResult.passed = True` → pipeline continues. `False` → error returned to UI immediately.

---

### Step 2 — Pathologist Agent (Vision Analysis)

**Agent:** `PathologistAgent`  
**Trigger:** Supervisor dispatches after Step 1 passes  
**Input:** `image_bytes`, `image_mime`, `user_query`

**System Prompt Design:**
```
You are an expert plant pathologist with 20 years of experience diagnosing 
crop diseases from visual examination. Analyze the provided crop image and 
return a structured JSON diagnosis. If the image is unclear, insufficient, 
or does not show a crop or plant, set image_quality to "unclear" and do not 
guess. This is a preliminary AI assessment — not a confirmed laboratory result.
```

**Expected JSON Output:**
```json
{
  "disease_name": "Late Blight",
  "scientific_name": "Phytophthora infestans",
  "symptoms": ["brown necrotic lesions", "white mold on leaf underside"],
  "affected_plant_part": "leaves",
  "confidence": 0.82,
  "confidence_label": "High",
  "alternatives": ["Early Blight", "Septoria Leaf Spot"],
  "image_quality": "clear",
  "disclaimer": "AI-generated preliminary assessment only."
}
```

**Guardrails Applied:**
- Output: format validation (JSON schema), hallucination flag, disclaimer present check
- Operational: max 2000 output tokens, 30s timeout

**On Failure / Unclear Image:**
- If `image_quality != "clear"`, Supervisor sends `needs_clearer_image` response to UI and **terminates pipeline early**
- No downstream agents are called

---

### Step 3 — Extension Officer + Research Agent (Parallel Dispatch)

**Trigger:** Pathologist result received with `image_quality = "clear"`

**3a. Extension Officer Agent**

**Agent:** `ExtensionOfficerAgent`  
**Input:** Pathologist `AgentResult`

**System Prompt Design:**
```
You are an agricultural extension officer advising a small-scale farmer. 
Using the provided crop disease diagnosis, write a clear, practical advisory 
in simple language a farmer can understand. Include immediate actions, 
preventive measures, and safe treatment options. 
IMPORTANT: Never invent pesticide dosages. Always recommend following 
the product label. Add appropriate safety warnings for chemical handling.
```

**Expected Structured Output:**
```json
{
  "immediate_actions": ["Remove and destroy infected leaves immediately"],
  "preventive_measures": ["Ensure adequate plant spacing for air circulation"],
  "chemical_treatments": [
    {
      "product_type": "Fungicide (copper-based)",
      "note": "Follow product label for dosage. Consult local agronomist."
    }
  ],
  "organic_alternatives": ["Neem oil spray"],
  "crop_care_tips": ["Avoid overhead irrigation"],
  "when_to_seek_expert": "If >30% of crop is affected, contact a certified plant pathologist.",
  "safety_warnings": ["Wear PPE when handling chemicals", "Store chemicals away from children"],
  "advisory_text": "Full farmer-friendly paragraph..."
}
```

**3b. Agricultural Research Agent**

**Agent:** `AgriculturalResearchAgent`  
**Input:** Pathologist `AgentResult`

**System Prompt Design:**
```
You are an agricultural research scientist. Based on the crop disease diagnosis 
provided, give a brief scientific overview: pathogen biology, disease cycle, 
regional prevalence, and evidence-based management approaches. 
Cite general scientific knowledge — do not fabricate specific citations.
```

**Expected Structured Output:**
```json
{
  "pathogen_info": "Phytophthora infestans is an oomycete pathogen...",
  "disease_cycle": "Spores spread via wind and rain splash...",
  "environmental_conditions": "Favours cool, wet weather (10–25°C, >90% humidity)",
  "regional_risk": "High risk in highland tropical zones during rainy season",
  "integrated_management": ["Resistant varieties", "Crop rotation", "Fungicide rotation"],
  "research_notes": "Evidence-based summary from published agronomic literature."
}
```

**Parallelism Note:** These two agents run concurrently. The Supervisor uses Python's `concurrent.futures.ThreadPoolExecutor` with a maximum of 2 workers. Both results are awaited before proceeding.

---

### Step 4 — Safety and QA Agent

**Agent:** `SafetyAgent`  
**Trigger:** Both Extension Officer and Research Agent results received  
**Input:** All three prior `AgentResult` objects

**System Prompt Design:**
```
You are a Safety and Quality Assurance officer for agricultural AI systems. 
Review the following crop disease diagnosis, advisory, and research output. 
Check for: (1) unsupported chemical dosage claims, (2) missing safety warnings, 
(3) contradictions between agents, (4) any advice that could harm the farmer, 
their crop, or the environment. Output a safety compliance report.
```

**Expected Structured Output:**
```json
{
  "safety_approved": true,
  "safety_modifications": ["Removed specific dosage claim from advisory"],
  "contradictions_found": [],
  "compliance_notes": ["All chemical recommendations are general and label-referred"],
  "risk_level": "Low",
  "final_disclaimer": "This AI-generated advisory is for informational purposes only..."
}
```

**Guardrails Applied:**
- Multi-agent: cross-agent output consistency check
- Ethical: audit trail appended, bias check
- Human-in-loop: if `risk_level = "High"`, flag for human expert review in UI

---

### Step 5 — Final Synthesis (Supervisor)

**Agent:** `SupervisorAgent` (synthesis phase)  
**Input:** All four agent results  

**Supervisor actions:**
1. Run `MultiAgentGuardrails.check_consistency()` across all outputs
2. Run `EthicalGuardrails.append_audit_trail()`
3. Compose `FinalReport` Pydantic model
4. Save complete session to SQLite
5. Record all metrics via `MetricsCollector`
6. Return `FinalReport` to UI

**FinalReport Structure:**
```json
{
  "session_id": "uuid",
  "timestamp": "ISO8601",
  "diagnosis": { ... },
  "advisory": { ... },
  "research": { ... },
  "safety": { ... },
  "downloadable_text": "Full formatted report...",
  "evaluation_metadata": {
    "total_latency_ms": 4200,
    "total_tokens_in": 1850,
    "total_tokens_out": 980,
    "cost_estimate_usd": 0.0024,
    "guardrail_interventions": 1
  }
}
```

---

## 4. Loop Detection and Error Recovery

### Infinite Loop Prevention
- Supervisor tracks `iteration_count` per session (max: 3 retries)
- If any agent fails 3 consecutive times, Supervisor returns a graceful degradation response
- `OperationalGuardrails` enforces `MAX_AGENT_ITERATIONS = 3`

### Agent Failure Modes and Recovery

| Failure | Recovery Strategy |
|---|---|
| Vision model unavailable | Fallback to Gemini vision; if also unavailable, return "image analysis unavailable" |
| Text model API error | Retry with exponential backoff (1s, 2s, 4s); after 3 attempts, return partial results |
| Pydantic validation failure on LLM output | Retry once with stricter JSON prompt; on second failure, use raw text output with warning |
| Image unclear | Return early with user-friendly message; do not call downstream agents |
| All agents fail | Return generic "service unavailable" with expert consultation recommendation |

---

## 5. Agent State Machine

```
[IDLE]
   │
   │ User submits image
   ▼
[VALIDATING INPUT]
   │
   │ GuardrailResult.passed
   ▼
[RUNNING PATHOLOGIST]
   │
   ├─ image_quality == "unclear" ──► [REQUESTING CLEARER IMAGE] ──► [IDLE]
   │
   │ image_quality == "clear"
   ▼
[RUNNING EXTENSION OFFICER] ──parallel──► [RUNNING RESEARCH AGENT]
   │                                              │
   └──────────────────────────────────────────────┘
                             │
                             ▼
                    [RUNNING SAFETY AGENT]
                             │
                             ▼
                    [SYNTHESIZING REPORT]
                             │
                             ▼
                    [SAVING TO DATABASE]
                             │
                             ▼
                    [COMPLETE — RETURNING TO UI]
```

---

## 6. Agent Context Enrichment

As the pipeline progresses, the `AgentContext.prior_results` dictionary grows:

```
Before Step 2:  prior_results = {}
After  Step 2:  prior_results = {"pathologist": PathologistResult}
After  Step 3:  prior_results = {"pathologist": ..., "extension_officer": ..., "research": ...}
After  Step 4:  prior_results = {"pathologist": ..., "extension_officer": ..., "research": ..., "safety": ...}
```

Each agent reads from `prior_results` to access predecessor outputs. The Supervisor writes to `prior_results` after each step completes.

---

## 7. Human-in-the-Loop Triggers

The following conditions trigger a human-review flag in the UI:

| Condition | UI Behaviour |
|---|---|
| `SafetyAgent.risk_level = "High"` | Yellow warning banner: "Expert review recommended" |
| `PathologistAgent.confidence < 0.5` | Orange notice: "Low confidence — verify with expert" |
| `GuardrailResult` contains PII violation | Red alert: "Input contained personal information — removed" |
| `SafetyAgent.safety_approved = False` | Red banner: "Output modified for safety compliance" |
| `MultiAgentGuardrails` finds contradiction | Orange notice: "Agents disagreed on a point — review carefully" |

---

## 8. Inter-Agent Message Format

All messages between agents conform to:

```python
class AgentMessage(BaseModel):
    sender: str          # Agent name
    receiver: str        # "supervisor" or agent name
    message_type: str    # "result" | "error" | "request_clarification"
    payload: AgentResult | ErrorResult
    timestamp: datetime
    session_id: str
```

The Supervisor logs every `AgentMessage` to the `agent_logs` SQLite table for full auditability.
