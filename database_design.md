# Agri Doctor — Database Design

## 1. Overview

Agri Doctor uses **SQLite** as its persistence layer. SQLite requires zero external infrastructure, is embedded in Python's standard library, and is sufficient for a single-instance Streamlit application.

The database is auto-created at `database/agri_doctor.db` on first run.

All data models are defined as **Pydantic v2 models** in `database/models.py`. Every record is validated through Pydantic before insertion.

---

## 2. Schema — Entity Relationship

```
sessions ──────────────── 1:N ──► diagnoses
sessions ──────────────── 1:N ──► agent_logs
sessions ──────────────── 1:N ──► guardrail_events
sessions ──────────────── 1:N ──► metrics
diagnoses ─────────────── 1:1 ──► sessions (via session_id)
```

---

## 3. Table Definitions

### 3.1 `sessions`

Tracks each user interaction from image upload to final report.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `session_id` | TEXT | PRIMARY KEY | UUID4 generated at session start |
| `created_at` | DATETIME | NOT NULL | ISO8601 UTC timestamp |
| `completed_at` | DATETIME | NULLABLE | Set when FinalReport is produced |
| `status` | TEXT | NOT NULL | `pending` / `completed` / `failed` / `needs_clearer_image` |
| `llm_provider` | TEXT | NOT NULL | `watsonx` / `gemini` / `groq` |
| `text_model` | TEXT | NOT NULL | Model ID string |
| `vision_model` | TEXT | NOT NULL | Vision model ID string |
| `image_hash` | TEXT | NULLABLE | SHA256 hash of uploaded image (for deduplication) |
| `image_mime` | TEXT | NULLABLE | `image/jpeg` / `image/png` |
| `image_size_bytes` | INTEGER | NULLABLE | File size |

```sql
CREATE TABLE IF NOT EXISTS sessions (
    session_id        TEXT PRIMARY KEY,
    created_at        DATETIME NOT NULL DEFAULT (datetime('now')),
    completed_at      DATETIME,
    status            TEXT NOT NULL DEFAULT 'pending',
    llm_provider      TEXT NOT NULL,
    text_model        TEXT NOT NULL,
    vision_model      TEXT NOT NULL,
    image_hash        TEXT,
    image_mime        TEXT,
    image_size_bytes  INTEGER
);
```

---

### 3.2 `diagnoses`

Stores the structured output of the full pipeline per session.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `diagnosis_id` | TEXT | PRIMARY KEY | UUID4 |
| `session_id` | TEXT | FOREIGN KEY → sessions | Parent session |
| `created_at` | DATETIME | NOT NULL | — |
| `disease_name` | TEXT | NULLABLE | Top-ranked disease |
| `scientific_name` | TEXT | NULLABLE | Pathogen scientific name |
| `confidence` | REAL | NULLABLE | 0.0–1.0 |
| `symptoms_json` | TEXT | NULLABLE | JSON array of symptoms |
| `alternatives_json` | TEXT | NULLABLE | JSON array of alternative diseases |
| `advisory_text` | TEXT | NULLABLE | Full Extension Officer advisory |
| `research_text` | TEXT | NULLABLE | Full Research Agent output |
| `safety_approved` | INTEGER | NOT NULL DEFAULT 0 | Boolean (0/1) |
| `risk_level` | TEXT | NULLABLE | `Low`/`Medium`/`High` |
| `full_report_text` | TEXT | NULLABLE | Complete downloadable report |
| `image_quality` | TEXT | NULLABLE | `clear`/`unclear`/`insufficient` |

```sql
CREATE TABLE IF NOT EXISTS diagnoses (
    diagnosis_id      TEXT PRIMARY KEY,
    session_id        TEXT NOT NULL REFERENCES sessions(session_id),
    created_at        DATETIME NOT NULL DEFAULT (datetime('now')),
    disease_name      TEXT,
    scientific_name   TEXT,
    confidence        REAL,
    symptoms_json     TEXT,
    alternatives_json TEXT,
    advisory_text     TEXT,
    research_text     TEXT,
    safety_approved   INTEGER NOT NULL DEFAULT 0,
    risk_level        TEXT,
    full_report_text  TEXT,
    image_quality     TEXT
);
```

---

### 3.3 `agent_logs`

Records every agent invocation for auditability and performance analysis.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `log_id` | TEXT | PRIMARY KEY | UUID4 |
| `session_id` | TEXT | FOREIGN KEY → sessions | — |
| `agent_name` | TEXT | NOT NULL | `pathologist`/`extension_officer`/`research`/`safety`/`supervisor` |
| `timestamp` | DATETIME | NOT NULL | — |
| `success` | INTEGER | NOT NULL | Boolean |
| `tokens_in` | INTEGER | NOT NULL DEFAULT 0 | Prompt token count |
| `tokens_out` | INTEGER | NOT NULL DEFAULT 0 | Completion token count |
| `latency_ms` | REAL | NOT NULL DEFAULT 0 | End-to-end agent latency |
| `llm_model` | TEXT | NULLABLE | Model used for this call |
| `error_message` | TEXT | NULLABLE | Error detail if `success = 0` |
| `retry_count` | INTEGER | NOT NULL DEFAULT 0 | Number of retries |
| `raw_prompt_hash` | TEXT | NULLABLE | SHA256 of prompt (not the prompt itself) |

```sql
CREATE TABLE IF NOT EXISTS agent_logs (
    log_id            TEXT PRIMARY KEY,
    session_id        TEXT NOT NULL REFERENCES sessions(session_id),
    agent_name        TEXT NOT NULL,
    timestamp         DATETIME NOT NULL DEFAULT (datetime('now')),
    success           INTEGER NOT NULL DEFAULT 0,
    tokens_in         INTEGER NOT NULL DEFAULT 0,
    tokens_out        INTEGER NOT NULL DEFAULT 0,
    latency_ms        REAL NOT NULL DEFAULT 0.0,
    llm_model         TEXT,
    error_message     TEXT,
    retry_count       INTEGER NOT NULL DEFAULT 0,
    raw_prompt_hash   TEXT
);
```

---

### 3.4 `guardrail_events`

Logs every guardrail check — both passes and violations.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `event_id` | TEXT | PRIMARY KEY | UUID4 |
| `session_id` | TEXT | FOREIGN KEY → sessions | — |
| `timestamp` | DATETIME | NOT NULL | — |
| `guardrail_category` | TEXT | NOT NULL | e.g. `input`/`output`/`security`/`ethical` |
| `guardrail_name` | TEXT | NOT NULL | e.g. `PromptInjectionDetector` |
| `passed` | INTEGER | NOT NULL | Boolean |
| `violations_json` | TEXT | NULLABLE | JSON array of violation strings |
| `input_modified` | INTEGER | NOT NULL DEFAULT 0 | Whether input was sanitized |
| `output_modified` | INTEGER | NOT NULL DEFAULT 0 | Whether output was modified |
| `agent_name` | TEXT | NULLABLE | Which agent triggered this check |

```sql
CREATE TABLE IF NOT EXISTS guardrail_events (
    event_id              TEXT PRIMARY KEY,
    session_id            TEXT NOT NULL REFERENCES sessions(session_id),
    timestamp             DATETIME NOT NULL DEFAULT (datetime('now')),
    guardrail_category    TEXT NOT NULL,
    guardrail_name        TEXT NOT NULL,
    passed                INTEGER NOT NULL DEFAULT 1,
    violations_json       TEXT,
    input_modified        INTEGER NOT NULL DEFAULT 0,
    output_modified       INTEGER NOT NULL DEFAULT 0,
    agent_name            TEXT
);
```

---

### 3.5 `metrics`

Stores computed evaluation metrics per session for dashboard display.

| Column | Type | Constraints | Description |
|---|---|---|---|
| `metric_id` | TEXT | PRIMARY KEY | UUID4 |
| `session_id` | TEXT | FOREIGN KEY → sessions | — |
| `recorded_at` | DATETIME | NOT NULL | — |
| `metric_name` | TEXT | NOT NULL | e.g. `response_latency_ms` |
| `metric_category` | TEXT | NOT NULL | e.g. `performance`/`safety`/`agentic`/`accuracy` |
| `agent_name` | TEXT | NULLABLE | Per-agent metric |
| `metric_value` | REAL | NOT NULL | Numeric value |
| `metric_unit` | TEXT | NULLABLE | e.g. `ms`/`tokens`/`usd`/`score` |

```sql
CREATE TABLE IF NOT EXISTS metrics (
    metric_id         TEXT PRIMARY KEY,
    session_id        TEXT NOT NULL REFERENCES sessions(session_id),
    recorded_at       DATETIME NOT NULL DEFAULT (datetime('now')),
    metric_name       TEXT NOT NULL,
    metric_category   TEXT NOT NULL,
    agent_name        TEXT,
    metric_value      REAL NOT NULL,
    metric_unit       TEXT
);
```

---

## 4. Pydantic Models (database/models.py)

```python
from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional
import uuid

class Session(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    status: str = "pending"
    llm_provider: str
    text_model: str
    vision_model: str
    image_hash: Optional[str] = None
    image_mime: Optional[str] = None
    image_size_bytes: Optional[int] = None

class Diagnosis(BaseModel):
    diagnosis_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
    disease_name: Optional[str] = None
    scientific_name: Optional[str] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    symptoms_json: Optional[str] = None      # JSON-serialised list
    alternatives_json: Optional[str] = None  # JSON-serialised list
    advisory_text: Optional[str] = None
    research_text: Optional[str] = None
    safety_approved: bool = False
    risk_level: Optional[str] = None
    full_report_text: Optional[str] = None
    image_quality: Optional[str] = None

class AgentLog(BaseModel):
    log_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    agent_name: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    success: bool
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    llm_model: Optional[str] = None
    error_message: Optional[str] = None
    retry_count: int = 0
    raw_prompt_hash: Optional[str] = None

class GuardrailEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    guardrail_category: str
    guardrail_name: str
    passed: bool = True
    violations_json: Optional[str] = None  # JSON-serialised list
    input_modified: bool = False
    output_modified: bool = False
    agent_name: Optional[str] = None

class Metric(BaseModel):
    metric_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    recorded_at: datetime = Field(default_factory=datetime.utcnow)
    metric_name: str
    metric_category: str
    agent_name: Optional[str] = None
    metric_value: float
    metric_unit: Optional[str] = None
```

---

## 5. Database Manager Interface (database/db_manager.py)

```python
class DatabaseManager:
    def __init__(self, db_path: str = "database/agri_doctor.db")
    def create_tables(self) -> None
    def save_session(self, session: Session) -> None
    def update_session_status(self, session_id: str, status: str) -> None
    def save_diagnosis(self, diagnosis: Diagnosis) -> None
    def log_agent_event(self, log: AgentLog) -> None
    def log_guardrail_event(self, event: GuardrailEvent) -> None
    def save_metric(self, metric: Metric) -> None

    # Dashboard queries
    def get_recent_sessions(self, limit: int = 20) -> list[Session]
    def get_metrics_by_category(self, category: str) -> list[Metric]
    def get_metrics_by_agent(self, agent_name: str) -> list[Metric]
    def get_guardrail_summary(self) -> dict[str, int]
    def get_agent_performance_summary(self) -> list[dict]
    def get_session_count_by_status(self) -> dict[str, int]
```

---

## 6. Data Privacy and Security

| Concern | Approach |
|---|---|
| Image data | Images are **not stored** in the database. Only SHA256 hash stored for deduplication. |
| API keys | Never written to database. Only existence is checked. |
| Prompt text | Only SHA256 hash of prompt stored (never the full prompt) in `agent_logs`. |
| PII in queries | `InputGuardrails` strips PII before any storage. |
| Advisory text | Stored without farmer-identifying information. |
| Database file | SQLite file at `database/agri_doctor.db` — excluded from git via `.gitignore`. |

---

## 7. Database Indexes

```sql
CREATE INDEX IF NOT EXISTS idx_diagnoses_session ON diagnoses(session_id);
CREATE INDEX IF NOT EXISTS idx_agent_logs_session ON agent_logs(session_id);
CREATE INDEX IF NOT EXISTS idx_agent_logs_agent ON agent_logs(agent_name);
CREATE INDEX IF NOT EXISTS idx_guardrail_events_session ON guardrail_events(session_id);
CREATE INDEX IF NOT EXISTS idx_guardrail_events_category ON guardrail_events(guardrail_category);
CREATE INDEX IF NOT EXISTS idx_metrics_session ON metrics(session_id);
CREATE INDEX IF NOT EXISTS idx_metrics_category ON metrics(metric_category);
CREATE INDEX IF NOT EXISTS idx_metrics_agent ON metrics(agent_name);
```

---

## 8. Migrations Strategy

For the initial release, the database schema is created fresh on first run via `DatabaseManager.create_tables()`. All `CREATE TABLE` statements use `IF NOT EXISTS` to be idempotent. No migration framework is required at this stage.
