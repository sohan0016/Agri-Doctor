"""
Database manager for Agri Doctor (SQLite).

All SQL uses parameterised queries. No raw string interpolation.
Only this module executes SQL — no other module accesses the database directly.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Generator, Optional

from database.models import AgentLog, Diagnosis, GuardrailEvent, Metric, Session
from utils.logger import get_logger

logger = get_logger(__name__)

# ── DDL ──────────────────────────────────────────────────────────────────────

_CREATE_SESSIONS = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id        TEXT PRIMARY KEY,
    created_at        TEXT NOT NULL,
    completed_at      TEXT,
    status            TEXT NOT NULL DEFAULT 'pending',
    llm_provider      TEXT NOT NULL,
    text_model        TEXT NOT NULL,
    vision_model      TEXT NOT NULL,
    image_hash        TEXT,
    image_mime        TEXT,
    image_size_bytes  INTEGER
);
"""

_CREATE_DIAGNOSES = """
CREATE TABLE IF NOT EXISTS diagnoses (
    diagnosis_id      TEXT PRIMARY KEY,
    session_id        TEXT NOT NULL REFERENCES sessions(session_id),
    created_at        TEXT NOT NULL,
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
"""

_CREATE_AGENT_LOGS = """
CREATE TABLE IF NOT EXISTS agent_logs (
    log_id            TEXT PRIMARY KEY,
    session_id        TEXT NOT NULL REFERENCES sessions(session_id),
    agent_name        TEXT NOT NULL,
    timestamp         TEXT NOT NULL,
    success           INTEGER NOT NULL DEFAULT 0,
    tokens_in         INTEGER NOT NULL DEFAULT 0,
    tokens_out        INTEGER NOT NULL DEFAULT 0,
    latency_ms        REAL NOT NULL DEFAULT 0.0,
    llm_model         TEXT,
    error_message     TEXT,
    retry_count       INTEGER NOT NULL DEFAULT 0,
    raw_prompt_hash   TEXT
);
"""

_CREATE_GUARDRAIL_EVENTS = """
CREATE TABLE IF NOT EXISTS guardrail_events (
    event_id              TEXT PRIMARY KEY,
    session_id            TEXT NOT NULL REFERENCES sessions(session_id),
    timestamp             TEXT NOT NULL,
    guardrail_category    TEXT NOT NULL,
    guardrail_name        TEXT NOT NULL,
    passed                INTEGER NOT NULL DEFAULT 1,
    violations_json       TEXT,
    input_modified        INTEGER NOT NULL DEFAULT 0,
    output_modified       INTEGER NOT NULL DEFAULT 0,
    agent_name            TEXT
);
"""

_CREATE_METRICS = """
CREATE TABLE IF NOT EXISTS metrics (
    metric_id         TEXT PRIMARY KEY,
    session_id        TEXT NOT NULL REFERENCES sessions(session_id),
    recorded_at       TEXT NOT NULL,
    metric_name       TEXT NOT NULL,
    metric_category   TEXT NOT NULL,
    agent_name        TEXT,
    metric_value      REAL NOT NULL,
    metric_unit       TEXT
);
"""

_CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_diagnoses_session ON diagnoses(session_id);",
    "CREATE INDEX IF NOT EXISTS idx_agent_logs_session ON agent_logs(session_id);",
    "CREATE INDEX IF NOT EXISTS idx_agent_logs_agent ON agent_logs(agent_name);",
    "CREATE INDEX IF NOT EXISTS idx_guardrail_events_session ON guardrail_events(session_id);",
    "CREATE INDEX IF NOT EXISTS idx_guardrail_events_category ON guardrail_events(guardrail_category);",
    "CREATE INDEX IF NOT EXISTS idx_metrics_session ON metrics(session_id);",
    "CREATE INDEX IF NOT EXISTS idx_metrics_category ON metrics(metric_category);",
    "CREATE INDEX IF NOT EXISTS idx_metrics_agent ON metrics(agent_name);",
]


def _dt_str(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt else None


class DatabaseManager:
    def __init__(self, db_path: str = "database/agri_doctor.db") -> None:
        self.db_path = db_path
        self._in_memory = db_path == ":memory:"
        if not self._in_memory:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        # For in-memory databases, keep a persistent connection alive
        if self._in_memory:
            self._mem_conn: "sqlite3.Connection | None" = sqlite3.connect(
                ":memory:", check_same_thread=False
            )
            self._mem_conn.row_factory = sqlite3.Row
            self._mem_conn.execute("PRAGMA foreign_keys=ON;")
        else:
            self._mem_conn = None
        self.create_tables()
        logger.info("DatabaseManager initialised at %s", db_path)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        if self._in_memory and self._mem_conn is not None:
            # Reuse the persistent in-memory connection
            try:
                yield self._mem_conn
                self._mem_conn.commit()
            except Exception:
                self._mem_conn.rollback()
                raise
        else:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def create_tables(self) -> None:
        with self._connect() as conn:
            for ddl in [
                _CREATE_SESSIONS,
                _CREATE_DIAGNOSES,
                _CREATE_AGENT_LOGS,
                _CREATE_GUARDRAIL_EVENTS,
                _CREATE_METRICS,
            ]:
                conn.execute(ddl)
            for idx in _CREATE_INDEXES:
                conn.execute(idx)
        logger.debug("All tables and indexes verified.")

    # ── Sessions ────────────────────────────────────────────────────────────

    def save_session(self, session: Session) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions
                (session_id, created_at, completed_at, status,
                 llm_provider, text_model, vision_model,
                 image_hash, image_mime, image_size_bytes)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    session.session_id,
                    _dt_str(session.created_at),
                    _dt_str(session.completed_at),
                    session.status,
                    session.llm_provider,
                    session.text_model,
                    session.vision_model,
                    session.image_hash,
                    session.image_mime,
                    session.image_size_bytes,
                ),
            )

    def update_session_status(self, session_id: str, status: str, completed_at: Optional[datetime] = None) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET status=?, completed_at=? WHERE session_id=?",
                (status, _dt_str(completed_at or datetime.utcnow()), session_id),
            )

    def get_recent_sessions(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session_count_by_status(self) -> dict[str, int]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) as cnt FROM sessions GROUP BY status"
            ).fetchall()
        return {r["status"]: r["cnt"] for r in rows}

    # ── Diagnoses ────────────────────────────────────────────────────────────

    def save_diagnosis(self, diagnosis: Diagnosis) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO diagnoses
                (diagnosis_id, session_id, created_at, disease_name,
                 scientific_name, confidence, symptoms_json, alternatives_json,
                 advisory_text, research_text, safety_approved, risk_level,
                 full_report_text, image_quality)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    diagnosis.diagnosis_id,
                    diagnosis.session_id,
                    _dt_str(diagnosis.created_at),
                    diagnosis.disease_name,
                    diagnosis.scientific_name,
                    diagnosis.confidence,
                    diagnosis.symptoms_json,
                    diagnosis.alternatives_json,
                    diagnosis.advisory_text,
                    diagnosis.research_text,
                    int(diagnosis.safety_approved),
                    diagnosis.risk_level,
                    diagnosis.full_report_text,
                    diagnosis.image_quality,
                ),
            )

    # ── Agent Logs ───────────────────────────────────────────────────────────

    def log_agent_event(self, log: AgentLog) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_logs
                (log_id, session_id, agent_name, timestamp, success,
                 tokens_in, tokens_out, latency_ms, llm_model,
                 error_message, retry_count, raw_prompt_hash)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    log.log_id,
                    log.session_id,
                    log.agent_name,
                    _dt_str(log.timestamp),
                    int(log.success),
                    log.tokens_in,
                    log.tokens_out,
                    log.latency_ms,
                    log.llm_model,
                    log.error_message,
                    log.retry_count,
                    log.raw_prompt_hash,
                ),
            )

    def get_agent_performance_summary(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT agent_name,
                       COUNT(*) as total_calls,
                       SUM(success) as successful_calls,
                       AVG(latency_ms) as avg_latency_ms,
                       AVG(tokens_in) as avg_tokens_in,
                       AVG(tokens_out) as avg_tokens_out
                FROM agent_logs
                GROUP BY agent_name
                """
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Guardrail Events ─────────────────────────────────────────────────────

    def log_guardrail_event(self, event: GuardrailEvent) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO guardrail_events
                (event_id, session_id, timestamp, guardrail_category,
                 guardrail_name, passed, violations_json,
                 input_modified, output_modified, agent_name)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    event.event_id,
                    event.session_id,
                    _dt_str(event.timestamp),
                    event.guardrail_category,
                    event.guardrail_name,
                    int(event.passed),
                    event.violations_json,
                    int(event.input_modified),
                    int(event.output_modified),
                    event.agent_name,
                ),
            )

    def get_guardrail_summary(self) -> dict[str, dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT guardrail_category,
                       COUNT(*) as total,
                       SUM(CASE WHEN passed=0 THEN 1 ELSE 0 END) as violations,
                       SUM(input_modified) as inputs_modified,
                       SUM(output_modified) as outputs_modified
                FROM guardrail_events
                GROUP BY guardrail_category
                """
            ).fetchall()
        return {r["guardrail_category"]: dict(r) for r in rows}

    # ── Metrics ──────────────────────────────────────────────────────────────

    def save_metric(self, metric: Metric) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO metrics
                (metric_id, session_id, recorded_at, metric_name,
                 metric_category, agent_name, metric_value, metric_unit)
                VALUES (?,?,?,?,?,?,?,?)
                """,
                (
                    metric.metric_id,
                    metric.session_id,
                    _dt_str(metric.recorded_at),
                    metric.metric_name,
                    metric.metric_category,
                    metric.agent_name,
                    metric.metric_value,
                    metric.metric_unit,
                ),
            )

    def save_metrics_batch(self, metrics: list[Metric]) -> None:
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO metrics
                (metric_id, session_id, recorded_at, metric_name,
                 metric_category, agent_name, metric_value, metric_unit)
                VALUES (?,?,?,?,?,?,?,?)
                """,
                [
                    (
                        m.metric_id,
                        m.session_id,
                        _dt_str(m.recorded_at),
                        m.metric_name,
                        m.metric_category,
                        m.agent_name,
                        m.metric_value,
                        m.metric_unit,
                    )
                    for m in metrics
                ],
            )

    def get_metrics_by_category(self, category: str, limit: int = 500) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM metrics
                WHERE metric_category=?
                ORDER BY recorded_at DESC LIMIT ?
                """,
                (category, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_metrics_by_agent(self, agent_name: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM metrics WHERE agent_name=? ORDER BY recorded_at DESC",
                (agent_name,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_all_metrics(self, limit: int = 1000) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM metrics ORDER BY recorded_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]
