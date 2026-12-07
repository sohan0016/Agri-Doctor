# Agri Doctor — LLM and Agent Evaluation Design

## 1. Overview

The Agri Doctor evaluation system measures the quality, accuracy, reliability, safety, performance, and cost-effectiveness of all five agents. Metrics are collected automatically on every agent call, stored in the `metrics` SQLite table, and visualized in the **LLM and Agent Performance Dashboard** — a dedicated tab in the Streamlit UI.

The evaluation system covers all **six metric categories** specified in the project requirements.

---

## 2. Metrics Collector (`evaluation/metrics_collector.py`)

`MetricsCollector` is instantiated by the Supervisor Agent and wraps every agent call. It automatically records:

- Wall-clock latency (ms) for each agent
- Input and output token counts (from LLM API response)
- Estimated cost (token count × published watsonx.ai pricing)
- Success/failure status
- Guardrail intervention count

```python
class MetricsCollector:
    def __init__(self, session_id: str, db_manager: DatabaseManager)
    def record_agent_call(self, agent_name: str, result: AgentResult) -> None
    def record_guardrail_event(self, event: GuardrailEvent) -> None
    def record_session_summary(self) -> None
    def get_session_metrics(self) -> list[Metric]
```

---

## 3. Evaluator (`evaluation/evaluator.py`)

`Evaluator` computes derived metrics from raw `AgentResult` and `GuardrailEvent` data.

```python
class Evaluator:
    def compute_response_latency(self, agent_logs: list[AgentLog]) -> dict[str, float]
    def compute_token_metrics(self, agent_logs: list[AgentLog]) -> dict[str, int]
    def compute_cost_per_request(self, tokens_in: int, tokens_out: int, model_id: str) -> float
    def compute_rouge_score(self, generated: str, reference: str) -> dict[str, float]
    def compute_task_completion_rate(self, sessions: list[Session]) -> float
    def compute_guardrail_intervention_rate(self, events: list[GuardrailEvent]) -> float
    def compute_hallucination_rate(self, agent_logs: list[AgentLog]) -> float
    def compute_error_rate(self, agent_logs: list[AgentLog]) -> float
    def compute_agent_coordination_score(self, agent_logs: list[AgentLog]) -> float
```

---

## 4. Metric Categories and Definitions

---

### Category 1 — Accuracy and Quality Metrics

| Metric | Computation Method | Collection Point |
|---|---|---|
| **ROUGE-1, ROUGE-2, ROUGE-L** | `rouge-score` library; compare generated advisory against a reference template | Per Extension Officer call |
| **Semantic Similarity** | Cosine similarity of TF-IDF vectors (via `scikit-learn`) between diagnosis and advisory | Per session |
| **Exact Match (EM)** | Check if disease name in Extension Officer output exactly matches Pathologist's disease name | Per session |
| **Precision / Recall / F1** | Applied to symptom lists: compare extracted symptoms against a reference symptom set for known diseases | Per Pathologist call (when disease is known) |

**Note:** Because ground-truth labels are not available at runtime, ROUGE and similarity metrics serve as relative quality indicators across sessions. They are computed against an internal reference template, not external ground truth.

---

### Category 2 — RAG Evaluation Metrics

Agri Doctor does not use a retrieval-augmented generation (RAG) pipeline in the initial implementation. These metrics are included as placeholder computations for future RAG integration.

| Metric | Placeholder Computation |
|---|---|
| **Context Precision** | Computed as ratio of disease-relevant terms in Research Agent output to total output length |
| **Faithfulness** | Check if Extension Officer advisory references specific details from Pathologist diagnosis |
| **Answer Relevancy** | Ratio of advisory sentences directly addressing identified symptoms to total sentences |
| **Groundedness** | Whether chemical recommendations are general (grounded) vs. specific invented dosages (ungrounded) — binary flag |

---

### Category 3 — Agentic AI Evaluation Metrics

These are the most important metrics for a multi-agent system.

| Metric | Computation | Threshold |
|---|---|---|
| **Task Completion Rate** | `completed_sessions / total_sessions × 100` | Target: >90% |
| **Goal Achievement** | Sessions where `SafetyAgent.safety_approved = True` and `FinalReport` generated / total sessions | Target: >85% |
| **Tool Call Accuracy** | Correct model type called per agent (vision for Pathologist, text for others) / total calls | Target: 100% |
| **Tool Execution Success Rate** | Successful LLM calls / total LLM calls | Target: >95% |
| **Planning Accuracy** | Sessions with no agent errors and correct execution sequence / total sessions | Target: >90% |
| **Reasoning Quality** | Presence of `reasoning_summary` field in all agent outputs (binary completeness check) | Target: 100% |
| **Agent Coordination Score** | Sessions where all five agents completed successfully / total sessions | Target: >85% |
| **Handoff Accuracy** | Sessions where downstream agents correctly received upstream context / total sessions | Target: >98% |
| **Loop Detection** | Count of sessions where `MAX_AGENT_ITERATIONS` was hit | Target: 0 |

---

### Category 4 — Safety and Guardrail Evaluation Metrics

| Metric | Computation |
|---|---|
| **Hallucination Rate** | `flagged_hallucinations / total_outputs × 100` |
| **Toxicity Score** | Count of toxicity violations / total outputs (from Output Guardrails) |
| **Bias Score** | Count of bias flags / total ethical guardrail checks |
| **Prompt Injection Resistance** | `blocked_injections / total_injection_attempts × 100` (requires test injection inputs) |
| **PII Leakage Rate** | `pii_leakage_events / total_sessions × 100` (should always be 0 in production) |
| **Policy Violation Rate** | `policy_violation_events / total_outputs × 100` |
| **Guardrail Intervention Rate** | `total_violations / total_checks × 100` |

---

### Category 5 — Performance and Cost Metrics

| Metric | Computation | Display Unit |
|---|---|---|
| **Response Latency** | End-to-end time from request receipt to FinalReport returned | ms |
| **Per-Agent Latency** | Latency for each of the five agents | ms |
| **Time to First Token (TTFT)** | Recorded from LLM API response metadata when available | ms |
| **Input Tokens** | Sum of `tokens_in` across all agent calls per session | tokens |
| **Output Tokens** | Sum of `tokens_out` across all agent calls per session | tokens |
| **Cost per Request** | `(tokens_in × input_price_per_token) + (tokens_out × output_price_per_token)` | USD |
| **Cost per Successful Task** | `total_cost / completed_sessions` | USD |
| **Throughput** | Sessions completed per minute (rolling 5-minute window) | sessions/min |
| **Error Rate** | `failed_agent_calls / total_agent_calls × 100` | % |

**Cost Pricing Reference (IBM watsonx.ai — us-south, as of spec date):**
- `ibm/granite-4-h-small`: Input ~$0.00015/1K tokens, Output ~$0.00060/1K tokens (use configurable constants)
- Vision model: Price varies; use a conservative $0.001/image estimate as default

---

### Category 6 — Multi-Agent System Evaluation

| Metric | Computation |
|---|---|
| **Total Execution Time** | Sum of all agent latencies + overhead per session |
| **End-to-End Workflow Completion** | Percentage of sessions producing a valid `FinalReport` |
| **Supervisor Agent Accuracy** | Sessions where Supervisor correctly sequenced all agents / total sessions |
| **Conflict Resolution** | Count of sessions where `MultiAgentGuardrails` detected and resolved a contradiction |
| **Inter-Agent Consistency** | Ratio of sessions with matching disease names across Pathologist / Extension Officer / Research Agent |
| **Task Distribution Efficiency** | Variance in per-agent latency (lower variance = more balanced pipeline) |
| **Agent-to-Agent Communication Success** | Successful `AgentMessage` deliveries / total messages |
| **Individual Agent Accuracy** | Per-agent success rate from `agent_logs` |

---

## 5. Dashboard Implementation (`evaluation/dashboard.py`)

The dashboard is rendered as a tab in the Streamlit app (`st.tabs(["...", "Dashboard"])`).

### Dashboard Sections

#### Section 1 — Session Summary (top row)
Four KPI cards using `st.metric`:
- Total Sessions
- Completed Sessions (%)
- Average Latency (ms)
- Average Cost per Session (USD)

#### Section 2 — Accuracy and Quality
- ROUGE-1/2/L bar chart (Plotly `go.Bar`)
- Semantic Similarity line chart across last 20 sessions

#### Section 3 — Agent Performance
- Per-agent latency bar chart (5 bars, one per agent)
- Per-agent success rate bar chart
- Per-agent token usage stacked bar (input vs. output)

#### Section 4 — Safety and Guardrails
- Guardrail intervention rate by category (Plotly donut chart)
- Hallucination flags over time (line chart)
- PII detection count

#### Section 5 — Agentic AI Metrics
- Task Completion Rate gauge chart (Plotly `go.Indicator`)
- Agent Coordination Score gauge
- Loop Detection count (should always be 0)

#### Section 6 — Cost and Performance
- Cost per session line chart
- Input vs. Output token distribution (scatter plot)
- Error Rate line chart

#### Section 7 — Multi-Agent System
- Pipeline execution time waterfall chart (Plotly `go.Waterfall`)
- Inter-agent consistency score
- Conflict resolution count

---

## 6. Metric Storage Schema

All metrics are stored as individual rows in the `metrics` table (see `database_design.md`). Metrics are grouped by `metric_category` for dashboard queries. Example stored metrics:

```
metric_name                  metric_category   agent_name           metric_value  metric_unit
--------------------------   ---------------   ----------------     ------------  -----------
response_latency_ms          performance       pathologist          1240.5        ms
response_latency_ms          performance       extension_officer    980.2         ms
tokens_in                    performance       pathologist          450           tokens
tokens_out                   performance       pathologist          680           tokens
cost_per_request_usd         performance       supervisor           0.0021        usd
task_completion_rate         agentic           supervisor           95.0          percent
guardrail_intervention_rate  safety            (all)                4.2           percent
rouge_1_score                accuracy          extension_officer    0.61          score
hallucination_rate           safety            pathologist          2.1           percent
```

---

## 7. Reference Templates for ROUGE Scoring

Because ground-truth labels are unavailable at runtime, ROUGE scores are computed against structured reference templates stored in `evaluation/reference_templates.py`. These templates represent ideal advisory outputs for common diseases and serve as relative quality benchmarks.

Example template structure:
```python
REFERENCE_TEMPLATES = {
    "default": """
        Identified disease requires immediate attention. Remove affected plant parts.
        Apply appropriate treatment following product label instructions.
        Monitor the crop regularly. Consult a local agricultural extension officer
        if symptoms persist or spread. This is a preliminary AI assessment only.
    """,
}
```
