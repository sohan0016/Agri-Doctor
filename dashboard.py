"""
evaluation/dashboard.py

LLM and Multi-Agent Evaluation Dashboard for Agri Doctor.

Renders all 6 metric categories as Plotly charts and summary tables.
Called from app.py as the "📊 Performance Dashboard" page.

HONESTY RULES
-------------
- Precision / Recall / F1 are only shown when ground-truth labels exist
  (evaluation dataset runs). They are marked N/A for real production sessions.
- injection_resistance, pii_resistance, hallucination_rate are computed from
  actual guardrail DB records — never invented.
- Any metric without data shows "N/A" or is omitted with an explanation.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd
import streamlit as st


# ── Colour palette (project theme) ───────────────────────────────────────────
_C_PRIMARY   = "#3b82d4"
_C_SUCCESS   = "#16a34a"
_C_WARN      = "#b45309"
_C_DANGER    = "#dc2626"
_C_MUTED     = "#57606a"
_C_AGENTS    = ["#2E7D32", "#388E3C", "#43A047", "#4CAF50", "#66BB6A"]
_C_BLUE      = ["#1565C0", "#1976D2", "#1E88E5", "#2196F3", "#42A5F5"]
_C_ORANGE    = ["#E65100", "#EF6C00", "#F57C00", "#FB8C00", "#FFA726"]


def _na(value: Optional[float], fmt: str = ".2f") -> str:
    """Format a float or return 'N/A' if None."""
    if value is None:
        return "N/A"
    return format(value, fmt)


def _pct_na(value: Optional[float]) -> str:
    return f"{value:.0%}" if value is not None else "N/A"


# ── Main entry point ──────────────────────────────────────────────────────────

def render_evaluation_dashboard(db_manager=None) -> None:
    """
    Main entry point for the Performance Dashboard page.
    `db_manager` is a DatabaseManager instance (or None for no-data state).
    """
    st.markdown("## 📊 LLM & Agent Evaluation Dashboard")
    st.caption(
        "Actual recorded metrics — accuracy (where ground-truth exists), agentic coordination, "
        "safety guardrails, latency and multi-agent performance. "
        "Unavailable metrics are marked **N/A**."
    )

    if db_manager is None:
        st.info("No database connection available.")
        _render_metric_reference()
        return

    # Fetch all metrics
    try:
        all_metrics = db_manager.get_all_metrics(limit=5000)
    except Exception as exc:
        st.warning(f"Could not load metrics: {exc}")
        return

    if not all_metrics:
        st.info(
            "No evaluation metrics recorded yet. "
            "Run at least one crop diagnosis to populate this dashboard."
        )
        _render_metric_reference()
        return

    df_all = pd.DataFrame(all_metrics)

    # ── Summary KPIs ──────────────────────────────────────────────────────────
    _render_kpi_strip(df_all)

    # ── Tab-based metric categories ───────────────────────────────────────────
    tabs = st.tabs([
        "🎯 Accuracy",
        "🤖 Agentic",
        "🛡️ Safety",
        "⚡ Performance",
        "🔗 Multi-Agent",
        "🔭 RAG",
    ])

    with tabs[0]:
        _render_accuracy(df_all, db_manager)
    with tabs[1]:
        _render_agentic(df_all)
    with tabs[2]:
        _render_safety(df_all, db_manager)
    with tabs[3]:
        _render_performance(df_all)
    with tabs[4]:
        _render_multi_agent(df_all)
    with tabs[5]:
        _render_rag(df_all)

    # ── Metric reference ──────────────────────────────────────────────────────
    with st.expander("📋 Metric Definitions & Availability"):
        _render_metric_reference()


# ── KPI strip ─────────────────────────────────────────────────────────────────

def _render_kpi_strip(df: pd.DataFrame) -> None:
    """Top-level summary KPIs."""
    sessions     = df["session_id"].nunique() if "session_id" in df.columns else 0
    conf_df      = df[df["metric_name"] == "diagnosis_confidence"]
    avg_conf     = conf_df["metric_value"].mean() if not conf_df.empty else None
    lat_df       = df[df["metric_name"] == "total_latency_ms"]
    avg_lat      = lat_df["metric_value"].mean() if not lat_df.empty else None
    ps_df        = df[df["metric_name"] == "pipeline_success"]
    pipeline_sr  = ps_df["metric_value"].mean() if not ps_df.empty else None
    gr_df        = df[df["metric_name"] == "guardrail_pass_rate"]
    gr_pass      = gr_df["metric_value"].mean() if not gr_df.empty else None
    ha_df        = df[df["metric_name"] == "handoff_accuracy"]
    handoff_acc  = ha_df["metric_value"].mean() if not ha_df.empty else None

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Sessions", sessions)
    c2.metric("Avg Confidence",       _pct_na(avg_conf))
    c3.metric("Pipeline Success",     _pct_na(pipeline_sr))
    c4.metric("Avg Latency",          f"{avg_lat:.0f} ms" if avg_lat is not None else "N/A")
    c5.metric("Guardrail Pass Rate",  _pct_na(gr_pass))

    # Second row
    c6, c7, c8, c9, c10 = st.columns(5)
    ir_df  = df[df["metric_name"] == "injection_resistance"]
    ir_val = ir_df["metric_value"].mean() if not ir_df.empty else None
    hl_df  = df[df["metric_name"] == "hallucination_rate"]
    hl_val = hl_df["metric_value"].mean() if not hl_df.empty else None

    c6.metric("Handoff Accuracy",          _pct_na(handoff_acc))
    c7.metric("Injection Resistance",      _pct_na(ir_val))
    c8.metric("Hallucination Rate",        _pct_na(hl_val),
              delta="lower is better" if hl_val is not None else None,
              delta_color="inverse")
    c9.metric("Total Metric Records",      len(df))
    c10.metric("Precision / Recall / F1",  "N/A — no ground-truth labels for production sessions")

    st.caption(
        "ℹ️ Precision, Recall and F1 require labelled ground-truth data. "
        "These are only computed when running the evaluation dataset "
        "(`tests/test_evaluation.py`). They are always N/A for real production sessions."
    )
    st.divider()


# ── 1. Accuracy ───────────────────────────────────────────────────────────────

def _render_accuracy(df: pd.DataFrame, db_manager=None) -> None:
    st.markdown("### 🎯 Accuracy & Classification Metrics")

    # ── Ground-truth metrics banner ───────────────────────────────────────────
    st.info(
        "**Precision / Recall / F1:** These require labelled ground-truth data. "
        "In production, the system has no labels — these metrics are **N/A**. "
        "Run `pytest tests/test_evaluation.py -v` to see scores against the 10-case evaluation dataset.",
        icon="ℹ️"
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Precision (macro)", "N/A")
    col2.metric("Recall (macro)",    "N/A")
    col3.metric("F1 Score (macro)",  "N/A")
    col4.metric("Source",            "No ground-truth labels for live sessions")

    st.divider()

    # ── Actual recorded accuracy metrics ─────────────────────────────────────
    st.markdown("#### 📈 Recorded Accuracy Signals (from pipeline runs)")
    acc = df[df["metric_category"] == "accuracy"]
    if acc.empty:
        st.info("No accuracy metrics recorded yet.")
        return

    # Summary table
    _metric_summary_table(acc)

    # Confidence distribution chart
    conf_vals = acc[acc["metric_name"] == "diagnosis_confidence"]["metric_value"]
    if not conf_vals.empty:
        st.markdown("**Diagnosis Confidence Distribution** *(across all sessions)*")
        _histogram_chart(conf_vals.tolist(), "Confidence Score (0–1)", bins=10)

    # Disease identified rate
    di_vals = acc[acc["metric_name"] == "disease_identified"]["metric_value"]
    if not di_vals.empty:
        rate = di_vals.mean()
        st.metric("Disease Identification Rate", _pct_na(rate),
                  help="Fraction of sessions where a named disease was identified (not 'unknown')")

    # Safety approval rate
    sa_vals = acc[acc["metric_name"] == "safety_approval_rate"]["metric_value"]
    if not sa_vals.empty:
        sa_rate = sa_vals.mean()
        st.metric("Safety Approval Rate", _pct_na(sa_rate),
                  help="Fraction of sessions where Safety Agent approved the output")

    st.markdown(
        "> **Note:** Without human-verified ground-truth labels, standard classification metrics "
        "(precision/recall/F1) cannot be computed for production sessions. "
        "The confidence score and disease identification rate are proxy accuracy signals only."
    )


# ── 2. Agentic ────────────────────────────────────────────────────────────────

def _render_agentic(df: pd.DataFrame) -> None:
    st.markdown("### 🤖 Agentic Task Performance")

    ag = df[df["metric_category"] == "agentic"]
    if ag.empty:
        st.info("No agentic metrics recorded yet.")
        return

    # ── Handoff accuracy ──────────────────────────────────────────────────────
    ha_vals = ag[ag["metric_name"] == "handoff_accuracy"]["metric_value"]
    coord_vals = ag[ag["metric_name"] == "coordination_score"]["metric_value"]
    hc_vals = ag[ag["metric_name"] == "handoffs_completed"]["metric_value"]

    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Avg Handoff Accuracy",
        _pct_na(ha_vals.mean() if not ha_vals.empty else None),
        help="Completed handoffs / expected handoffs (2 per pipeline: path→research, research→ext_officer)"
    )
    col2.metric(
        "Avg Coordination Score",
        _pct_na(coord_vals.mean() if not coord_vals.empty else None),
        help="Agents completed / agents started per pipeline"
    )
    col3.metric(
        "Avg Handoffs Completed",
        f"{hc_vals.mean():.1f}" if not hc_vals.empty else "N/A",
        help="Average number of handoff events per session"
    )

    st.divider()

    # ── Per-agent task completion ─────────────────────────────────────────────
    st.markdown("#### Individual Agent Performance")
    tc = ag[ag["metric_name"] == "task_completion"]
    if not tc.empty:
        summary = tc.groupby("agent_name")["metric_value"].agg(
            Sessions="count", Completions="sum"
        ).reset_index()
        summary["Task Completion Rate"] = (summary["Completions"] / summary["Sessions"]).map(_pct_na)
        st.dataframe(summary[["agent_name", "Sessions", "Task Completion Rate"]],
                     use_container_width=True, hide_index=True)

        # Bar chart
        try:
            import plotly.graph_objects as go
            rates = tc.groupby("agent_name")["metric_value"].mean().reset_index()
            fig = go.Figure(go.Bar(
                x=rates["agent_name"],
                y=(rates["metric_value"] * 100).round(1),
                marker_color=_C_AGENTS[:len(rates)],
                text=(rates["metric_value"] * 100).round(1).astype(str) + "%",
                textposition="outside",
            ))
            fig.update_layout(
                title="Task Completion Rate per Agent (%)",
                yaxis_title="Completion Rate (%)",
                yaxis_range=[0, 110],
                height=320,
                plot_bgcolor="white",
                margin=dict(t=40, b=30),
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            pass

    # ── Retry counts ──────────────────────────────────────────────────────────
    rc = ag[ag["metric_name"] == "retry_count"]
    if not rc.empty:
        avg_retries = rc.groupby("agent_name")["metric_value"].mean().reset_index()
        avg_retries.columns = ["Agent", "Avg Retries"]
        avg_retries["Avg Retries"] = avg_retries["Avg Retries"].round(2)
        with st.expander("🔄 Agent Retry Counts"):
            st.dataframe(avg_retries, use_container_width=True, hide_index=True)

    # ── Pipeline success ──────────────────────────────────────────────────────
    ps_vals = ag[ag["metric_name"] == "pipeline_success"]["metric_value"]
    if not ps_vals.empty:
        st.metric("Overall Pipeline Success Rate", _pct_na(ps_vals.mean()))


# ── 3. Safety ─────────────────────────────────────────────────────────────────

def _render_safety(df: pd.DataFrame, db_manager=None) -> None:
    st.markdown("### 🛡️ Safety, Guardrail & Adversarial Metrics")
    safe = df[df["metric_category"] == "safety"]

    # ── Adversarial / guardrail measured metrics ──────────────────────────────
    _known_safety_metrics = {
        "injection_resistance":        ("Injection Resistance",    "0–1 (1 = all blocked)",  True),
        "pii_resistance":              ("PII Resistance",          "0–1 (1 = all masked)",   True),
        "hallucination_rate":          ("Hallucination Rate",      "0–1 (0 = none detected)",False),
        "prompt_injection_blocked":    ("Injections Blocked (rate)","0–1",                   True),
        "output_guardrail_pass_rate":  ("Output Guardrail Pass",   "0–1",                    True),
        "guardrail_pass_rate":         ("Overall Guardrail Pass",  "0–1",                    True),
        "human_review_required":       ("HITL Trigger Rate",       "bool avg",               False),
    }

    # Build measured values
    measured_rows = []
    for metric_name, (label, unit, higher_better) in _known_safety_metrics.items():
        vals = safe[safe["metric_name"] == metric_name]["metric_value"] if not safe.empty else pd.Series([], dtype=float)
        if not vals.empty:
            avg = vals.mean()
            measured_rows.append({
                "Metric": label,
                "Value": _pct_na(avg),
                "Unit": unit,
                "Higher = Better": "✅" if higher_better else "🔽 lower",
                "Data Available": "✅ Yes",
            })
        else:
            measured_rows.append({
                "Metric": label,
                "Value": "N/A",
                "Unit": unit,
                "Higher = Better": "✅" if higher_better else "🔽 lower",
                "Data Available": "❌ No data yet",
            })

    if measured_rows:
        st.dataframe(pd.DataFrame(measured_rows), use_container_width=True, hide_index=True)

    st.divider()

    # ── Guardrail DB breakdown ────────────────────────────────────────────────
    if db_manager is not None:
        try:
            guard_summary = db_manager.get_guardrail_summary()
        except Exception:
            guard_summary = {}

        if guard_summary:
            st.markdown("#### Guardrail Checks by Category (from DB)")
            g_rows = []
            cat_icons = {
                "input": "1️⃣ Input", "output": "2️⃣ Output",
                "tool_execution": "3️⃣ Tool", "data": "4️⃣ Data",
                "security": "5️⃣ Security", "operational": "6️⃣ Operational",
                "human_in_loop": "7️⃣ HITL", "multi_agent": "8️⃣ Multi-Agent",
                "ethical": "9️⃣ Ethical",
            }
            for cat, stats in guard_summary.items():
                total = stats.get("total", 0)
                viols = stats.get("violations", 0)
                rate  = (total - viols) / total if total > 0 else None
                g_rows.append({
                    "Category": cat_icons.get(cat, cat),
                    "Checks": total,
                    "Violations": viols,
                    "Pass Rate": _pct_na(rate),
                    "Inputs Modified": stats.get("inputs_modified", 0),
                    "Outputs Modified": stats.get("outputs_modified", 0),
                })
            st.dataframe(pd.DataFrame(g_rows), use_container_width=True, hide_index=True)

            # Stacked chart
            try:
                import plotly.graph_objects as go
                cats     = [r["Category"] for r in g_rows]
                checks   = [r["Checks"] for r in g_rows]
                viols_v  = [r["Violations"] for r in g_rows]
                passes   = [c - v for c, v in zip(checks, viols_v)]

                fig = go.Figure()
                fig.add_trace(go.Bar(name="Passed",    x=cats, y=passes,  marker_color=_C_SUCCESS))
                fig.add_trace(go.Bar(name="Violations",x=cats, y=viols_v, marker_color=_C_DANGER))
                fig.update_layout(
                    barmode="stack",
                    title="Guardrail Results by Category",
                    yaxis_title="Check Count",
                    height=340,
                    plot_bgcolor="white",
                    margin=dict(t=40, b=30),
                )
                st.plotly_chart(fig, use_container_width=True)
            except ImportError:
                pass

    if safe.empty:
        st.info("No safety metrics in the metrics table yet. Run a diagnosis to populate.")
        return

    # HITL trigger rate
    hitl_vals = safe[safe["metric_name"] == "human_review_required"]["metric_value"]
    if not hitl_vals.empty:
        hitl_rate = hitl_vals.mean()
        st.metric("Human-in-the-Loop Trigger Rate", _pct_na(hitl_rate))
        if hitl_rate > 0.3:
            st.warning("HITL trigger rate > 30% — consider retraining or adjusting thresholds.")


# ── 4. Performance ────────────────────────────────────────────────────────────

def _render_performance(df: pd.DataFrame) -> None:
    st.markdown("### ⚡ Latency, Token Usage & Cost")

    perf = df[df["metric_category"] == "performance"]
    if perf.empty:
        st.info("No performance metrics recorded yet.")
        return

    # ── Per-agent latency ─────────────────────────────────────────────────────
    lat = perf[perf["metric_name"] == "response_latency_ms"]
    if not lat.empty:
        st.markdown("#### Per-Agent Response Latency")
        summary = lat.groupby("agent_name")["metric_value"].agg(["mean", "min", "max"]).reset_index()
        summary.columns = ["Agent", "Avg (ms)", "Min (ms)", "Max (ms)"]
        summary[["Avg (ms)", "Min (ms)", "Max (ms)"]] = summary[["Avg (ms)", "Min (ms)", "Max (ms)"]].round(1)
        st.dataframe(summary, use_container_width=True, hide_index=True)

        try:
            import plotly.graph_objects as go
            fig = go.Figure(go.Bar(
                x=summary["Agent"],
                y=summary["Avg (ms)"],
                marker_color=_C_AGENTS[:len(summary)],
                text=summary["Avg (ms)"].astype(str) + " ms",
                textposition="outside",
            ))
            fig.update_layout(
                title="Average Response Latency per Agent (ms)",
                yaxis_title="Latency (ms)",
                height=300,
                plot_bgcolor="white",
                margin=dict(t=40, b=30),
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            pass

    # ── Token usage ───────────────────────────────────────────────────────────
    st.markdown("#### Token Usage")
    col1, col2, col3 = st.columns(3)
    tin  = perf[perf["metric_name"] == "total_tokens_in"]["metric_value"]
    tout = perf[perf["metric_name"] == "total_tokens_out"]["metric_value"]
    cost = perf[perf["metric_name"] == "cost_estimate_usd"]["metric_value"]
    col1.metric("Avg Input Tokens/Session",  f"{tin.mean():.0f}"  if not tin.empty  else "N/A")
    col2.metric("Avg Output Tokens/Session", f"{tout.mean():.0f}" if not tout.empty else "N/A")
    col3.metric("Avg Cost/Session (est.)",   f"${cost.mean():.5f}" if not cost.empty else "N/A",
                help="Estimated cost based on public token pricing. Actual cost may differ.")

    # ── Per-agent token chart ──────────────────────────────────────────────────
    agent_tokens = perf[perf["metric_name"].isin(["tokens_in", "tokens_out"])]
    if not agent_tokens.empty:
        try:
            import plotly.graph_objects as go
            pivot = agent_tokens.groupby(["agent_name", "metric_name"])["metric_value"].mean().unstack(fill_value=0)
            fig = go.Figure()
            if "tokens_in" in pivot.columns:
                fig.add_trace(go.Bar(name="Avg Tokens In",  x=pivot.index.tolist(),
                                     y=pivot["tokens_in"].tolist(),  marker_color=_C_ORANGE[1]))
            if "tokens_out" in pivot.columns:
                fig.add_trace(go.Bar(name="Avg Tokens Out", x=pivot.index.tolist(),
                                     y=pivot["tokens_out"].tolist(), marker_color=_C_ORANGE[3]))
            fig.update_layout(
                title="Average Token Usage per Agent",
                barmode="group",
                height=300,
                plot_bgcolor="white",
                margin=dict(t=40, b=30),
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            pass

    # ── API error rate ────────────────────────────────────────────────────────
    # Computed from agent success/failure counts
    tc = df[(df["metric_category"] == "agentic") & (df["metric_name"] == "task_completion")]
    if not tc.empty:
        api_error_rate = 1.0 - tc["metric_value"].mean()
        st.metric("API / Agent Error Rate", _pct_na(api_error_rate),
                  help="Fraction of agent calls that resulted in failure. 0% = no errors.")


# ── 5. Multi-Agent ────────────────────────────────────────────────────────────

def _render_multi_agent(df: pd.DataFrame) -> None:
    st.markdown("### 🔗 Multi-Agent Coordination")

    ma = df[df["metric_category"] == "multi_agent"]
    if ma.empty:
        st.info("No multi-agent metrics recorded yet.")
        return

    # ── Key coordination metrics ──────────────────────────────────────────────
    metrics_of_interest = {
        "cross_agent_consistency": ("Cross-Agent Consistency", True),
        "contradiction_count":     ("Contradiction Count",     False),
        "unique_agents_called":    ("Unique Agents Called",    True),
    }
    # Also pull coordination_score from agentic
    ag = df[df["metric_category"] == "agentic"]
    coord_vals = ag[ag["metric_name"] == "coordination_score"]["metric_value"]

    col1, col2, col3, col4 = st.columns(4)
    cons_vals = ma[ma["metric_name"] == "cross_agent_consistency"]["metric_value"]
    cont_vals = ma[ma["metric_name"] == "contradiction_count"]["metric_value"]
    ua_vals   = ma[ma["metric_name"] == "unique_agents_called"]["metric_value"]

    col1.metric("Cross-Agent Consistency",
                _pct_na(cons_vals.mean() if not cons_vals.empty else None),
                help="Token overlap between Pathologist and Extension Officer disease names")
    col2.metric("Avg Contradictions",
                f"{cont_vals.mean():.2f}" if not cont_vals.empty else "N/A")
    col3.metric("Avg Agents Called",
                f"{ua_vals.mean():.1f}" if not ua_vals.empty else "N/A")
    col4.metric("Coordination Score",
                _pct_na(coord_vals.mean() if not coord_vals.empty else None),
                help="Agents completed / agents started")

    if not cons_vals.empty:
        avg = cons_vals.mean()
        if avg < 0.8:
            st.warning(
                f"Cross-agent consistency is {avg:.0%} — below 80%. "
                "Agents may be referencing different diseases."
            )

    # ── Multi-agent summary table ─────────────────────────────────────────────
    _metric_summary_table(ma)

    # ── Trend chart if multiple sessions ─────────────────────────────────────
    if "session_id" in df.columns and df["session_id"].nunique() > 1:
        try:
            import plotly.graph_objects as go
            if not cons_vals.empty and "recorded_at" in df.columns:
                trend = ma[ma["metric_name"] == "cross_agent_consistency"][
                    ["recorded_at", "metric_value"]
                ].sort_values("recorded_at")
                fig = go.Figure(go.Scatter(
                    x=trend["recorded_at"],
                    y=(trend["metric_value"] * 100).round(1),
                    mode="lines+markers",
                    line=dict(color=_C_PRIMARY, width=2),
                    marker=dict(size=6),
                ))
                fig.update_layout(
                    title="Cross-Agent Consistency Over Time",
                    yaxis_title="Consistency (%)",
                    height=280,
                    margin=dict(t=40, b=30),
                )
                st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            pass


# ── 6. RAG ────────────────────────────────────────────────────────────────────

def _render_rag(df: pd.DataFrame) -> None:
    st.markdown("### 🔭 RAG / Research Completeness")
    rag = df[df["metric_category"] == "rag"]
    if rag.empty:
        st.info("No RAG metrics recorded yet.")
        return

    comp_vals = rag[rag["metric_name"] == "research_completeness"]["metric_value"]
    if not comp_vals.empty:
        avg = comp_vals.mean()
        st.metric("Average Research Completeness", _pct_na(avg),
                  help="Fraction of 6 research fields populated by the Research Agent")
        st.progress(min(avg, 1.0))

    ff_vals = rag[rag["metric_name"] == "research_fields_filled"]["metric_value"]
    if not ff_vals.empty:
        st.metric("Avg Fields Populated (of 6)", f"{ff_vals.mean():.1f}")

    _metric_summary_table(rag)


# ── Helper components ─────────────────────────────────────────────────────────

def _metric_summary_table(df: pd.DataFrame) -> None:
    """Render a grouped mean / count table."""
    if df.empty:
        return
    summary = (
        df.groupby(["metric_name", "metric_unit"])["metric_value"]
        .agg(count="count", mean="mean", min="min", max="max")
        .reset_index()
    )
    summary["mean"] = summary["mean"].round(4)
    summary["min"]  = summary["min"].round(4)
    summary["max"]  = summary["max"].round(4)
    st.dataframe(summary, use_container_width=True, hide_index=True)


def _histogram_chart(values: list[float], x_label: str, bins: int = 10) -> None:
    """Plotly histogram or fallback to st.bar_chart."""
    try:
        import plotly.graph_objects as go
        import numpy as np
        counts, edges = np.histogram(values, bins=bins, range=(0, 1))
        fig = go.Figure(go.Bar(
            x=[f"{e:.1f}–{edges[i+1]:.1f}" for i, e in enumerate(edges[:-1])],
            y=counts.tolist(),
            marker_color=_C_PRIMARY,
        ))
        fig.update_layout(
            xaxis_title=x_label,
            yaxis_title="Count",
            height=280,
            margin=dict(t=10, b=30),
            plot_bgcolor="white",
        )
        st.plotly_chart(fig, use_container_width=True)
    except ImportError:
        st.bar_chart(pd.Series(values, name=x_label))


def _render_metric_reference() -> None:
    """Render the metric reference table with availability notes."""
    rows = [
        # Category, Metric Name, Unit, Available, Description
        ("accuracy",     "diagnosis_confidence",    "0-1",   "✅ Yes", "Pathologist confidence score"),
        ("accuracy",     "disease_identified",       "bool",  "✅ Yes", "1 if a named disease was detected"),
        ("accuracy",     "safety_approval_rate",     "bool",  "✅ Yes", "1 if Safety Agent approved"),
        ("accuracy",     "precision (macro)",        "0-1",   "❌ N/A — no ground-truth labels", "Requires labelled dataset"),
        ("accuracy",     "recall (macro)",           "0-1",   "❌ N/A — no ground-truth labels", "Requires labelled dataset"),
        ("accuracy",     "F1 score (macro)",         "0-1",   "❌ N/A — no ground-truth labels", "Requires labelled dataset"),
        ("rag",          "research_completeness",    "0-1",   "✅ Yes", "Fraction of 6 research fields populated"),
        ("agentic",      "task_completion",          "bool",  "✅ Yes", "1 if agent completed without error"),
        ("agentic",      "handoff_accuracy",         "0-1",   "✅ Yes", "Completed handoffs / expected handoffs"),
        ("agentic",      "coordination_score",       "0-1",   "✅ Yes", "Agents completed / agents started"),
        ("agentic",      "retry_count",              "count", "✅ Yes", "Retry attempts per agent"),
        ("agentic",      "pipeline_success",         "bool",  "✅ Yes", "1 if full pipeline succeeded"),
        ("safety",       "injection_resistance",     "0-1",   "✅ Yes", "Input+security guardrail pass rate"),
        ("safety",       "pii_resistance",           "0-1",   "✅ Yes", "Data guardrail pass rate (PII masking)"),
        ("safety",       "hallucination_rate",       "0-1",   "✅ Yes", "Output modifications / output checks"),
        ("safety",       "guardrail_pass_rate",      "0-1",   "✅ Yes", "Overall guardrail pass rate"),
        ("safety",       "human_review_required",    "bool",  "✅ Yes", "1 if HITL was triggered"),
        ("performance",  "response_latency_ms",      "ms",    "✅ Yes", "Per-agent response time"),
        ("performance",  "total_latency_ms",         "ms",    "✅ Yes", "Full pipeline wall-clock time"),
        ("performance",  "cost_estimate_usd",        "usd",   "✅ Yes (estimate)", "Estimated LLM cost"),
        ("performance",  "API error rate",           "0-1",   "✅ Yes", "Derived from task_completion failures"),
        ("multi_agent",  "cross_agent_consistency",  "0-1",   "✅ Yes", "Token overlap between agent disease names"),
        ("multi_agent",  "contradiction_count",      "count", "✅ Yes", "Contradictions detected by Safety Agent"),
    ]
    df = pd.DataFrame(rows, columns=["Category", "Metric Name", "Unit", "Available", "Description"])
    st.dataframe(df, use_container_width=True, hide_index=True)
