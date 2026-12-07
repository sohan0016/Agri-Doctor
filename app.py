"""
Agri Doctor — Main Streamlit Application Entry Point.

Run with: streamlit run app.py

Navigation:
  🏠 Home        — Upload image and get diagnosis
  📊 Dashboard   — LLM and agent performance metrics
  📖 About       — Project information
"""

from __future__ import annotations

import streamlit as st

# ── Page config must be first Streamlit call ────────────────────────────────
st.set_page_config(
    page_title="Agri Doctor — Crop Disease AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "Agri Doctor v1.0 — IBM Bob Hackathon",
    },
)

# ── Imports ──────────────────────────────────────────────────────────────────
from config import AppConfig, get_config, reset_config_cache
from database.db_manager import DatabaseManager
from evaluation.metrics import compute_and_store_metrics
from evaluation.dashboard import render_evaluation_dashboard
from ui.components import (
    render_advisory_card,
    render_diagnosis_card,
    render_disclaimer_banner,
    render_eval_mini_metrics,
    render_human_review_alert,
    render_mock_mode_banner,
    render_research_card,
    render_safety_card,
)
from ui.agent_activity import render_agent_activity_tab
from ui.guardrails_dashboard import render_guardrails_dashboard
from ui.report_exporter import generate_filename, generate_pdf_report, generate_txt_report
from ui.sidebar import render_sidebar
from utils.image_utils import validate_image, prepare_image
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Session state initialisation ─────────────────────────────────────────────

def _init_session_state() -> None:
    defaults = {
        "final_report": None,
        "last_image_bytes": None,
        "last_image_name": None,
        "diagnosis_running": False,
        "db_manager": None,
        "guardrail_engine_summary": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _get_db() -> DatabaseManager:
    if st.session_state["db_manager"] is None:
        config = get_config()
        st.session_state["db_manager"] = DatabaseManager(config.db_path)
    return st.session_state["db_manager"]


def _build_llm_client(sidebar_cfg: dict):
    """Build an LLMClient from the sidebar's runtime configuration."""
    from utils.llm_client import LLMClient, WatsonxProvider, GeminiProvider, GroqProvider, MockProvider

    provider = sidebar_cfg["provider"]

    if provider == "mock":
        return LLMClient(provider=MockProvider())

    if provider == "watsonx":
        if sidebar_cfg["watsonx_api_key"] and sidebar_cfg["watsonx_project_id"]:
            return LLMClient(
                provider=WatsonxProvider(
                    api_key=sidebar_cfg["watsonx_api_key"],
                    project_id=sidebar_cfg["watsonx_project_id"],
                    url=sidebar_cfg["watsonx_url"],
                    text_model_id=sidebar_cfg["watsonx_model_id"],
                    vision_model_id=sidebar_cfg["watsonx_vision_model"],
                )
            )
        # Fallback to env-configured client
        config = get_config()
        return LLMClient.from_config(config)

    if provider == "gemini":
        if sidebar_cfg["gemini_api_key"]:
            return LLMClient(provider=GeminiProvider(
                api_key=sidebar_cfg["gemini_api_key"],
                model_id=get_config().gemini_model_id,
            ))

    if provider == "groq":
        if sidebar_cfg["groq_api_key"]:
            from utils.llm_client import GroqProvider
            return LLMClient(provider=GroqProvider(
                api_key=sidebar_cfg["groq_api_key"],
                model_id=get_config().groq_model_id,
            ))

    # Default: build from env config
    config = get_config()
    return LLMClient.from_config(config)


# ── Page renderers ────────────────────────────────────────────────────────────

def render_home_page(sidebar_cfg: dict) -> None:
    """Main diagnosis page."""

    # Disclaimer
    render_disclaimer_banner()

    if sidebar_cfg["provider"] == "mock" or not sidebar_cfg["api_key_configured"]:
        if sidebar_cfg["provider"] == "mock":
            render_mock_mode_banner()

    st.title("🌿 Agri Doctor — Crop Disease Diagnosis")
    st.markdown(
        "Upload a clear photograph of your affected crop and receive an AI-powered "
        "diagnosis with treatment recommendations."
    )

    # ── Crop Details Form ────────────────────────────────────────────
    with st.expander("📋 Crop Details (Optional — improves accuracy)", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            crop_type = st.text_input(
                "Crop Type",
                placeholder="e.g. Tomato, Maize, Wheat",
                key="crop_type",
            )
            growth_stage = st.selectbox(
                "Growth Stage",
                ["Not specified", "Seedling", "Vegetative", "Flowering", "Fruiting", "Mature", "Post-harvest"],
                key="growth_stage",
            )
        with col2:
            location = st.text_input(
                "Location / Region",
                placeholder="e.g. Nairobi, Kenya",
                key="location",
            )
            symptoms_desc = st.text_area(
                "Describe Symptoms",
                placeholder="e.g. Yellow leaves with brown spots appearing 3 days ago...",
                key="symptoms_desc",
                height=80,
            )

    # ── Image Upload ─────────────────────────────────────────────────
    st.subheader("📸 Upload Crop Image")
    uploaded_file = st.file_uploader(
        "Choose a crop image (JPG or PNG, max 10 MB)",
        type=["jpg", "jpeg", "png"],
        key="image_uploader",
        help="Upload a clear, well-lit photograph of the affected plant part.",
    )

    if uploaded_file is not None:
        image_bytes = uploaded_file.read()

        # Validate image
        val_result = validate_image(image_bytes)
        if not val_result.valid:
            st.error(f"❌ {val_result.error_message}")
            return

        st.session_state["last_image_bytes"] = image_bytes
        st.session_state["last_image_name"] = uploaded_file.name

        # Display uploaded image
        col_img, col_info = st.columns([1, 1])
        with col_img:
            st.image(image_bytes, caption=f"📷 {uploaded_file.name}", use_column_width=True)
        with col_info:
            st.markdown("**Image Details:**")
            st.markdown(f"• **Format:** {val_result.format}")
            st.markdown(f"• **Dimensions:** {val_result.width} × {val_result.height} px")
            st.markdown(f"• **Size:** {val_result.size_bytes / 1024:.1f} KB")
            st.markdown(f"• **SHA256:** `{val_result.sha256_hash[:16]}...`")
            st.success("✅ Image validated successfully")

        # ── Diagnose Button ──────────────────────────────────────────
        st.divider()

        if not sidebar_cfg["api_key_configured"] and sidebar_cfg["provider"] != "mock":
            st.warning(
                "⚠️ Please enter your API credentials in the sidebar before diagnosing.",
                icon="🔑",
            )
            return

        col_btn, col_note = st.columns([1, 2])
        with col_btn:
            diagnose_clicked = st.button(
                "🔍 Diagnose Crop",
                type="primary",
                use_container_width=True,
                disabled=st.session_state["diagnosis_running"],
            )
        with col_note:
            st.caption(
                "Analysis runs five AI agents sequentially and in parallel. "
                "This may take 15–60 seconds depending on your connection."
            )

        if diagnose_clicked:
            _run_pipeline(
                image_bytes=image_bytes,
                image_hash=val_result.sha256_hash,
                image_mime=f"image/{val_result.format.lower()}",
                image_size_bytes=val_result.size_bytes,
                sidebar_cfg=sidebar_cfg,
                crop_type=crop_type or None,
                location=location or None,
                growth_stage=growth_stage if growth_stage != "Not specified" else None,
                symptoms_desc=symptoms_desc or None,
            )

    # ── Display Results ───────────────────────────────────────────────
    if st.session_state["final_report"] is not None:
        _render_results(st.session_state["final_report"])


def _run_pipeline(
    image_bytes: bytes,
    image_hash: str,
    image_mime: str,
    image_size_bytes: int,
    sidebar_cfg: dict,
    crop_type=None,
    location=None,
    growth_stage=None,
    symptoms_desc=None,
) -> None:
    """Run the supervisor pipeline with a progress bar."""
    from agents.supervisor_agent import SupervisorAgent

    st.session_state["diagnosis_running"] = True
    st.session_state["final_report"] = None

    progress_bar = st.progress(0, text="🚀 Starting Agri Doctor pipeline...")
    status_text = st.empty()

    def _progress_callback(step: int, total: int, message: str) -> None:
        pct = int((step / total) * 100)
        progress_bar.progress(pct, text=message)
        status_text.markdown(f"**{message}**")

    try:
        llm_client = _build_llm_client(sidebar_cfg)
        db = _get_db()
        supervisor = SupervisorAgent(llm_client=llm_client, db_manager=db)

        report = supervisor.run(
            image_bytes=image_bytes,
            image_mime=image_mime,
            image_hash=image_hash,
            image_size_bytes=image_size_bytes,
            user_query="Please diagnose the disease in this crop image.",
            crop_type=crop_type,
            location=location,
            growth_stage=growth_stage,
            symptoms_description=symptoms_desc,
            progress_callback=_progress_callback,
        )

        progress_bar.progress(100, text="✅ Analysis complete!")
        status_text.empty()
        st.session_state["final_report"] = report

        # Compute and store evaluation metrics
        try:
            db = _get_db()
            guardrail_summary = db.get_guardrail_summary()
            compute_and_store_metrics(report, db, guardrail_summary)
        except Exception as exc:
            logger.warning("Evaluation metrics computation failed: %s", exc)

    except Exception as exc:
        logger.error("Pipeline error: %s", type(exc).__name__)
        progress_bar.empty()
        status_text.empty()
        st.error(
            f"❌ An error occurred during analysis: {type(exc).__name__}. "
            "Please check your API credentials and try again.",
            icon="❌",
        )
    finally:
        st.session_state["diagnosis_running"] = False


def _render_results(report) -> None:
    """Render tabbed results from a FinalReport."""
    st.divider()

    if report.human_review_required:
        render_human_review_alert(report.human_review_reasons)

    if not report.success:
        st.error(
            f"⚠️ {report.error_message or 'Analysis could not be completed.'}",
            icon="⚠️",
        )
        if report.execution_trace:
            with st.expander("🤖 Agent Activity — Partial Trace"):
                render_agent_activity_tab(report.execution_trace)
        elif report.agent_results:
            with st.expander("🔍 Partial Agent Outputs"):
                for name, result in report.agent_results.items():
                    st.markdown(f"**{name}:** {'✅' if result.success else '❌'}")
        return

    # Check if mock mode
    eval_meta = report.evaluation_metadata or {}
    if eval_meta.get("is_mock"):
        render_mock_mode_banner()

    tabs = st.tabs([
        "🔬 Diagnosis",
        "📋 Advisory",
        "🔭 Research",
        "🛡️ Safety",
        "🤖 Agent Activity",
        "🛡️ Guardrails",
        "📄 Full Report",
    ])

    with tabs[0]:
        st.subheader("🔬 Crop Disease Diagnosis")
        st.caption("Analysis by Pathologist Agent (Vision AI)")
        render_diagnosis_card(report.diagnosis or {})

    with tabs[1]:
        st.subheader("📋 Farmer Advisory")
        st.caption("Generated by Extension Officer Agent")
        render_advisory_card(report.advisory or {})

    with tabs[2]:
        st.subheader("🔭 Scientific Research Background")
        st.caption("Provided by Agricultural Research Agent")
        render_research_card(report.research or {})

    with tabs[3]:
        st.subheader("🛡️ Safety and Quality Assessment")
        st.caption("Reviewed by Safety and QA Agent")
        render_safety_card(report.safety or {})

    with tabs[4]:
        render_agent_activity_tab(report.execution_trace or [])

    with tabs[5]:
        render_guardrails_dashboard(
            db_manager=_get_db(),
            current_session_flags=report.guardrail_flags or [],
            guardrail_engine_summary=st.session_state.get("guardrail_engine_summary"),
        )

    with tabs[6]:
        st.subheader("📄 Full Report")
        st.caption(f"Session ID: `{report.session_id}`")

        if report.downloadable_text:
            st.text_area(
                "Complete Report Text",
                value=report.downloadable_text,
                height=400,
                key="full_report_text",
            )

            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button(
                    label="📥 Download Report (.txt)",
                    data=generate_txt_report(report.downloadable_text),
                    file_name=generate_filename(report.session_id, "txt"),
                    mime="text/plain",
                )
            with col_dl2:
                pdf_bytes = generate_pdf_report(report.downloadable_text)
                if pdf_bytes:
                    st.download_button(
                        label="📥 Download Report (.pdf)",
                        data=pdf_bytes,
                        file_name=generate_filename(report.session_id, "pdf"),
                        mime="application/pdf",
                    )
                else:
                    st.caption("PDF download requires fpdf2 package.")

    # ── Mini performance metrics ────────────────────────────────────
    st.divider()
    st.caption("⚡ Pipeline Performance")
    render_eval_mini_metrics(eval_meta)


def render_dashboard_page() -> None:
    """LLM and Agent Performance Dashboard — combines evaluation metrics + legacy agent stats."""
    render_disclaimer_banner()
    db = _get_db()
    # Full evaluation dashboard (6 metric categories)
    render_evaluation_dashboard(db_manager=db)

    st.divider()
    st.markdown("### 🗂️ Session & Agent Summary (Legacy View)")

    try:
        import pandas as pd
        import plotly.graph_objects as go
    except Exception:
        st.error("Dashboard requires pandas and plotly. Run: pip install pandas plotly")
        return

    # ── Session Summary ──────────────────────────────────────────────
    st.subheader("🗂️ Session Summary")
    status_counts = db.get_session_count_by_status()
    if not status_counts:
        st.info("No sessions recorded yet. Run a diagnosis first.")
        return

    total = sum(status_counts.values())
    completed = status_counts.get("completed", 0)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Sessions", total)
    col2.metric("Completed", completed)
    col3.metric("Task Completion Rate", f"{(completed / total * 100):.0f}%" if total else "0%")
    col4.metric("Failed / Unclear", total - completed)

    # ── Agent Performance ────────────────────────────────────────────
    st.subheader("🤖 Agent Performance")
    agent_perf = db.get_agent_performance_summary()
    if agent_perf:
        df_agents = pd.DataFrame(agent_perf)

        col_a, col_b = st.columns(2)
        with col_a:
            if "avg_latency_ms" in df_agents.columns:
                fig_lat = go.Figure(go.Bar(
                    x=df_agents["agent_name"],
                    y=df_agents["avg_latency_ms"].fillna(0),
                    marker_color=["#2E7D32", "#388E3C", "#43A047", "#4CAF50", "#66BB6A"],
                    text=df_agents["avg_latency_ms"].fillna(0).round(0).astype(int),
                    textposition="outside",
                ))
                fig_lat.update_layout(
                    title="Average Latency per Agent (ms)",
                    xaxis_title="Agent",
                    yaxis_title="Latency (ms)",
                    plot_bgcolor="white",
                    height=300,
                )
                st.plotly_chart(fig_lat, use_container_width=True)

        with col_b:
            if "successful_calls" in df_agents.columns and "total_calls" in df_agents.columns:
                df_agents["success_rate"] = (
                    df_agents["successful_calls"] / df_agents["total_calls"].replace(0, 1) * 100
                ).round(1)
                fig_sr = go.Figure(go.Bar(
                    x=df_agents["agent_name"],
                    y=df_agents["success_rate"],
                    marker_color=["#1565C0", "#1976D2", "#1E88E5", "#2196F3", "#42A5F5"],
                    text=df_agents["success_rate"].apply(lambda x: f"{x:.0f}%"),
                    textposition="outside",
                ))
                fig_sr.update_layout(
                    title="Success Rate per Agent (%)",
                    xaxis_title="Agent",
                    yaxis_title="Success Rate (%)",
                    yaxis_range=[0, 110],
                    plot_bgcolor="white",
                    height=300,
                )
                st.plotly_chart(fig_sr, use_container_width=True)

    # ── Token Usage ──────────────────────────────────────────────────
    st.subheader("🔢 Token Usage")
    metrics_data = db.get_metrics_by_category("performance")
    if metrics_data:
        df_metrics = pd.DataFrame(metrics_data)
        df_tokens = df_metrics[df_metrics["metric_name"].isin(["tokens_in", "tokens_out"])]
        if not df_tokens.empty:
            pivot = df_tokens.groupby(["agent_name", "metric_name"])["metric_value"].mean().unstack(fill_value=0)
            if not pivot.empty:
                fig_tok = go.Figure()
                if "tokens_in" in pivot.columns:
                    fig_tok.add_trace(go.Bar(
                        name="Avg Tokens In",
                        x=pivot.index,
                        y=pivot["tokens_in"],
                        marker_color="#FF8F00",
                    ))
                if "tokens_out" in pivot.columns:
                    fig_tok.add_trace(go.Bar(
                        name="Avg Tokens Out",
                        x=pivot.index,
                        y=pivot["tokens_out"],
                        marker_color="#F57F17",
                    ))
                fig_tok.update_layout(
                    title="Average Token Usage per Agent",
                    barmode="group",
                    plot_bgcolor="white",
                    height=300,
                )
                st.plotly_chart(fig_tok, use_container_width=True)

    # ── Guardrail Summary ────────────────────────────────────────────
    st.subheader("🛡️ Guardrail Activity")
    guard_summary = db.get_guardrail_summary()
    if guard_summary:
        categories = list(guard_summary.keys())
        totals = [guard_summary[c].get("total", 0) for c in categories]
        violations = [guard_summary[c].get("violations", 0) for c in categories]

        fig_guard = go.Figure()
        fig_guard.add_trace(go.Bar(name="Total Checks", x=categories, y=totals, marker_color="#26A69A"))
        fig_guard.add_trace(go.Bar(name="Violations", x=categories, y=violations, marker_color="#EF5350"))
        fig_guard.update_layout(
            title="Guardrail Checks vs Violations by Category",
            barmode="group",
            plot_bgcolor="white",
            height=350,
        )
        st.plotly_chart(fig_guard, use_container_width=True)
    else:
        st.info("No guardrail events recorded yet.")

    # ── Recent Sessions ──────────────────────────────────────────────
    st.subheader("📋 Recent Sessions")
    recent = db.get_recent_sessions(limit=10)
    if recent:
        df_sessions = pd.DataFrame(recent)[
            ["session_id", "created_at", "status", "llm_provider", "text_model"]
        ]
        df_sessions["session_id"] = df_sessions["session_id"].str[:8] + "..."
        st.dataframe(df_sessions, use_container_width=True, hide_index=True)


def render_about_page() -> None:
    st.title("📖 About Agri Doctor")
    render_disclaimer_banner()

    st.markdown("""
## 🌿 What is Agri Doctor?

**Agri Doctor** is an Agentic AI application that helps farmers diagnose crop diseases 
from photographs and receive actionable, safe treatment advice.

### 🤖 Five-Agent Architecture

| Agent | Role | Model |
|---|---|---|
| 🔬 **Pathologist Agent** | Visual crop disease diagnosis from image | Vision LLM |
| 📋 **Extension Officer Agent** | Farmer-friendly treatment advisory | Granite 4 H Small |
| 🔭 **Research Agent** | Scientific context and pathogen biology | Granite 4 H Small |
| 🛡️ **Safety Agent** | Safety compliance and quality review | Granite 4 H Small |
| 🎯 **Supervisor Agent** | Pipeline orchestration and report synthesis | Orchestrator |

### 🛡️ Nine Guardrail Categories
1. Input Guardrails — injection detection, PII masking, format validation
2. Output Guardrails — hallucination flagging, format validation, toxicity filtering
3. Tool Execution Guardrails — permission whitelist, API authorization
4. Data Guardrails — image not stored, PII masked, session isolation
5. Security Guardrails — jailbreak detection, SQL injection prevention
6. Operational Guardrails — timeouts, token limits, rate limiting
7. Human-in-the-Loop — advisory banners for high-risk/low-confidence cases
8. Multi-Agent Guardrails — loop prevention, cross-agent consistency
9. Ethical Guardrails — mandatory disclaimer, audit trail, bias detection

### 💻 Technology Stack
- **Python 3.11** + **Streamlit 1.35+**
- **IBM watsonx.ai** (primary LLM provider)
- **IBM Granite 4 H Small** (text generation)
- **Mistral Small 3.1** (vision/image analysis)
- **SQLite** (session and metrics persistence)
- **Plotly** (performance dashboard)
- **Pydantic v2** (data validation)

### ⚠️ Important Limitations
- This tool provides **preliminary AI-generated assessments only**.
- It is **not a substitute** for a certified plant pathologist or laboratory diagnosis.
- Chemical treatment recommendations require verification with a certified agronomist.
- Always follow local agricultural regulations and product labels.

---
*Built for the Inter-Institute IBM Bob Hackathon with IBM SkillsBuild*  
*IBM Agri Doctor v1.0*
""")


# ── Main app ──────────────────────────────────────────────────────────────────

def main() -> None:
    _init_session_state()

    # Render sidebar and get runtime config
    sidebar_cfg = render_sidebar()

    # Navigation
    page = st.selectbox(
        "Navigate",
        options=["🏠 Home — Diagnose Crop", "📊 Performance Dashboard", "🛡️ Guardrails", "📖 About"],
        label_visibility="collapsed",
        key="nav_select",
    )

    if page == "🏠 Home — Diagnose Crop":
        render_home_page(sidebar_cfg)
    elif page == "📊 Performance Dashboard":
        render_dashboard_page()
    elif page == "🛡️ Guardrails":
        render_disclaimer_banner()
        render_guardrails_dashboard(db_manager=_get_db())
    elif page == "📖 About":
        render_about_page()


if __name__ == "__main__":
    main()
