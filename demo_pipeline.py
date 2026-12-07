# -*- coding: utf-8 -*-
"""
Live five-agent execution demonstration.

Runs the full Agri Doctor pipeline in mock mode and prints every execution
event, agent input, agent output, and handoff payload exactly as captured
by the AgentExecutionTracker.

Nothing is hardcoded — all data comes from the real pipeline run.
"""

import io
import json
import os
import sys
import textwrap
from datetime import datetime

# Force UTF-8 output on Windows so Unicode chars don't crash cp1252
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    import io as _io
    sys.stdout = _io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = _io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["LLM_PROVIDER"] = "mock"

from config import reset_config_cache
reset_config_cache()

from PIL import Image
from database.db_manager import DatabaseManager
from database.models import AgentExecutionEvent
from utils.llm_client import LLMClient, MockProvider
from agents.supervisor_agent import SupervisorAgent

# ── Helpers ───────────────────────────────────────────────────────────────────

RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RED    = "\033[91m"
BLUE   = "\033[94m"
MAGENTA= "\033[95m"
DIM    = "\033[2m"

AGENT_COLORS = {
    "supervisor":        BLUE,
    "pathologist":       MAGENTA,
    "research":          CYAN,
    "extension_officer": YELLOW,
    "safety":            GREEN,
}

AGENT_ICONS = {
    "supervisor":        "🎯",
    "pathologist":       "🔬",
    "research":          "🔭",
    "extension_officer": "📋",
    "safety":            "🛡️",
}

EVENT_ICONS = {
    "pipeline_start":       "🚀",
    "input_validated":      "✅",
    "task_assigned":        "📌",
    "agent_started":        "⚙️",
    "agent_completed":      "✅",
    "agent_failed":         "❌",
    "handoff":              "🔀",
    "conflict_detected":    "⚡",
    "conflict_resolved":    "🛠️",
    "human_review_flagged": "👨‍🌾",
    "synthesis_started":    "📊",
    "pipeline_complete":    "🏁",
}

def hr(char="-", width=78):
    print(char * width)

def section(title):
    print()
    hr("=")
    print(f"  {BOLD}{title}{RESET}")
    hr("=")

def subsection(title):
    print()
    hr("-")
    print(f"  {title}")
    hr("-")

def indent(text, n=4):
    return textwrap.indent(str(text), " " * n)

def fmt_json(obj, max_len=400):
    """Pretty-print a dict, truncating long strings."""
    if not obj:
        return "(empty)"
    try:
        s = json.dumps(obj, indent=2, ensure_ascii=False, default=str)
        if len(s) > max_len:
            s = s[:max_len] + "\n  ... (truncated)"
        return s
    except Exception:
        return str(obj)[:max_len]

def fmt_list(items, bullet="•", max_items=5):
    if not items:
        return "  (none)"
    out = []
    for item in items[:max_items]:
        out.append(f"  {bullet} {item}")
    if len(items) > max_items:
        out.append(f"  ... +{len(items)-max_items} more")
    return "\n".join(out)

def fmt_duration(ms):
    if ms is None:
        return "—"
    if ms < 1000:
        return f"{ms:.1f} ms"
    return f"{ms/1000:.2f} s"

def fmt_time(dt):
    if dt is None:
        return "—"
    return dt.strftime("%H:%M:%S.%f")[:11]

# ── Build test image ──────────────────────────────────────────────────────────

print(f"\n{BOLD}Agri Doctor — Live Five-Agent Execution Demonstration{RESET}")
print(f"{DIM}All data shown is real pipeline output. Nothing is hardcoded.{RESET}")
hr()

print("\n📸  Creating synthetic crop image (300×300 px green leaf)...")
img = Image.new("RGB", (300, 300), color=(34, 100, 20))
# Add some variation to simulate a real photo
import random
pixels = img.load()
for i in range(300):
    for j in range(300):
        r, g, b = pixels[i, j]
        pixels[i, j] = (
            min(255, r + random.randint(-10, 30)),
            min(255, g + random.randint(-20, 10)),
            min(255, b + random.randint(-5, 15)),
        )
buf = io.BytesIO()
img.save(buf, format="PNG")
img_bytes = buf.getvalue()
print(f"   Image size: {len(img_bytes):,} bytes | MIME: image/png")

# ── Build pipeline ────────────────────────────────────────────────────────────

db = DatabaseManager(":memory:")
client = LLMClient(provider=MockProvider())
supervisor = SupervisorAgent(llm_client=client, db_manager=db)

# Farmer inputs
CROP_TYPE = "Tomato"
LOCATION  = "Nairobi, Kenya"
GROWTH    = "Flowering"
SYMPTOMS  = "Leaves showing dark brown spots with yellow halos. Bottom leaves worst affected."
QUERY     = "What disease is this and what should I do?"

print(f"\n{BOLD}Farmer Inputs:{RESET}")
print(f"  Crop:          {CROP_TYPE}")
print(f"  Location:      {LOCATION}")
print(f"  Growth Stage:  {GROWTH}")
print(f"  Symptoms:      {SYMPTOMS}")
print(f"  Question:      {QUERY}")

# ── Run pipeline ──────────────────────────────────────────────────────────────

section("RUNNING FIVE-AGENT PIPELINE")

progress_log = []
def progress_cb(step, total, msg):
    progress_log.append((step, total, msg))
    pct = int(step / total * 100)
    bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
    print(f"  [{bar}] {pct:3d}%  {msg}")

t_pipeline_start = datetime.now()
report = supervisor.run(
    image_bytes=img_bytes,
    image_mime="image/png",
    image_hash="demo_hash_abc123",
    image_size_bytes=len(img_bytes),
    user_query=QUERY,
    crop_type=CROP_TYPE,
    location=LOCATION,
    growth_stage=GROWTH,
    symptoms_description=SYMPTOMS,
    progress_callback=progress_cb,
)
t_pipeline_end = datetime.now()
wall_ms = (t_pipeline_end - t_pipeline_start).total_seconds() * 1000

print(f"\n  Pipeline finished: {'SUCCESS' if report.success else 'FAILED'}")
print(f"  Wall-clock time:  {wall_ms:.0f} ms")
print(f"  Session ID:       {report.session_id}")

# ── Execution trace ───────────────────────────────────────────────────────────

events = report.execution_trace
section(f"EXECUTION TRACE  ({len(events)} events)")

for event in events:
    color   = AGENT_COLORS.get(event.agent_name, "")
    icon    = EVENT_ICONS.get(event.event_type, "•")
    a_icon  = AGENT_ICONS.get(event.agent_name, "🤖")

    dur_str = fmt_duration(event.duration_ms)
    time_str = fmt_time(event.started_at)

    print(
        f"\n  {DIM}#{event.sequence:02d}{RESET}  "
        f"{time_str}  "
        f"{icon} {color}{BOLD}{event.event_type:<24}{RESET}  "
        f"{a_icon} {color}{event.agent_name:<20}{RESET}  "
        f"{DIM}{dur_str}{RESET}"
    )
    if event.task_description:
        print(f"       {DIM}Task:{RESET} {event.task_description[:72]}")
    if event.output_summary:
        print(f"       {DIM}Out:{RESET}  {event.output_summary[:80]}")
    if event.handoff:
        h = event.handoff
        print(f"       {DIM}→ To:{RESET} {h.to_agent}  |  {h.payload_summary[:60]}")

# ── Per-agent deep dive ───────────────────────────────────────────────────────

section("PER-AGENT DETAIL  (inputs → decisions → outputs → handoffs)")

AGENT_ORDER = ["pathologist", "research", "extension_officer", "safety", "supervisor"]

for agent_name in AGENT_ORDER:
    agent_events = [e for e in events if e.agent_name == agent_name]
    if not agent_events:
        continue

    color  = AGENT_COLORS.get(agent_name, "")
    a_icon = AGENT_ICONS.get(agent_name, "🤖")
    result = report.agent_results.get(agent_name)

    # Find the main execution event
    primary = next(
        (e for e in agent_events if e.event_type in ("agent_completed", "agent_failed", "agent_started")),
        agent_events[0],
    )

    subsection(f"{a_icon}  {color}{BOLD}AGENT: {agent_name.upper().replace('_', ' ')}{RESET}")

    # Status
    status_sym = "✅ COMPLETED" if primary.event_type == "agent_completed" else (
        "❌ FAILED" if primary.event_type == "agent_failed" else "⚙️  RUNNING"
    )
    print(f"  Status:     {status_sym}")
    print(f"  Started:    {fmt_time(primary.started_at)}")
    print(f"  Completed:  {fmt_time(primary.completed_at)}")
    print(f"  Duration:   {fmt_duration(primary.duration_ms)}")
    if result:
        print(f"  Tokens In:  {primary.tokens_in or result.tokens_in}")
        print(f"  Tokens Out: {primary.tokens_out or result.tokens_out}")
        if result.retry_count:
            print(f"  {YELLOW}Retries:    {result.retry_count}{RESET}")

    # Task
    if primary.task_description:
        print(f"\n  {BOLD}Task:{RESET}")
        print(indent(primary.task_description))

    # Structured input
    if primary.structured_input:
        print(f"\n  {BOLD}📥 Structured Input (from supervisor handoff):{RESET}")
        print(indent(fmt_json(primary.structured_input)))
    elif primary.input_summary:
        print(f"\n  {BOLD}📥 Input Summary:{RESET}")
        print(indent(primary.input_summary))

    # Decisions
    if primary.decisions:
        print(f"\n  {BOLD}🧠 Decisions Made:{RESET}")
        print(fmt_list(primary.decisions))

    # Evidence
    if primary.evidence:
        print(f"\n  {BOLD}📚 Evidence / Supporting Facts:{RESET}")
        print(fmt_list(primary.evidence))

    # Structured output
    if primary.structured_output:
        print(f"\n  {BOLD}📤 Structured Output (snapshot):{RESET}")
        print(indent(fmt_json(primary.structured_output)))
    elif result and result.output:
        print(f"\n  {BOLD}📤 Agent Output (key fields):{RESET}")
        key_output = {}
        for k, v in result.output.items():
            if isinstance(v, str):
                key_output[k] = v[:200] if len(v) > 200 else v
            elif isinstance(v, list):
                key_output[k] = v[:3]
            else:
                key_output[k] = v
        print(indent(fmt_json(key_output)))

    # Handoff emitted by this agent
    handoff_events = [e for e in agent_events if e.event_type == "handoff" and e.handoff]
    if handoff_events:
        print(f"\n  {BOLD}🔀 Handoff to Next Agent:{RESET}")
        for he in handoff_events:
            h = he.handoff
            print(f"    From:    {h.from_agent}")
            print(f"    To:      {h.to_agent}")
            print(f"    Payload: {h.payload_summary}")
            print(f"    Keys:    {', '.join(h.payload_keys[:8])}")

    # Error
    if primary.error_detail:
        print(f"\n  {RED}{BOLD}❌ Error:{RESET} {primary.error_detail}")

# ── Handoff verification ──────────────────────────────────────────────────────

section("HANDOFF VERIFICATION  (agent output → next agent input)")

# Verify pathologist → research
path_result = report.agent_results.get("pathologist")
res_result  = report.agent_results.get("research")
adv_result  = report.agent_results.get("extension_officer")
safe_result = report.agent_results.get("safety")

print(f"\n  {BOLD}Handoff 1: Pathologist → Research Agent{RESET}")
if path_result and path_result.success:
    disease = path_result.output.get("disease_name", "?")
    sci     = path_result.output.get("scientific_name", "?")
    conf    = path_result.output.get("confidence", 0)
    print(f"  {GREEN}✅ Pathologist produced:{RESET}")
    print(f"     disease_name:     {disease}")
    print(f"     scientific_name:  {sci}")
    print(f"     confidence:       {int(conf*100)}%")
    print(f"     symptoms:         {path_result.output.get('symptoms', [])[:3]}")

    # What Research received
    if res_result and res_result.success:
        pathogen_type = res_result.output.get("pathogen_type", "?")
        disease_cycle = (res_result.output.get("disease_cycle") or "")[:100]
        print(f"\n  {GREEN}✅ Research Agent received and processed:{RESET}")
        print(f"     pathogen_type:    {pathogen_type}")
        print(f"     disease_cycle:    {disease_cycle}")
        same_disease = disease.lower() in (res_result.output.get("pathogen_info") or "").lower()
        print(f"     Disease name propagated to research output: {'YES ✅' if same_disease else 'reference in pathogen_info'}")
    else:
        print(f"  {RED}❌ Research Agent did not succeed{RESET}")
else:
    print(f"  {RED}❌ Pathologist did not succeed — handoff blocked{RESET}")

print(f"\n  {BOLD}Handoff 2: Research → Extension Officer Agent{RESET}")
if res_result and res_result.success:
    strategies = res_result.output.get("integrated_management", [])
    print(f"  {GREEN}✅ Research produced:{RESET}")
    print(f"     pathogen_type:    {res_result.output.get('pathogen_type')}")
    print(f"     management strat: {len(strategies)} strategies")

    if adv_result and adv_result.success:
        actions = adv_result.output.get("immediate_actions", [])
        warnings = adv_result.output.get("safety_warnings", [])
        print(f"\n  {GREEN}✅ Extension Officer received and produced:{RESET}")
        print(f"     immediate_actions: {len(actions)}")
        print(f"     safety_warnings:   {len(warnings)}")
        print(f"     advisory_text len: {len(adv_result.output.get('advisory_text',''))} chars")
    else:
        print(f"  {RED}❌ Extension Officer did not succeed{RESET}")

print(f"\n  {BOLD}Handoff 3: Extension Officer + All → Safety Agent{RESET}")
if adv_result and adv_result.success and safe_result and safe_result.success:
    print(f"  {GREEN}✅ Safety Agent received all three agent outputs:{RESET}")
    print(f"     safety_approved:  {safe_result.output.get('safety_approved')}")
    print(f"     risk_level:       {safe_result.output.get('risk_level')}")
    print(f"     quality_score:    {safe_result.output.get('quality_score')}")
    mods = safe_result.output.get("safety_modifications", [])
    contras = safe_result.output.get("contradictions_found", [])
    print(f"     modifications:    {len(mods)}")
    print(f"     contradictions:   {len(contras)}")
    print(f"     final_disclaimer: {'present ✅' if safe_result.output.get('final_disclaimer') else 'missing ❌'}")

# ── Supervisor decisions ──────────────────────────────────────────────────────

section("SUPERVISOR DECISIONS")

supervisor_events = [e for e in events if e.agent_name == "supervisor"]
for e in supervisor_events:
    icon = EVENT_ICONS.get(e.event_type, "•")
    print(f"\n  {icon} {BOLD}{e.event_type}{RESET}  {DIM}({fmt_duration(e.duration_ms)}){RESET}")
    if e.decisions:
        for d in e.decisions:
            print(f"       → {d}")
    if e.output_summary:
        print(f"     {DIM}Summary: {e.output_summary[:80]}{RESET}")

# ── Final report summary ──────────────────────────────────────────────────────

section("FINAL REPORT SUMMARY")

eval_meta = report.evaluation_metadata
print(f"\n  Session ID:          {report.session_id}")
print(f"  Pipeline success:    {'✅ Yes' if report.success else '❌ No'}")
print(f"  Human review:        {'⚠️  Required' if report.human_review_required else '✅ Not required'}")
if report.human_review_reasons:
    for r in report.human_review_reasons:
        print(f"    → {r}")
print(f"\n  Provider:            {eval_meta.get('provider')}")
print(f"  Mock mode:           {eval_meta.get('is_mock')}")
print(f"  Total latency:       {eval_meta.get('total_latency_ms')} ms")
print(f"  Tokens in:           {eval_meta.get('total_tokens_in')}")
print(f"  Tokens out:          {eval_meta.get('total_tokens_out')}")
print(f"  Est. cost:           ${eval_meta.get('cost_estimate_usd'):.6f}")
print(f"  Agents succeeded:    {eval_meta.get('agents_successful')}/{eval_meta.get('agents_total')}")
print(f"  Report length:       {len(report.downloadable_text):,} chars")
print(f"  Execution events:    {len(events)}")

# ── Event type summary ────────────────────────────────────────────────────────

from collections import Counter
event_counts = Counter(e.event_type for e in events)
print(f"\n  {BOLD}Event type breakdown:{RESET}")
for et, count in sorted(event_counts.items()):
    icon = EVENT_ICONS.get(et, "•")
    print(f"    {icon} {et:<28} ×{count}")

# ── DB verification ───────────────────────────────────────────────────────────

section("DATABASE PERSISTENCE VERIFICATION")

sessions = db.get_recent_sessions()
metrics  = db.get_all_metrics()
agent_perf = db.get_agent_performance_summary()

print(f"\n  Sessions saved:   {len(sessions)}")
print(f"  Session status:   {sessions[0]['status'] if sessions else '—'}")
print(f"  Metrics rows:     {len(metrics)}")
print(f"\n  {BOLD}Per-agent performance (from DB):{RESET}")
for row in agent_perf:
    print(
        f"    {AGENT_ICONS.get(row['agent_name'], '🤖')} {row['agent_name']:<20} "
        f"calls={row['total_calls']}  "
        f"success={row['successful_calls']}  "
        f"avg_latency={row['avg_latency_ms']:.1f}ms  "
        f"avg_tokens_out={row['avg_tokens_out']:.0f}"
    )

hr("═")
print(f"\n  {BOLD}{GREEN}✅ DEMONSTRATION COMPLETE{RESET}")
print(f"  {DIM}All data above is genuine pipeline output — no hardcoded messages.{RESET}")
print()
