"""
app.py — Mission Control Design Upgrade

DESIGN RATIONALE (read this before applying):
This redesign moves away from generic "dark theme + glass cards" toward a
mission-control / instrument-panel aesthetic — grounded in how real aerospace
tracking systems (NASA JPL ops rooms, SpaceX launch control) actually present
data, rather than a templated SaaS-dashboard look.

Five concrete design decisions, each justified by the subject matter:

1. TYPOGRAPHY — three deliberate typefaces, not Streamlit defaults:
   - Space Grotesk (headings) — geometric, technical, literally space-named
   - Inter (body/labels) — clean, highly legible at small sizes
   - JetBrains Mono (ALL numbers/data) — every metric, percentage, and
     coordinate reads as a telemetry readout, not a marketing stat

2. TELEMETRY STRIP — a thin HUD-style bar above the main title showing
   system status, last sync time, and live satellite count in monospace,
   letter-spaced caps — exactly how a real ops console signals "this is live."

3. HUD CORNER-BRACKET CARDS — replacing soft rounded glass cards with
   sharp corner brackets (like a camera viewfinder / targeting reticle),
   reinforcing "instrument" over "app."

4. STAGE-NUMBERED SECTIONS — section eyebrows reference your actual
   six-stage methodology (STAGE 01 DATA COLLECTION, STAGE 03 OTDM, etc.)
   — this is a REAL sequence from your submitted Methodology document,
   not a decorative numbering scheme.

5. STATUS COLOR SYSTEM — green/amber/red used consistently and only for
   actual risk/status meaning (matching real telemetry conventions),
   never as decoration.

HOW TO APPLY: Replace your existing <style> block (the st.markdown CSS
section) with CSS_BLOCK below, and replace your header + KPI card section
with the HEADER_HTML and the new metric_card() function.
"""

CSS_BLOCK = """
<style>

@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-base: #07090d;
    --bg-mid: #0a1220;
    --bg-deep: #0a1428;
    --surface: rgba(17, 24, 39, 0.55);
    --border-soft: rgba(96, 165, 250, 0.16);
    --border-strong: rgba(96, 165, 250, 0.4);
    --accent: #5B9DFF;
    --accent-bright: #8AB8FF;
    --text-primary: #eef2f7;
    --text-muted: #8b94a3;
    --status-ok: #34d399;
    --status-warn: #fbbf24;
    --status-critical: #f87171;
}

* {
    font-family: 'Inter', sans-serif;
}

[data-testid="stAppViewContainer"] {
    background: linear-gradient(160deg, var(--bg-base) 0%, var(--bg-mid) 55%, var(--bg-deep) 100%);
}

[data-testid="stSidebar"] {
    background: rgba(7, 9, 13, 0.97);
    border-right: 1px solid var(--border-soft);
}

[data-testid="stSidebar"] h1 {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 15px !important;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--text-primary) !important;
    border-left: 2px solid var(--accent);
    padding-left: 10px !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: var(--text-muted);
    font-size: 12px;
}

/* ── Telemetry strip — the signature element ── */
.telemetry-strip {
    display: flex;
    align-items: center;
    gap: 22px;
    padding: 8px 16px;
    margin-bottom: 18px;
    background: rgba(91, 157, 255, 0.05);
    border: 1px solid var(--border-soft);
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.06em;
    color: var(--text-muted);
}

.telemetry-strip .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--status-ok);
    box-shadow: 0 0 6px var(--status-ok);
    display: inline-block;
    margin-right: 6px;
}

.telemetry-strip .label {
    color: var(--accent-bright);
    font-weight: 600;
}

.telemetry-strip .divider {
    color: var(--border-strong);
}

/* ── Main title — Space Grotesk, tighter tracking ── */
.main-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 38px;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.02em;
    line-height: 1.1;
}

.subtitle {
    font-family: 'Inter', sans-serif;
    color: var(--text-muted);
    font-size: 14px;
    margin-top: 6px;
    letter-spacing: 0.01em;
}

/* ── Stage eyebrow — references real methodology stage numbers ── */
.stage-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.12em;
    color: var(--accent);
    text-transform: uppercase;
    margin-bottom: 4px;
}

/* ── HUD corner-bracket card — replaces soft glass card ── */
.hud-card {
    position: relative;
    background: var(--surface);
    border: 1px solid var(--border-soft);
    border-radius: 2px;
    padding: 18px 20px;
    text-align: left;
}

.hud-card::before, .hud-card::after {
    content: '';
    position: absolute;
    width: 12px;
    height: 12px;
    border-color: var(--accent);
    opacity: 0.7;
}

.hud-card::before {
    top: -1px;
    left: -1px;
    border-top: 2px solid var(--accent);
    border-left: 2px solid var(--accent);
}

.hud-card::after {
    bottom: -1px;
    right: -1px;
    border-bottom: 2px solid var(--accent);
    border-right: 2px solid var(--accent);
}

.hud-card-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 8px;
}

.hud-card-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 30px;
    font-weight: 600;
    color: var(--accent-bright);
    line-height: 1;
}

.hud-card-value.ok       { color: var(--status-ok); }
.hud-card-value.warn     { color: var(--status-warn); }
.hud-card-value.critical { color: var(--status-critical); }

/* ── Section headers ── */
h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    border-left: 2px solid var(--accent);
    padding-left: 10px !important;
}

hr {
    border-color: var(--border-soft) !important;
    margin: 14px 0 !important;
}

/* ── Plotly chart wrapper ── */
[data-testid="stPlotlyChart"] {
    background: rgba(10, 14, 22, 0.5);
    border: 1px solid var(--border-soft);
    border-radius: 4px;
    padding: 8px;
}

/* ── Dataframe — mono numbers, refined header ── */
[data-testid="stDataFrame"] thead th {
    background: rgba(91, 157, 255, 0.12) !important;
    color: var(--accent-bright) !important;
    border-bottom: 1px solid var(--border-strong) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 11px !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border-soft) !important;
    border-radius: 4px !important;
}

[data-testid="stDataFrame"] td {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12.5px !important;
}

/* ── Select / text input ── */
[data-testid="stSelectbox"] > div > div,
[data-testid="stTextInput"] > div > div > input {
    background: rgba(10, 14, 22, 0.9) !important;
    border: 1px solid var(--border-soft) !important;
    border-radius: 3px !important;
    color: var(--text-primary) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 13px !important;
}

[data-testid="stTextInput"] > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(91, 157, 255, 0.12) !important;
}

.block-container {
    padding-bottom: 3rem;
    padding-top: 1.5rem;
}

</style>
"""

# ── Header + telemetry strip HTML ──────────────────────────────────────────
def telemetry_strip(satellite_count, last_sync="LIVE"):
    return f"""
    <div class="telemetry-strip">
        <span><span class="dot"></span><span class="label">OPERATIONAL</span></span>
        <span class="divider">|</span>
        <span>SYNC: {last_sync}</span>
        <span class="divider">|</span>
        <span>TRACKING: <span class="label">{satellite_count:,}</span> OBJECTS</span>
        <span class="divider">|</span>
        <span>SOURCE: CELESTRAK GP</span>
    </div>
    """

HEADER_HTML = """
<div class='main-title'>Orbital Traffic Intelligence Platform</div>
<div class='subtitle'>AI-Based Orbital Traffic Monitoring, Congestion Analysis &amp; Collision Risk Research</div>
"""

# ── HUD-style metric card (replaces the old .metric-card) ──────────────────
def hud_card(label, value, status="default"):
    """
    status: "default" | "ok" | "warn" | "critical"
    Use this instead of the old metric-card markdown block.
    """
    status_class = "" if status == "default" else status
    return f"""
    <div class="hud-card">
        <div class="hud-card-label">{label}</div>
        <div class="hud-card-value {status_class}">{value}</div>
    </div>
    """

# ── Stage-numbered section header (use your REAL methodology stage numbers) ─
def stage_header(stage_num, stage_name, title):
    """
    Example: stage_header(3, "ORBITAL TRAFFIC DENSITY", "📊 OTDM Heatmap")
    Renders an eyebrow tied to your actual Methodology document stage numbers —
    only use this where a real stage/sequence exists, not decoratively.
    """
    import streamlit as st
    st.markdown(
        f'<div class="stage-eyebrow">STAGE {stage_num:02d} — {stage_name}</div>',
        unsafe_allow_html=True
    )
    st.subheader(title)


# ═══════════════════════════════════════════════════════════════════════════
# EXAMPLE — how this wires into your existing app.py
# ═══════════════════════════════════════════════════════════════════════════
"""
import streamlit as st
from style_upgrade import CSS_BLOCK, telemetry_strip, HEADER_HTML, hud_card, stage_header

st.set_page_config(page_title="Orbital Traffic Intelligence", page_icon="\U0001f6f0\ufe0f", layout="wide")
st.markdown(CSS_BLOCK, unsafe_allow_html=True)

# ... your load_data(), filters, etc. stay exactly the same ...

st.markdown(telemetry_strip(satellite_count=total_sat), unsafe_allow_html=True)
st.markdown(HEADER_HTML, unsafe_allow_html=True)
st.markdown("---")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(hud_card("ACTIVE SATELLITES", f"{total_sat:,}"), unsafe_allow_html=True)
with c2:
    st.markdown(hud_card("MEAN INCLINATION", f"{mean_inc}\u00b0"), unsafe_allow_html=True)
with c3:
    # status driven by real meaning: flag as warn if congestion is high
    status = "warn" if top_cell and top_cell["otdm_pct"] > 15 else "default"
    st.markdown(hud_card("MOST CONGESTED CELL", peak_band, status=status), unsafe_allow_html=True)

st.write("")

# For your OTDM heatmap section, replace st.subheader(...) with:
stage_header(3, "ORBITAL TRAFFIC DENSITY ANALYSIS", "Orbital Traffic Density Metric (OTDM)")
# ... then your existing heatmap_fig code, unchanged ...
"""
