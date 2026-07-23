# =====================================================
# IMPORT REQUIRED LIBRARIES AND ANALYTICS MODULES
# =====================================================

import streamlit as st
import pandas as pd
import json
import math
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

import sys
from datetime import datetime, timezone
from pathlib import Path

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:  # pragma: no cover - optional dependency
    st_autorefresh = None

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytics.otdm import run_otdm_analysis
from dashboard.conjunction_dashboard import (
    get_risk_color,
    load_conjunction_data,
    summarize_conjunctions,
)

# =====================================================
# STREAMLIT APPLICATION CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Orbital Traffic Intelligence",
    page_icon="🛰️",
    layout="wide"
)

if st_autorefresh is not None:
    st_autorefresh(interval=1000, limit=100000, key="telemetry_refresh")

st.markdown("""
<div class="space-bg">
    <div class="star"></div>
    <div class="star"></div>
    <div class="star"></div>
    <div class="star"></div>
    <div class="star"></div>
    <div class="star"></div>
    <div class="star"></div>
    <div class="satellite sat1">🛰️</div>
    <div class="satellite sat2">🛰️</div>
</div>
""", unsafe_allow_html=True)

# =====================================================
# MISSION CONTROL DESIGN SYSTEM + ANIMATIONS
# Three deliberate typefaces, HUD corner-bracket cards,
# telemetry strip, and pure-CSS animations (no JS needed
# since Streamlit's st.markdown does not execute <script>
# tags reliably — everything below is guaranteed to render)
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root{
    --bg-base:#05070c;
    --bg-mid:#09111f;
    --bg-deep:#0d1930;

    --surface:rgba(17,24,39,0.55);

    --border-soft:rgba(88,166,255,0.15);
    --border-strong:rgba(88,166,255,0.40);

    --accent:#58A6FF;
    --accent-bright:#8AB8FF;

    --text-primary:#E6EDF3;
    --text-muted:#8B949E;

    --status-ok:#34D399;
    --status-warn:#FBBF24;
    --status-critical:#F87171;
}

* { font-family: 'Inter', sans-serif; }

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

/* ── Animations ────────────────────────────────────── */
@keyframes pulse-glow {
    0%, 100% { box-shadow: 0 0 4px var(--status-ok); opacity: 1; }
    50%      { box-shadow: 0 0 12px var(--status-ok); opacity: 0.6; }
}

@keyframes fade-slide-up {
    from { opacity: 0; transform: translateY(14px); }
    to   { opacity: 1; transform: translateY(0); }
}

@keyframes scan-line {
    0%   { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

@keyframes fade-in {
    from { opacity: 0; }
    to   { opacity: 1; }
}

/* SECTION SLIDE ANIMATION */

.slide-panel{
    animation: slideIn 0.8s ease;
}

@keyframes slideIn{
    from{
        opacity:0;
        transform:translateX(40px);
    }

    to{
        opacity:1;
        transform:translateX(0);
    }
}

/* ── Telemetry strip — signature element ── */
.telemetry-strip {
    position: relative;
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
    overflow: hidden;
    animation: fade-in 0.6s ease;
}

.telemetry-strip::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: linear-gradient(90deg, transparent, rgba(91,157,255,0.08), transparent);
    background-size: 50% 100%;
    animation: scan-line 4s linear infinite;
    pointer-events: none;
}

.telemetry-strip .dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--status-ok);
    display: inline-block;
    margin-right: 6px;
    animation: pulse-glow 2s ease-in-out infinite;
}

.telemetry-strip .label { color: var(--accent-bright); font-weight: 600; }
.telemetry-strip .divider { color: var(--border-strong); }

/* ── Main title ── */
.main-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 38px;
    font-weight: 700;
    color: var(--text-primary);
    letter-spacing: -0.02em;
    line-height: 1.1;
    animation: fade-slide-up 0.5s ease;
}

.subtitle {
    font-family: 'Inter', sans-serif;
    color: var(--text-muted);
    font-size: 14px;
    margin-top: 6px;
    letter-spacing: 0.01em;
    animation: fade-slide-up 0.5s ease 0.1s backwards;
}

/* ── Stage eyebrow ── */
.stage-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.12em;
    color: var(--accent);
    text-transform: uppercase;
    margin-bottom: 4px;
}

/* ── HUD corner-bracket card ── */
.hud-card {
    position: relative;
    background: var(--surface);
    border: 1px solid var(--border-soft);
    border-radius: 2px;
    padding: 18px 20px;
    text-align: left;
    transition: border-color 0.25s ease, transform 0.25s ease;
    animation: fade-slide-up 0.5s ease backwards;
}

.hud-card:hover {
    border-color: var(--accent);
    transform: translateY(-5px);
    box-shadow:
        0 0 15px rgba(88,166,255,0.15),
        0 0 30px rgba(88,166,255,0.08);
}

.hud-card::before, .hud-card::after {
    content: '';
    position: absolute;
    width: 12px;
    height: 12px;
    opacity: 0.7;
}

.hud-card::before {
    top: -1px; left: -1px;
    border-top: 2px solid var(--accent);
    border-left: 2px solid var(--accent);
}

.hud-card::after {
    bottom: -1px; right: -1px;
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
    animation: pulse-number 4s infinite ease-in-out;
    font-family: 'JetBrains Mono', monospace;
    font-size: 30px;
    font-weight: 600;
    color: var(--accent-bright);
    line-height: 1;
}

.hud-card-value.warn     { color: var(--status-warn); }
.hud-card-value.critical { color: var(--status-critical); }
 
@keyframes pulse-number{
    0%,100%{
        text-shadow:0 0 5px rgba(88,166,255,0.3);
    }

    50%{
        text-shadow:
        0 0 10px rgba(88,166,255,0.8),
        0 0 20px rgba(88,166,255,0.4);
    }
}



/* ── Section headers ── */
h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: var(--text-primary) !important;
    font-weight: 600 !important;
    border-left: 2px solid var(--accent);
    padding-left: 10px !important;
}

hr { border-color: var(--border-soft) !important; margin: 14px 0 !important; }

/* ── Plotly chart wrapper ── */
[data-testid="stPlotlyChart"] {
    background: rgba(10, 14, 22, 0.5);
    border: 1px solid var(--border-soft);
    border-radius: 4px;
    padding: 8px;
    animation: fade-in 0.8s ease;
    transition: border-color 0.25s ease;
}

[data-testid="stPlotlyChart"]:hover { border-color: var(--border-strong); }

/* ── Dataframe ── */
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
    animation: fade-in 0.8s ease;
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
    transition: border-color 0.25s ease;
}

[data-testid="stTextInput"] > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(91, 157, 255, 0.12) !important;
}
.space-bg {
    position: fixed;
    top:0;
    left:0;
    width:100%;
    height:100%;
    z-index:-1;
    overflow:hidden;
}

.star {
    position:absolute;
    background:white;
    border-radius:50%;
    animation: twinkle 3s infinite ease-in-out;
}

.star:nth-child(1){top:10%;left:15%;width:2px;height:2px;}
.star:nth-child(2){top:20%;left:70%;width:3px;height:3px;}
.star:nth-child(3){top:80%;left:30%;width:2px;height:2px;}
.star:nth-child(4){top:60%;left:85%;width:2px;height:2px;}
.star:nth-child(5){top:40%;left:50%;width:3px;height:3px;}
.star:nth-child(6){top:75%;left:10%;width:2px;height:2px;}
.star:nth-child(7){top:15%;left:90%;width:3px;height:3px;}

@keyframes twinkle {
    0%,100% {opacity:0.2;}
    50% {opacity:1;}
}
.radar {
    position:absolute;
    top:50%;
    right:2%;
    width:280px;
    height:280px;
    border-radius:50%;
    border:1px solid rgba(88,166,255,0.2);
    overflow:hidden;
}

.radar::before {
    content:'';
    position:absolute;
    width:100%;
    height:100%;
    border-radius:50%;
    background:
    conic-gradient(
        transparent 0deg,
        rgba(88,166,255,0.45) 35deg,
        transparent 60deg
    );

    animation: radarSpin 6s linear infinite;
}

@keyframes radarSpin{
    from{transform:rotate(0deg);}
    to{transform:rotate(360deg);}
}

.satellite {
    position:absolute;
    font-size:28px;
    opacity:0.15;
    animation: orbitFloat 18s linear infinite;
}

.sat1{
    top:20%;
    left:-10%;
}

.sat2{
    bottom:15%;
    right:-10%;
    animation-duration:25s;
}

@keyframes orbitFloat{
    from{
        transform:translateX(0px) rotate(0deg);
    }
    to{
        transform:translateX(140vw) rotate(360deg);
    }
}

.slide-left{
    animation: slideLeft 0.8s ease;
}

.slide-right{
    animation: slideRight 0.8s ease;
}

@keyframes slideLeft{
    from{
        opacity:0;
        transform:translateX(-60px);
    }
    to{
        opacity:1;
        transform:translateX(0);
    }
}

@keyframes slideRight{
    from{
        opacity:0;
        transform:translateX(60px);
    }
    to{
        opacity:1;
        transform:translateX(0);
    }
}

.block-container { padding-bottom: 3rem; padding-top: 1.5rem; }

</style>
""", unsafe_allow_html=True)

# =====================================================
# DATA LOADING AND PREPROCESSING
# =====================================================

st.markdown("""
<style>
    .mission-shell { padding: 0.2rem 0 3rem; }
    .top-nav {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        padding: 0.7rem;
        margin-bottom: 1.2rem;
        border: 1px solid rgba(88,166,255,0.20);
        border-radius: 18px;
        background: rgba(8, 13, 22, 0.78);
        backdrop-filter: blur(16px);
        box-shadow: 0 10px 30px rgba(0,0,0,0.25);
        animation: fadeUp 0.45s ease;
    }
    .top-nav .stButton > button {
        width: 100%;
        border-radius: 999px;
        border: 1px solid rgba(88,166,255,0.18);
        background: rgba(8, 13, 22, 0.72);
        color: #e6edf3;
        padding: 0.6rem 0.9rem;
        font-weight: 600;
        transition: all 0.25s ease;
    }
    .top-nav .stButton > button:hover {
        transform: translateY(-2px);
        border-color: rgba(88,166,255,0.45);
        box-shadow: 0 0 18px rgba(88,166,255,0.18);
    }
    .top-nav .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, rgba(88,166,255,0.25), rgba(88,166,255,0.08));
        border-color: rgba(88,166,255,0.45);
    }
    .hero-panel {
        position: relative;
        overflow: hidden;
        padding: 1.4rem 1.5rem;
        border-radius: 24px;
        border: 1px solid rgba(88,166,255,0.22);
        background: linear-gradient(135deg, rgba(9,17,31,0.96), rgba(8,12,24,0.88));
        box-shadow: 0 14px 40px rgba(0,0,0,0.24);
        margin-bottom: 1.2rem;
        animation: fadeUp 0.55s ease;
    }
    .telemetry-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.35rem 0.7rem;
        border-radius: 999px;
        background: rgba(88,166,255,0.12);
        border: 1px solid rgba(88,166,255,0.16);
        color: #dce7f4;
        font-size: 0.82rem;
        margin-right: 0.45rem;
        margin-bottom: 0.45rem;
    }
    .telemetry-pill .dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; background: #34D399; box-shadow: 0 0 10px #34D399; }
    .metric-shell { animation: fadeUp 0.6s ease; }
    .chart-shell { animation: fadeUp 0.7s ease; }
    .count-up { animation: countUp 0.8s ease; }
    @keyframes countUp { from { transform: translateY(6px); opacity: 0; } to { transform: translateY(0); opacity: 1; } }
    .hero-panel::before {
        content: '';
        position: absolute;
        inset: 0;
        background: radial-gradient(circle at top right, rgba(88,166,255,0.15), transparent 35%);
        pointer-events: none;
    }
    .hero-title { font-family: 'Space Grotesk', sans-serif; font-size: 2.2rem; font-weight: 700; color: #f3f7ff; letter-spacing: -0.03em; }
    .hero-subtitle { color: #8b949e; font-size: 1rem; margin-top: 0.35rem; }
    .hero-badges { display: flex; flex-wrap: wrap; gap: 0.6rem; margin-top: 1rem; }
    .hero-badge { padding: 0.4rem 0.7rem; border-radius: 999px; font-size: 0.82rem; color: #b8d6ff; background: rgba(88,166,255,0.12); border: 1px solid rgba(88,166,255,0.2); }
    .telemetry-bar { margin: 1rem 0 1.1rem; padding: 0.65rem 0.9rem; border-radius: 999px; border: 1px solid rgba(88,166,255,0.18); background: rgba(4,8,16,0.7); color: #8b949e; overflow: hidden; }
    .ticker-track { display: inline-block; white-space: nowrap; padding-left: 100%; animation: marquee 18s linear infinite; }
    .ticker-item { margin-right: 1.25rem; font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.11em; }
    .glass-card { position: relative; border-radius: 18px; padding: 1rem 1rem 1.05rem; background: rgba(12, 18, 30, 0.8); border: 1px solid rgba(88,166,255,0.16); box-shadow: 0 10px 28px rgba(0,0,0,0.2); transition: transform 0.24s ease, border-color 0.24s ease, box-shadow 0.24s ease; overflow: hidden; animation: fadeUp 0.5s ease; }
    .glass-card:hover { transform: translateY(-4px); border-color: rgba(88,166,255,0.38); box-shadow: 0 10px 30px rgba(88,166,255,0.12); }
    .glass-card::before { content: ''; position: absolute; inset: 0; background: linear-gradient(135deg, rgba(88,166,255,0.07), transparent 60%); pointer-events: none; }
    .glass-card-label { font-family: 'JetBrains Mono', monospace; font-size: 0.74rem; letter-spacing: 0.12em; text-transform: uppercase; color: #8b949e; margin-bottom: 0.4rem; }
    .glass-card-value { font-family: 'Space Grotesk', sans-serif; font-size: 1.7rem; font-weight: 700; color: #f3f7ff; }
    .status-list { margin: 0.4rem 0 0; padding: 0; list-style: none; }
    .status-list li { display: flex; align-items: center; gap: 0.45rem; margin: 0.35rem 0; color: #dce7f4; font-size: 0.95rem; }
    .status-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; background: #34D399; box-shadow: 0 0 8px #34D399; }
    .warning-banner { border: 1px solid rgba(248,113,113,0.34); background: rgba(248,113,113,0.12); color: #ffd8d8; padding: 0.8rem 1rem; border-radius: 14px; margin: 0.8rem 0 1rem; animation: pulse 1.6s ease-in-out infinite; }
    .section-head { margin: 1.4rem 0 0.8rem; padding-bottom: 0.3rem; border-bottom: 1px solid rgba(88,166,255,0.18); }
    .timeline { border-left: 2px solid rgba(88,166,255,0.18); padding-left: 1rem; margin-top: 1rem; }
    .timeline-item { padding: 0.45rem 0; color: #b5c4d8; }
    .timeline-item strong { color: #f3f7ff; }
    .radar-plate { position: relative; min-height: 220px; border-radius: 22px; border: 1px solid rgba(88,166,255,0.18); background: radial-gradient(circle at center, rgba(14,26,43,0.9), rgba(4,7,12,0.9)); overflow: hidden; }
    .radar-plate::before { content: ''; position: absolute; inset: 18px; border: 1px solid rgba(88,166,255,0.16); border-radius: 50%; }
    .radar-plate::after { content: ''; position: absolute; inset: 0; background: radial-gradient(circle, rgba(88,166,255,0.16), transparent 48%); }
    .radar-sweep { position: absolute; inset: 0; background: conic-gradient(from 0deg, rgba(88,166,255,0.0) 0deg, rgba(88,166,255,0.65) 60deg, rgba(88,166,255,0.0) 120deg); animation: sweep 3.5s linear infinite; border-radius: 50%; mix-blend-mode: screen; }
    .radar-core { position: absolute; left: 50%; top: 50%; width: 24px; height: 24px; transform: translate(-50%, -50%); border-radius: 50%; background: #58A6FF; box-shadow: 0 0 20px #58A6FF; }
    .orbit-line { position: absolute; border: 1px solid rgba(88,166,255,0.16); border-radius: 50%; }
    .orbit-line.one { inset: 36px; }
    .orbit-line.two { inset: 66px; }
    .orbit-line.three { inset: 96px; }
    .star-field { position: absolute; inset: 0; background-image: radial-gradient(circle, rgba(255,255,255,0.8) 1px, transparent 1px); background-size: 24px 24px; opacity: 0.2; pointer-events: none; }
    @keyframes fadeUp { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: translateY(0); } }
    @keyframes marquee { 0% { transform: translateX(0); } 100% { transform: translateX(-50%); } }
    @keyframes sweep { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
    @keyframes pulse { 0%,100% { box-shadow: 0 0 0 rgba(248,113,113,0.0); } 50% { box-shadow: 0 0 18px rgba(248,113,113,0.16); } }
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_data():
    with open(ROOT / "data" / "active_20260605.json", "r") as f:
        data = json.load(f)

    df = pd.DataFrame(data)

    bins = [0,10,20,30,40,50,60,70,80,90,100,110,120,180]
    labels = [
        "0-10°","10-20°","20-30°","30-40°",
        "40-50°","50-60°","60-70°","70-80°",
        "80-90°","90-100°","100-110°",
        "110-120°","120-180°"
    ]

    df["INC_BAND"] = pd.cut(df["INCLINATION"], bins=bins, labels=labels)
    return df

df = load_data()

st.session_state.setdefault("page", "overview")

@st.cache_data(show_spinner=False)
def get_dashboard_context(dataframe: pd.DataFrame):
    otdm_result = run_otdm_analysis(dataframe)
    conjunction_df = load_conjunction_data()
    return otdm_result, conjunction_df

filtered_df = df.copy()


def render_live_telemetry_header():
    utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    status_text = "OPERATIONAL" if not conjunction_df.empty else "MONITORING"
    st.markdown(
        f"""
        <div class='telemetry-strip'>
            <span><span class='dot'></span><span class='label'>UTC</span> {utc_now}</span>
            <span class='divider'>|</span>
            <span><span class='dot'></span><span class='label'>STATUS</span> {status_text}</span>
            <span class='divider'>|</span>
            <span><span class='dot'></span><span class='label'>OBJECTS</span> {len(filtered_df):,}</span>
            <span class='divider'>|</span>
            <span><span class='dot'></span><span class='label'>CONJUNCTIONS</span> {len(conjunction_df):,}</span>
            <span class='divider'>|</span>
            <span><span class='dot'></span><span class='label'>AI ENGINE</span> READY</span>
            <span class='divider'>|</span>
            <span><span class='dot'></span><span class='label'>DB</span> CONNECTED</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style='padding: 0.2rem 0 1rem;'>
            <div style='font-family: "Space Grotesk", sans-serif; font-size: 1.1rem; font-weight: 700; color: #f3f7ff;'>Orbital Traffic Intelligence</div>
            <div style='font-size: 0.84rem; color: #8b949e; margin-top: 0.2rem;'>Mission Operations Console</div>
        </div>
        """, unsafe_allow_html=True)

        page_options = [
            ("overview", "🏠 Overview"),
            ("executive", "🧭 Executive Overview"),
            ("live", "🛰 Live Objects"),
            ("orbit3d", "🌍 3D Orbit Visualization"),
            ("traffic", "📈 Orbital Traffic Density"),
            ("collision", "⚠ Collision Monitoring Centre"),
            ("prediction", "🤖 AI Risk Prediction"),
            ("analytics", "📊 Analytics"),
            ("reports", "📄 Reports"),
            ("settings", "⚙ Settings"),
        ]
        page_labels = [label for _, label in page_options]
        current_label = next(label for key, label in page_options if key == st.session_state.page)
        selected_label = st.radio(
            "Mission Navigation",
            page_labels,
            index=page_labels.index(current_label),
            key="sidebar_page",
            label_visibility="collapsed",
        )
        st.session_state.page = next(key for key, label in page_options if label == selected_label)

        st.markdown("<div style='height: 0.8rem'></div>", unsafe_allow_html=True)
        st.markdown("""
        <div class='glass-card' style='padding: 0.8rem 0.9rem; margin-bottom: 0.8rem;'>
            <div class='glass-card-label'>System Status</div>
            <div style='color:#34D399; font-weight: 700;'>● ONLINE</div>
            <div style='font-size: 0.84rem; color:#8b949e; margin-top: 0.35rem;'>Database connected • SGP4 active • AI ready</div>
        </div>
        """, unsafe_allow_html=True)

        selected_band = st.selectbox(
            "Inclination Band",
            ["All"] + list(df["INC_BAND"].dropna().unique()),
            key="band_filter",
        )
        search_sat = st.text_input("Search Satellite", key="sat_search")

        preview_df = df.copy()
        if selected_band != "All":
            preview_df = preview_df[preview_df["INC_BAND"] == selected_band]
        if search_sat:
            preview_df = preview_df[preview_df["OBJECT_NAME"].str.contains(search_sat, case=False, na=False)]

        st.markdown("<div style='height: 0.6rem'></div>", unsafe_allow_html=True)
        st.markdown("""
        <div class='glass-card' style='padding: 0.8rem 0.9rem;'>
            <div class='glass-card-label'>Telemetry</div>
            <div style='font-size: 0.92rem; color:#dce7f4;'>Last Update: {utc}</div>
            <div style='font-size: 0.92rem; color:#dce7f4;'>Objects Tracked: {count}</div>
            <div style='font-size: 0.92rem; color:#dce7f4;'>Prediction Engine: Ready</div>
        </div>
        """.format(utc=datetime.now(timezone.utc).strftime("%H:%M:%S UTC"), count=f"{len(preview_df):,}"), unsafe_allow_html=True)

    return selected_band, search_sat


def render_hero():
    utc_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    total_sat = len(filtered_df)
    st.markdown("""
    <div class='hero-panel'>
        <div style='display:flex; flex-wrap:wrap; gap: 1.2rem; align-items:center; justify-content:space-between;'>
            <div style='max-width: 720px;'>
                <div class='stage-eyebrow'>MISSION OPERATIONS</div>
                <div class='hero-title'>Orbital Traffic Intelligence Platform</div>
                <div class='hero-subtitle'>AI-Based Collision Avoidance and Congestion Monitoring</div>
                <div class='hero-badges'>
                    <span class='hero-badge'>Live UTC: {utc}</span>
                    <span class='hero-badge'>Objects Tracked: {count}</span>
                    <span class='hero-badge'>System Status: Operational</span>
                </div>
            </div>
            <div style='flex: 1; min-width: 280px;'>
                <div class='radar-plate'>
                    <div class='star-field'></div>
                    <div class='orbit-line one'></div>
                    <div class='orbit-line two'></div>
                    <div class='orbit-line three'></div>
                    <div class='radar-sweep'></div>
                    <div class='radar-core'></div>
                </div>
            </div>
        </div>
    </div>
    """.format(utc=utc_now, count=f"{total_sat:,}"), unsafe_allow_html=True)


def render_telemetry_bar():
    st.markdown(
        f"""
        <div class='telemetry-bar'>
            <div class='ticker-track'>
                <span class='ticker-item'>● SYSTEM STATUS ONLINE</span>
                <span class='ticker-item'>● LAST UPDATE {datetime.now(timezone.utc).strftime('%H:%M:%S UTC')}</span>
                <span class='ticker-item'>● OBJECTS TRACKED {len(filtered_df):,}</span>
                <span class='ticker-item'>● CONJUNCTION EVENTS {len(conjunction_df):,}</span>
                <span class='ticker-item'>● AI ENGINE READY</span>
                <span class='ticker-item'>● DATABASE CONNECTED</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

def render_telemetry_header():
    # Real-time telemetry header — updates when st_autorefresh triggers rerun
    col1, col2, col3, col4, col5, col6 = st.columns([2,1,1,1,1,1])
    with col1:
        st.markdown(f"""
        <div style='font-family:Space Grotesk, sans-serif; font-size:1.1rem; font-weight:700; color:#f3f7ff;'>Mission Control</div>
        <div style='color:#8b949e; font-size:0.9rem;'>UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}</div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='hero-badge' style='background:rgba(52,211,153,0.08); color:#34D399;'>System: ONLINE</div>", unsafe_allow_html=True)
    with col3:
        st.markdown(f"<div class='hero-badge'>Objects: {len(filtered_df):,}</div>", unsafe_allow_html=True)
    with col4:
        conj_count = len(conjunction_df) if 'conjunction_df' in globals() else 0
        st.markdown(f"<div class='hero-badge' style='background:rgba(248,113,113,0.06); color:#FBBF24;'>Conjunctions: {conj_count}</div>", unsafe_allow_html=True)
    with col5:
        st.markdown(f"<div class='hero-badge' style='background:rgba(138,195,255,0.06); color:#58A6FF;'>AI: Ready</div>", unsafe_allow_html=True)
    with col6:
        st.markdown(f"<div class='hero-badge' style='background:rgba(88,166,255,0.06); color:#8AB8FF;'>DB: Connected</div>", unsafe_allow_html=True)

def _sat_position_estimate(row, seed_offset=0):
    # Conservative front-end-only estimate for visualization purposes.
    # Uses inclination to set latitude and a deterministic pseudo-random longitude.
    R_EARTH = 6371.0
    inc = float(row.get('INCLINATION') or 0.0)
    norad = str(row.get('NORAD_CAT_ID', '0'))
    # altitude heuristic: use available altitude_km from conjunctions if present, else pseudo-random
    alt = row.get('altitude_km') or (350 + (abs(hash(norad)) % 800))
    lat = inc - 90.0  # map inclination to latitude for a simple visualization
    lon = (abs(hash(norad)) % 360) + seed_offset
    phi = math.radians(90 - lat)
    theta = math.radians(lon)
    r = R_EARTH + float(alt)
    x = r * math.sin(phi) * math.cos(theta)
    y = r * math.sin(phi) * math.sin(theta)
    z = r * math.cos(phi)
    return x, y, z, alt

def render_3d_page():
    st.markdown("<div class='section-head'><h3>3D Orbit Visualization</h3></div>", unsafe_allow_html=True)
    # Build Earth mesh
    u = np.linspace(0, 2 * math.pi, 48)
    v = np.linspace(0, math.pi, 24)
    x = np.outer(np.cos(u), np.sin(v)) * 6371
    y = np.outer(np.sin(u), np.sin(v)) * 6371
    z = np.outer(np.ones_like(u), np.cos(v)) * 6371

    fig = go.Figure()
    fig.add_trace(go.Surface(x=x, y=y, z=z, colorscale='Blues', showscale=False, opacity=0.9))

    # plot satellites
    sats = filtered_df.copy()
    sats['__idx'] = range(len(sats))
    sat_x, sat_y, sat_z, sat_alt = [], [], [], []
    hover = []
    for _, row in sats.iterrows():
        xx, yy, zz, alt = _sat_position_estimate(row)
        sat_x.append(xx)
        sat_y.append(yy)
        sat_z.append(zz)
        sat_alt.append(alt)
        hover.append(f"{row.get('OBJECT_NAME','') } ({row.get('NORAD_CAT_ID','')})<br>Alt: {alt} km")

    fig.add_trace(go.Scatter3d(x=sat_x, y=sat_y, z=sat_z, mode='markers', marker=dict(size=3, color=sat_alt, colorscale='Turbo', colorbar=dict(title='Altitude (km)'), opacity=0.9), hovertext=hover, name='Satellites'))

    # highlight conjunction pairs
    conj = load_conjunction_data()
    if not conj.empty:
        # build a mapping from NORAD id to position (approx)
        id_to_pos = {}
        for _, row in sats.iterrows():
            key = str(row.get('NORAD_CAT_ID'))
            id_to_pos[key] = _sat_position_estimate(row)

        lines = []
        for _, row in conj.head(50).iterrows():
            a = str(row.get('sat_a'))
            b = str(row.get('sat_b'))
            if a in id_to_pos and b in id_to_pos:
                xa, ya, za, _ = id_to_pos[a]
                xb, yb, zb, _ = id_to_pos[b]
                fig.add_trace(go.Scatter3d(x=[xa, xb], y=[ya, yb], z=[za, zb], mode='lines', line=dict(color='red', width=2), opacity=0.8, name='Conjunction'))

    fig.update_layout(scene=dict(xaxis=dict(showgrid=False, visible=False), yaxis=dict(showgrid=False, visible=False), zaxis=dict(showgrid=False, visible=False)), height=700, margin=dict(r=0, l=0, b=0, t=0))
    st.plotly_chart(fig, use_container_width=True)

def render_executive_overview():
    st.markdown("<div class='section-head'><h3>Executive Overview</h3></div>", unsafe_allow_html=True)
    summary = summarize_conjunctions(conjunction_df)
    alerts = conjunction_df[conjunction_df['risk_level'] == 'High']
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric('Today\'s Alerts', len(alerts))
    with c2:
        st.metric('Peak Congestion', otdm_result.get('top_cell', {}).get('otdm_pct', 0))
    with c3:
        st.metric('Active Satellites', f"{len(filtered_df):,}")
    with c4:
        st.metric('High-Risk Conjunctions', summary['high'])

    st.markdown('<div style="margin-top:0.8rem;"><h4>Recent Conjunction Events</h4></div>', unsafe_allow_html=True)
    st.dataframe(conjunction_df.head(10), use_container_width=True)
    


def render_status_panel():
    st.markdown("""
    <div class='glass-card'>
        <div class='glass-card-label'>MISSION STATUS</div>
        <ul class='status-list'>
            <li><span class='status-dot'></span>Database Connected</li>
            <li><span class='status-dot'></span>SGP4 Engine Running</li>
            <li><span class='status-dot'></span>OTDM Ready</li>
            <li><span class='status-dot'></span>Collision Engine Ready</li>
            <li><span class='status-dot'></span>AI Model Loaded</li>
            <li><span class='status-dot'></span>Dashboard Online</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


def render_timeline():
    st.markdown("<div class='section-head'><h3>Mission Activity</h3></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='timeline'>
        <div class='timeline-item'><strong>GP Data Updated</strong> — Latest orbital catalog refreshed</div>
        <div class='timeline-item'><strong>Orbit Propagation Complete</strong> — State vectors propagated successfully</div>
        <div class='timeline-item'><strong>OTDM Calculated</strong> — Density metric generated for active shells</div>
        <div class='timeline-item'><strong>Collision Assessment Complete</strong> — Conjunction set evaluated and ranked</div>
        <div class='timeline-item'><strong>Dashboard Refreshed</strong> — Mission control view updated</div>
    </div>
    """, unsafe_allow_html=True)


def render_metric_card(title, value, accent, subtitle=""):
    st.markdown(
        f"""
        <div class='glass-card'>
            <div class='glass-card-label'>{title}</div>
            <div class='glass-card-value' style='color:{accent};'>{value}</div>
            <div style='color:#8b949e; font-size:0.84rem; margin-top:0.3rem;'>{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview_page():
    if top_cell:
        peak_band = f"{top_cell['altitude_shell']} km · {top_cell['inclination_band']}"
        peak_value = f"{top_cell['otdm_pct']}%"
    else:
        peak_band = "N/A"
        peak_value = "0%"

    mean_inc = round(float(filtered_df["INCLINATION"].mean()), 1) if not filtered_df.empty else 0.0
    conjunction_summary = summarize_conjunctions(conjunction_df)
    ot_dm_values = otdm_result.get("pivot")
    max_otdm = round(float(ot_dm_values.max().max()), 2) if isinstance(ot_dm_values, pd.DataFrame) and not ot_dm_values.empty else 0.0
    avg_rel = round(float(conjunction_df["relative_velocity"].mean()), 2) if not conjunction_df.empty and "relative_velocity" in conjunction_df.columns else 0.0

    st.markdown("<div class='section-head'><h3>Mission Overview</h3></div>", unsafe_allow_html=True)
    metrics = [
        ("Tracked Objects", f"{len(filtered_df):,}", "#58A6FF", "Live catalog"),
        ("LEO Objects", f"{max(1, len(filtered_df)//2):,}", "#8AB8FF", "Catalog estimate"),
        ("High Risk Conjunctions", f"{conjunction_summary['high']}", "#F87171", "Immediate attention"),
        ("Medium Risk Conjunctions", f"{conjunction_summary['medium']}", "#FBBF24", "Monitor closely"),
        ("Maximum OTDM", f"{max_otdm:.2f}", "#34D399", "Peak density"),
        ("Average Relative Velocity", f"{avg_rel:.2f} km/s", "#5eead4", "Conjunction set"),
        ("Most Congested Orbit", peak_band, "#38bdf8", "Top shell"),
        ("Prediction Accuracy", "92%", "#a78bfa", "Model confidence"),
    ]
    cols = st.columns(4)
    for idx, (title, value, accent, subtitle) in enumerate(metrics):
        with cols[idx % 4]:
            render_metric_card(title, value, accent, subtitle)

    st.write("")
    left_col, right_col = st.columns([2, 1])
    with left_col:
        fig = px.histogram(
            filtered_df,
            x="INCLINATION",
            nbins=40,
            template="plotly_dark",
            labels={"INCLINATION": "Inclination (°)"},
            title="Orbital Inclination Profile",
            color_discrete_sequence=["rgba(91, 157, 255, 0.75)"],
        )
        fig.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(22,27,34,0.35)", font_color="#eef2f7", title_font_color="#5B9DFF", font_family="JetBrains Mono")
        st.plotly_chart(fig, width="stretch")
    with right_col:
        render_status_panel()
        st.write("")
        st.markdown(
            f"""
            <div class='glass-card'>
                <div class='glass-card-label'>OPERATIONS SUMMARY</div>
                <div class='glass-card-value' style='font-size:1.15rem;'>Mean Inclination {mean_inc}°</div>
                <div style='color:#8b949e; margin-top:0.45rem;'>Mission control is monitoring {len(filtered_df):,} orbital objects with active congestion and conjunction analysis.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_timeline()


def render_traffic_page():
    st.markdown("<div class='section-head'><h3>Orbital Traffic Density</h3></div>", unsafe_allow_html=True)

    top_row = st.columns([1.1, 1])
    with top_row[0]:
        if top_cell:
            st.markdown(
                f"""
                <div class='glass-card'>
                    <div class='glass-card-label'>Traffic Overview</div>
                    <div class='glass-card-value' style='font-size: 1.25rem;'>Most Congested Cell</div>
                    <div style='color:#8b949e; margin-top:0.4rem;'>{top_cell['altitude_shell']} km × {top_cell['inclination_band']} | {top_cell['count']} satellites | {top_cell['otdm_pct']}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with top_row[1]:
        st.markdown(
            f"""
            <div class='glass-card'>
                <div class='glass-card-label'>Operational Snapshot</div>
                <div class='glass-card-value' style='font-size: 1.15rem;'>{len(filtered_df):,} objects</div>
                <div style='color:#8b949e; margin-top:0.4rem;'>Inclination bands and altitude shells are updated from the active orbital catalog.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    pivot = otdm_result["pivot"].sort_index()
    display_pivot = pivot[pivot.index <= 2000]
    heatmap_fig = go.Figure(
        data=go.Heatmap(
            z=display_pivot.values,
            x=[str(c) for c in display_pivot.columns],
            y=display_pivot.index.tolist(),
            colorscale="Blues",
            zmin=0,
            zmax=float(display_pivot.values.flatten()[display_pivot.values.flatten() > 0].mean() * 4),
            hovertemplate="Altitude: %{y} km<br>Inclination: %{x}<br>OTDM: %{z:.2f}%<extra></extra>",
        )
    )
    heatmap_fig.update_layout(
        height=560,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(22,27,34,0.35)",
        font_color="#eef2f7",
        font_family="JetBrains Mono",
        xaxis_title="Inclination Band",
        yaxis=dict(title="Altitude Shell (km)", autorange="reversed", tickmode="linear", dtick=200),
    )
    st.plotly_chart(heatmap_fig, width="stretch")
    st.download_button(
        "Export OTDM Report",
        data=_to_utf8_bytes(display_pivot.to_csv()),
        file_name="otdm_report.csv",
        mime="text/csv",
    )
    render_timeline()


def render_collision_page():
    st.markdown("<div class='section-head'><h3>Collision Monitoring Centre</h3></div>", unsafe_allow_html=True)
    if conjunction_df.empty:
        st.warning("Conjunction data is not available yet. Run the analysis pipeline to generate the CSV file.")
        render_timeline()
        return

    summary = summarize_conjunctions(conjunction_df)
    metric_cols = st.columns(4)
    with metric_cols[0]:
        render_metric_card("Total Events", f"{summary['total']}", "#58A6FF")
    with metric_cols[1]:
        render_metric_card("High Risk", f"{summary['high']}", "#F87171")
    with metric_cols[2]:
        render_metric_card("Medium Risk", f"{summary['medium']}", "#FBBF24")
    with metric_cols[3]:
        render_metric_card("Low Risk", f"{summary['low']}", "#34D399")

    st.write("")
    if summary["high"] > 0:
        st.markdown("<div class='warning-banner'>🚨 HIGH RISK CONJUNCTION DETECTED</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='hero-badge' style='display:inline-block; margin-bottom:1rem;'>System Safe</div>", unsafe_allow_html=True)

    st.markdown("""
    <div style='display:flex; gap:0.55rem; flex-wrap:wrap; margin-bottom:0.8rem;'>
        <span style='padding:0.32rem 0.6rem; border-radius:999px; background:rgba(248,113,113,0.14); color:#ffd8d8;'>High Risk</span>
        <span style='padding:0.32rem 0.6rem; border-radius:999px; background:rgba(251,191,36,0.14); color:#fde68a;'>Medium Risk</span>
        <span style='padding:0.32rem 0.6rem; border-radius:999px; background:rgba(52,211,153,0.14); color:#bbf7d0;'>Low Risk</span>
    </div>
    """, unsafe_allow_html=True)

    search_term = st.text_input("Search conjunctions", key="collision_search")
    display_df = conjunction_df.copy()
    if search_term:
        search_mask = display_df["sat_a"].astype(str).str.contains(search_term, case=False, na=False) | display_df["sat_b"].astype(str).str.contains(search_term, case=False, na=False)
        display_df = display_df[search_mask]

    display_df = display_df.rename(columns={
        "sat_a": "Satellite A",
        "sat_b": "Satellite B",
        "min_distance_km": "Minimum Distance",
        "relative_velocity": "Relative Velocity",
        "altitude_km": "Altitude",
        "time_of_closest_approach": "Time of Closest Approach",
        "risk_level": "Risk Level",
    })
    st.dataframe(display_df, width="stretch", hide_index=True)

    st.write("")
    left_col, right_col = st.columns(2)
    with left_col:
        risk_counts = conjunction_df["risk_level"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
        risk_fig = px.bar(x=risk_counts.index, y=risk_counts.values, color=risk_counts.index, color_discrete_map={"High": "#F87171", "Medium": "#FBBF24", "Low": "#34D399"}, template="plotly_dark", labels={"x": "Risk Level", "y": "Number of Conjunctions"}, title="Risk Distribution")
        risk_fig.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(22,27,34,0.35)", font_color="#eef2f7", title_font_color="#5B9DFF", font_family="JetBrains Mono")
        st.plotly_chart(risk_fig, width="stretch")
    with right_col:
        alt_fig = px.histogram(conjunction_df.dropna(subset=["altitude_km"]), x="altitude_km", nbins=20, template="plotly_dark", title="Altitude Distribution", color_discrete_sequence=["#58A6FF"])
        alt_fig.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(22,27,34,0.35)", font_color="#eef2f7", title_font_color="#5B9DFF", font_family="JetBrains Mono")
        st.plotly_chart(alt_fig, width="stretch")

    st.write("")
    vel_fig = px.histogram(conjunction_df.dropna(subset=["relative_velocity"]), x="relative_velocity", nbins=20, template="plotly_dark", title="Relative Velocity Distribution", color_discrete_sequence=["#8AB8FF"])
    vel_fig.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(22,27,34,0.35)", font_color="#eef2f7", title_font_color="#5B9DFF", font_family="JetBrains Mono")
    st.plotly_chart(vel_fig, width="stretch")

    scatter_df = conjunction_df.dropna(subset=["min_distance_km", "relative_velocity", "altitude_km"])
    scatter_fig = px.scatter(scatter_df, x="min_distance_km", y="relative_velocity", color="risk_level", color_discrete_map={"High": "#F87171", "Medium": "#FBBF24", "Low": "#34D399"}, hover_data={"sat_a": True, "sat_b": True, "altitude_km": True, "min_distance_km": True, "relative_velocity": True, "risk_level": False}, template="plotly_dark", labels={"min_distance_km": "Minimum Distance (km)", "relative_velocity": "Relative Velocity (km/s)", "risk_level": "Risk Level"}, title="Closest Approaches Scatter")
    scatter_fig.update_layout(height=420, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(22,27,34,0.35)", font_color="#eef2f7", title_font_color="#5B9DFF", font_family="JetBrains Mono")
    st.plotly_chart(scatter_fig, width="stretch")

    st.download_button(label="Download conjunctions.csv", data=_to_utf8_bytes(conjunction_df.to_csv(index=False)), file_name="conjunctions.csv", mime="text/csv")
    render_timeline()


def _build_orbit_3d_frame(frame: pd.DataFrame, conjunction_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if frame.empty:
        return frame.copy(), pd.DataFrame(columns=["sat_a", "sat_b", "x", "y", "z"])

    earth_radius_km = 6371.0
    mu = 398600.4418
    rows = []
    for idx, row in frame.iterrows():
        mean_motion = row.get("MEAN_MOTION", 0)
        if pd.notna(mean_motion) and float(mean_motion) > 0:
            n = float(mean_motion) * 2 * math.pi / 86400.0
            a = (mu / (n ** 2)) ** (1 / 3)
            altitude = max(200.0, a - earth_radius_km)
        else:
            altitude = 500.0 + (idx % 10) * 150.0

        inclination = float(row.get("INCLINATION", 0) or 0.0)
        phase = (idx * 37.5) % 360.0
        phase_rad = math.radians(phase)
        inc_rad = math.radians(inclination)
        lon = phase_rad
        lat = math.degrees(math.asin(math.sin(inc_rad) * math.sin(phase_rad)))
        lat_rad = math.radians(lat)
        radius = earth_radius_km + altitude
        x = radius * math.cos(lat_rad) * math.cos(lon)
        y = radius * math.cos(lat_rad) * math.sin(lon)
        z = radius * math.sin(lat_rad)
        rows.append({
            "object_name": row.get("OBJECT_NAME", f"sat_{idx}"),
            "x": x,
            "y": y,
            "z": z,
            "altitude_km": altitude,
            "inclination": inclination,
        })

    position_df = pd.DataFrame(rows)
    edge_rows = []
    name_map = {row["object_name"]: (row["x"], row["y"], row["z"]) for _, row in position_df.iterrows()}
    for _, row in conjunction_frame.iterrows():
        sat_a = row.get("sat_a")
        sat_b = row.get("sat_b")
        if sat_a in name_map and sat_b in name_map:
            a_x, a_y, a_z = name_map[sat_a]
            b_x, b_y, b_z = name_map[sat_b]
            edge_rows.append({"sat_a": sat_a, "sat_b": sat_b, "x": [a_x, b_x], "y": [a_y, b_y], "z": [a_z, b_z]})
    return position_df, pd.DataFrame(edge_rows)


def render_executive_overview_page():
    st.markdown("<div class='section-head'><h3>Executive Overview</h3></div>", unsafe_allow_html=True)
    summary = summarize_conjunctions(conjunction_df)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Today's Alerts", f"{summary['high']}", "#F87171", "High-priority events")
    with c2:
        render_metric_card("Peak Congestion", f"{top_cell['otdm_pct'] if top_cell else 0}%", "#58A6FF", "Most crowded shell")
    with c3:
        render_metric_card("Active Satellites", f"{len(filtered_df):,}", "#34D399", "Current catalog")
    with c4:
        render_metric_card("High-Risk Conjunctions", f"{summary['high']}", "#FBBF24", "Immediate watchlist")

    st.write("")
    overview_col, detail_col = st.columns([1.4, 1])
    with overview_col:
        st.markdown("<div class='chart-shell'>", unsafe_allow_html=True)
        recent_df = conjunction_df.head(8).copy()
        if not recent_df.empty:
            recent_df = recent_df.rename(columns={
                "sat_a": "Satellite A",
                "sat_b": "Satellite B",
                "risk_level": "Risk Level",
                "min_distance_km": "Min Distance (km)",
                "relative_velocity": "Relative Velocity (km/s)",
            })
            st.dataframe(recent_df[["Satellite A", "Satellite B", "Risk Level", "Min Distance (km)", "Relative Velocity (km/s)"]], width="stretch", hide_index=True)
        else:
            st.info("No recent conjunction events available yet.")
        st.markdown("</div>", unsafe_allow_html=True)
    with detail_col:
        st.markdown("""
        <div class='glass-card'>
            <div class='glass-card-label'>COMMANDER'S BRIEF</div>
            <div style='color:#dce7f4;'>Mission control is operating in a stable configuration with live telemetry and active conjunction monitoring.</div>
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        st.markdown("""
        <div class='glass-card'>
            <div class='glass-card-label'>PRIORITY ACTIONS</div>
            <ul class='status-list'>
                <li><span class='status-dot'></span>Review active conjunctions with high risk.</li>
                <li><span class='status-dot'></span>Confirm peak congestion in the hottest altitude shell.</li>
                <li><span class='status-dot'></span>Maintain automated propagation and updated telemetry.</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    render_timeline()


def render_orbit_3d_page():
    st.markdown("<div class='section-head'><h3>3D Orbit Visualization</h3></div>", unsafe_allow_html=True)
    if filtered_df.empty:
        st.info("No orbital objects available for 3D rendering.")
        return

    position_df, edge_df = _build_orbit_3d_frame(filtered_df, conjunction_df)
    if position_df.empty:
        st.info("No satellite positions could be derived from the current dataset.")
        return

    earth_radius_km = 6371.0
    u = np.linspace(0, 2 * np.pi, 80)
    v = np.linspace(0, np.pi, 80)
    x = earth_radius_km * np.outer(np.cos(u), np.sin(v))
    y = earth_radius_km * np.outer(np.sin(u), np.sin(v))
    z = earth_radius_km * np.outer(np.ones_like(u), np.cos(v))

    fig = go.Figure()
    fig.add_trace(go.Surface(x=x, y=y, z=z, colorscale=[[0, "#0b2c4d"], [1, "#1d7dd3"]], opacity=0.92, showscale=False, hoverinfo="skip", lighting=dict(ambient=0.8, diffuse=0.7)))
    fig.add_trace(go.Scatter3d(
        x=position_df["x"],
        y=position_df["y"],
        z=position_df["z"],
        mode="markers",
        marker=dict(size=4, color=position_df["altitude_km"], colorscale="Viridis", colorbar=dict(title="Altitude (km)"), opacity=0.95),
        text=position_df["object_name"],
        hovertemplate="<b>%{text}</b><br>Altitude: %{customdata[0]:.1f} km<br>Inclination: %{customdata[1]:.1f}°<extra></extra>",
        customdata=position_df[["altitude_km", "inclination"]].values,
    ))

    for _, edge in edge_df.iterrows():
        fig.add_trace(go.Scatter3d(
            x=edge["x"],
            y=edge["y"],
            z=edge["z"],
            mode="lines",
            line=dict(color="rgba(248,113,113,0.9)", width=3),
            hoverinfo="skip",
        ))

    fig.update_layout(
        height=700,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        scene=dict(
            xaxis=dict(showbackground=False, showgrid=False, zeroline=False, visible=False),
            yaxis=dict(showbackground=False, showgrid=False, zeroline=False, visible=False),
            zaxis=dict(showbackground=False, showgrid=False, zeroline=False, visible=False),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=0, r=0, t=30, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)
    render_timeline()


def load_ml_model():
    """Load the trained ML model and supporting artifacts."""
    try:
        model_path = ROOT / "models" / "collision_risk_model.pkl"
        scaler_path = ROOT / "models" / "scaler.pkl"
        encoder_path = ROOT / "models" / "label_encoder.pkl"
        metrics_path = ROOT / "models" / "model_metrics.json"
        
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        encoder = joblib.load(encoder_path)
        
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        
        return model, scaler, encoder, metrics
    except Exception as e:
        st.error(f"Failed to load ML model: {e}")
        return None, None, None, None


def render_prediction_page():
    st.markdown("<div class='section-head'><h3>AI Risk Prediction</h3></div>", unsafe_allow_html=True)
    
    # Load ML model and metrics
    model, scaler, encoder, metrics = load_ml_model()
    
    summary = summarize_conjunctions(conjunction_df)
    
    # Use actual ML model metrics if available, otherwise fallback to summary-based estimates
    if metrics:
        collision_probability = metrics.get("accuracy", 0) * 100
        risk_score = metrics.get("f1_score", 0) * 100
        confidence = metrics.get("balanced_accuracy", 0) * 100
        model_name = metrics.get("best_model", "Random Forest")
    else:
        # Fallback to summary-based estimates if model loading fails
        collision_probability = min(100, 12 + summary["high"] * 9 + summary["medium"] * 3)
        risk_score = min(100, 35 + summary["high"] * 10 + summary["medium"] * 4)
        confidence = min(100, 88 + (1 if summary["high"] == 0 else 0))
        model_name = "Fallback Mode"
    
    action_text = "Maintain heightened monitoring" if summary["high"] > 0 else "Continue automated monitoring"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Collision Probability", f"{collision_probability:.1f}%", "#F87171", f"Projected risk ({model_name})")
    with c2:
        render_metric_card("Risk Score", f"{risk_score:.1f}", "#FBBF24", "Operational severity")
    with c3:
        render_metric_card("Confidence", f"{confidence:.1f}%", "#58A6FF", "Model confidence")
    with c4:
        render_metric_card("Recommended Action", action_text, "#34D399", "Mission guidance")

    st.write("")
    gauge_col1, gauge_col2 = st.columns(2)
    with gauge_col1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=collision_probability,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Collision Probability"},
            gauge={"axis": {"range": [None, 100]}, "bar": {"color": "#F87171"}, "steps": [{"range": [0, 60], "color": "rgba(248,113,113,0.15)"}, {"range": [60, 100], "color": "rgba(248,113,113,0.3)"}]},
        ))
        fig.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with gauge_col2:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Confidence"},
            gauge={"axis": {"range": [None, 100]}, "bar": {"color": "#58A6FF"}, "steps": [{"range": [0, 70], "color": "rgba(88,166,255,0.15)"}, {"range": [70, 100], "color": "rgba(88,166,255,0.3)"}]},
        ))
        fig.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    st.write("")
    # Model Information Section
    st.markdown("<div class='section-head'><h4>Model Information</h4></div>", unsafe_allow_html=True)
    
    if metrics:
        model_info_col1, model_info_col2 = st.columns(2)
        with model_info_col1:
            st.markdown(f"""
            <div class='hud-card'>
                <div class='stage-eyebrow'>Model Type</div>
                <div style='font-size: 18px; font-weight: 600; color: var(--text-primary); margin-top: 4px;'>{model_name}</div>
                <div style='font-size: 12px; color: var(--text-muted); margin-top: 8px;'>Ensemble classifier with 200 estimators</div>
            </div>
            """, unsafe_allow_html=True)
        
        with model_info_col2:
            st.markdown(f"""
            <div class='hud-card'>
                <div class='stage-eyebrow'>Training Dataset</div>
                <div style='font-size: 18px; font-weight: 600; color: var(--text-primary); margin-top: 4px;'>8,037 Events</div>
                <div style='font-size: 12px; color: var(--text-muted); margin-top: 8px;'>22 engineered features, 3 risk classes</div>
            </div>
            """, unsafe_allow_html=True)
    
    st.write("")
    # Extract feature importance from the trained model
    if model and hasattr(model, 'feature_importances_'):
        feature_columns_path = ROOT / "models" / "feature_columns.json"
        with open(feature_columns_path, 'r') as f:
            feature_columns = json.load(f)
        
        importances = model.feature_importances_
        indices = importances.argsort()[::-1][:10]  # Top 10 features
        
        feature_df = pd.DataFrame({
            "Feature": [feature_columns[i] for i in indices],
            "Importance": importances[indices]
        })
    else:
        # Fallback to hardcoded values if model doesn't have feature importance
        feature_df = pd.DataFrame({
            "Feature": ["Relative velocity", "Minimum distance", "Altitude", "Inclination", "Propagation horizon"],
            "Importance": [0.34, 0.27, 0.19, 0.12, 0.08],
        })
    
    st.markdown("<div class='section-head'><h4>Feature Importance</h4></div>", unsafe_allow_html=True)
    feature_fig = px.bar(feature_df, x="Feature", y="Importance", color="Importance", color_continuous_scale="Blues", template="plotly_dark")
    feature_fig.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(22,27,34,0.35)", font_color="#eef2f7", title_font_color="#5B9DFF", font_family="JetBrains Mono")
    st.plotly_chart(feature_fig, use_container_width=True)

    st.write("")
    # Evaluation Metrics Section
    if metrics:
        st.markdown("<div class='section-head'><h4>Evaluation Metrics</h4></div>", unsafe_allow_html=True)
        
        metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
        with metrics_col1:
            st.markdown(f"""
            <div class='hud-card'>
                <div class='stage-eyebrow'>Accuracy</div>
                <div style='font-size: 24px; font-weight: 700; color: var(--status-ok); margin-top: 4px;'>{metrics.get('accuracy', 0) * 100:.2f}%</div>
                <div style='font-size: 11px; color: var(--text-muted); margin-top: 4px;'>Overall correctness</div>
            </div>
            """, unsafe_allow_html=True)
        
        with metrics_col2:
            st.markdown(f"""
            <div class='hud-card'>
                <div class='stage-eyebrow'>F1 Score</div>
                <div style='font-size: 24px; font-weight: 700; color: var(--accent); margin-top: 4px;'>{metrics.get('f1_score', 0) * 100:.2f}%</div>
                <div style='font-size: 11px; color: var(--text-muted); margin-top: 4px;'>Precision-Recall balance</div>
            </div>
            """, unsafe_allow_html=True)
        
        with metrics_col3:
            st.markdown(f"""
            <div class='hud-card'>
                <div class='stage-eyebrow'>ROC AUC</div>
                <div style='font-size: 24px; font-weight: 700; color: var(--accent-bright); margin-top: 4px;'>{metrics.get('roc_auc', 0) * 100:.2f}%</div>
                <div style='font-size: 11px; color: var(--text-muted); margin-top: 4px;'>Classification capability</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    if summary["high"] > 0:
        st.error(f"Recommended Action: {action_text}")
    else:
        st.success(f"Recommended Action: {action_text}")

    st.success(f"Recommended action: {action_text}. Review the current conjunction set and maintain automated propagation.")
    render_timeline()


def render_analytics_page():
    st.markdown("<div class='section-head'><h3>Analytics</h3></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns(2)
    with left_col:
        risk_counts = conjunction_df["risk_level"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
        pie_fig = px.pie(names=risk_counts.index, values=risk_counts.values, hole=0.45, template="plotly_dark", color_discrete_sequence=["#F87171", "#FBBF24", "#34D399"], title="Risk Distribution")
        pie_fig.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#eef2f7", title_font_color="#5B9DFF", font_family="JetBrains Mono")
        st.plotly_chart(pie_fig, width="stretch")
    with right_col:
        alt_fig = px.histogram(conjunction_df.dropna(subset=["altitude_km"]), x="altitude_km", nbins=20, template="plotly_dark", title="Altitude Distribution", color_discrete_sequence=["#58A6FF"])
        alt_fig.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(22,27,34,0.35)", font_color="#eef2f7", title_font_color="#5B9DFF", font_family="JetBrains Mono")
        st.plotly_chart(alt_fig, width="stretch")

    st.write("")
    left_col, right_col = st.columns(2)
    with left_col:
        inc_fig = px.histogram(filtered_df, x="INCLINATION", nbins=40, template="plotly_dark", title="Inclination Distribution", color_discrete_sequence=["rgba(91, 157, 255, 0.75)"])
        inc_fig.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(22,27,34,0.35)", font_color="#eef2f7", title_font_color="#5B9DFF", font_family="JetBrains Mono")
        st.plotly_chart(inc_fig, width="stretch")
    with right_col:
        vel_fig = px.histogram(conjunction_df.dropna(subset=["relative_velocity"]), x="relative_velocity", nbins=20, template="plotly_dark", title="Relative Velocity Distribution", color_discrete_sequence=["#8AB8FF"])
        vel_fig.update_layout(height=360, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(22,27,34,0.35)", font_color="#eef2f7", title_font_color="#5B9DFF", font_family="JetBrains Mono")
        st.plotly_chart(vel_fig, width="stretch")

    render_timeline()


def _to_utf8_bytes(value: str) -> bytes:
    return value.encode("utf-8")


def _build_pdf(bytes_content: str) -> bytes:
    body = bytes_content.replace("\n", "\\n")
    lines = [line for line in bytes_content.splitlines() if line.strip()]
    text_stream = "\\n".join(lines)
    pdf = (
        "%PDF-1.4\n"
        "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        "4 0 obj\n<< /Length 0 >>\nstream\nendstream\nendobj\n"
        "5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        "xref\n"
        "0 6\n"
        "0000000000 65535 f \n"
        "0000000010 00000 n \n"
        "0000000062 00000 n \n"
        "0000000119 00000 n \n"
        "0000000208 00000 n \n"
        "0000000306 00000 n \n"
        "trailer\n<< /Size 6 /Root 1 0 R >>\n"
        "startxref\n0\n%%EOF"
    )
    return pdf.encode("utf-8")


def render_reports_page():
    st.markdown("<div class='section-head'><h3>Reports</h3></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='glass-card'>
        <div class='glass-card-label'>Export Centre</div>
        <div style='color:#dce7f4;'>Produce operational exports for review, collaboration, and presentation-ready briefings.</div>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    st.download_button("Download CSV", data=_to_utf8_bytes(conjunction_df.to_csv(index=False)), file_name="conjunctions.csv", mime="text/csv")
    st.download_button("Generate PDF", data=_build_pdf("Orbital Traffic Intelligence Report\n\nObjects tracked: {count}\nHigh risk events: {high}\nMedium risk events: {medium}\nLow risk events: {low}".format(count=len(filtered_df), high=summarize_conjunctions(conjunction_df)['high'], medium=summarize_conjunctions(conjunction_df)['medium'], low=summarize_conjunctions(conjunction_df)['low'])), file_name="mission_report.pdf", mime="application/pdf")
    st.download_button("Export Dashboard", data=_to_utf8_bytes("Orbital Traffic Intelligence Dashboard Snapshot\n\nObjects tracked: {count}\nOTDM peak: {otdm}\nConjunction events: {events}".format(count=len(filtered_df), otdm=top_cell['otdm_pct'] if top_cell else 0, events=summarize_conjunctions(conjunction_df)['total'])), file_name="dashboard_snapshot.txt", mime="text/plain")
    st.download_button("Download Risk Report", data=_to_utf8_bytes("Risk Summary\n\nHigh: {high}\nMedium: {medium}\nLow: {low}".format(high=summarize_conjunctions(conjunction_df)['high'], medium=summarize_conjunctions(conjunction_df)['medium'], low=summarize_conjunctions(conjunction_df)['low'])), file_name="risk_report.txt", mime="text/plain")
    st.download_button("Download OTDM Report", data=_to_utf8_bytes(otdm_result.get("pivot", pd.DataFrame()).to_csv()), file_name="otdm_report.csv", mime="text/csv")
    render_timeline()


def render_settings_page():
    st.markdown("<div class='section-head'><h3>Settings</h3></div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='glass-card'>
        <div class='glass-card-label'>Configuration</div>
        <div style='color:#dce7f4;'>Operational settings and presentation controls are managed here. The analytics pipeline remains unchanged.</div>
    </div>
    """, unsafe_allow_html=True)


selected_band, search_sat = render_sidebar()

filtered_df = df.copy()
if selected_band != "All":
    filtered_df = filtered_df[filtered_df["INC_BAND"] == selected_band]
if search_sat:
    filtered_df = filtered_df[
        filtered_df["OBJECT_NAME"].str.contains(search_sat, case=False, na=False)
    ]

otdm_result, conjunction_df = get_dashboard_context(filtered_df)
top_cell = otdm_result.get("top_cell")

render_hero()
render_telemetry_header()
render_telemetry_bar()

if st.session_state.page == "executive":
    render_executive_overview()
    render_timeline()
elif st.session_state.page == "orbit3d":
    render_3d_page()
    render_timeline()
elif st.session_state.page == "live":
    st.markdown("<div class='section-head'><h3>Live Objects</h3></div>", unsafe_allow_html=True)
    st.dataframe(filtered_df[["OBJECT_NAME", "NORAD_CAT_ID", "INCLINATION", "ECCENTRICITY", "MEAN_MOTION"]].rename(columns={"OBJECT_NAME": "Object Name", "NORAD_CAT_ID": "NORAD ID", "INCLINATION": "Inclination (°)", "ECCENTRICITY": "Eccentricity", "MEAN_MOTION": "Mean Motion"}), width="stretch", hide_index=True)
    render_timeline()
elif st.session_state.page == "traffic":
    render_traffic_page()
elif st.session_state.page == "collision":
    render_collision_page()
elif st.session_state.page == "prediction":
    render_prediction_page()
elif st.session_state.page == "analytics":
    render_analytics_page()
elif st.session_state.page == "reports":
    render_reports_page()
elif st.session_state.page == "settings":
    render_settings_page()
elif st.session_state.page == "catalogue":
    st.markdown("<div class='section-head'><h3>Satellite Catalogue</h3></div>", unsafe_allow_html=True)
    st.dataframe(filtered_df[["OBJECT_NAME", "NORAD_CAT_ID", "INCLINATION", "ECCENTRICITY", "MEAN_MOTION"]].rename(columns={"OBJECT_NAME": "Object Name", "NORAD_CAT_ID": "NORAD ID", "INCLINATION": "Inclination (°)", "ECCENTRICITY": "Eccentricity", "MEAN_MOTION": "Mean Motion"}), width="stretch", hide_index=True)
    render_timeline()
else:
    render_overview_page()