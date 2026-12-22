"""Streamlit AI-Powered Fantasy Premier League (FPL) Analytics Dashboard.

A modern, professional sports analytics command center featuring:
- Live Gameweek Overview & Deadline Countdown
- My FPL Team integration via FPL Manager ID
- Visual Football Pitch squad display (Starting XI & Bench)
- Team Performance & Point Projections
- AI Decision Briefing & Executive Insights
- Captain & Vice-Captain Recommendations Engine
- Position-by-Position Rankings with Interactive Filters
- Fixture Difficulty Rating (FDR) 5-Gameweek Matrix
- High-Upside Differentials Radar
- Injury & Availability Watch
- Mathematical Squad & Transfer Optimizer
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import requests
import streamlit as st

from fpl_analyst.app.styles import apply_custom_styles
from fpl_analyst.app.components.api_client import fetch_api, check_backend_alive, clear_api_cache
from fpl_analyst.utils.helpers import resolve_current_gameweek
from fpl_analyst.app.views import (
    render_overview_view,
    render_my_team_view,
    render_captains_view,
    render_rankings_view,
    render_transfers_view,
    render_fixtures_view,
    render_differentials_view,
    render_injuries_view,
    render_model_lab_view,
    render_goal_distribution_view,
)

# --------------------------------------------------------------------------- #
# Page Configuration & Styling
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="FPL AI Analyst — Intelligence & Squad Command",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_styles(st)

API_BASE_URL = os.getenv("API_URL", "http://localhost:8000/api/v1")


# --------------------------------------------------------------------------- #
# Sidebar Controls & Navigation
# --------------------------------------------------------------------------- #

st.sidebar.title("⚽ FPL AI Analyst")
st.sidebar.caption("Machine Learning & Mathematical Optimization")

# Check backend health with memoized alive check
backend_live = check_backend_alive()

if backend_live:
    st.sidebar.success("🟢 REST API: Connected")
else:
    st.sidebar.info("⚡ Embedded Engine: Active")

# Automatic Current Gameweek Detection (from official FPL API events & deadlines)
gw_data = fetch_api("gameweeks") or {}
gws = gw_data.get("gameweeks", [])
selected_gw = resolve_current_gameweek(gws)
st.sidebar.info(f"📅 Active Gameweek: **GW{selected_gw}**")

# Manager ID connection
st.sidebar.markdown("---")
st.sidebar.subheader("👤 My FPL Team")
manager_id_input = st.sidebar.text_input(
    "FPL Manager ID",
    value="16427",
    help="Find your Manager ID in the URL of your 'Points' tab on fantasy.premierleague.com",
)
if st.sidebar.button("🔄 Sync My Squad", use_container_width=True):
    clear_api_cache()
    st.sidebar.success("Cache refreshed! Reloading latest squad telemetry...")

# Navigation
st.sidebar.markdown("---")
nav_selection = st.sidebar.radio(
    "Navigation Views",
    [
        "🏟️ Main Dashboard",
        "👕 My Team & Pitch",
        "👑 Captaincy Engine",
        "🎯 Position Rankings",
        "🔄 Transfer Advisor",
        "⚽ Goal Distribution",
        "📅 Fixture Matrix (FDR)",
        "💎 Differentials Radar",
        "🏥 Injury & Availability",
        "⚙️ AI Model Lab",
    ],
)


# --------------------------------------------------------------------------- #
# View Dispatcher
# --------------------------------------------------------------------------- #

VIEW_DISPATCHER = {
    "🏟️ Main Dashboard": lambda: render_overview_view(selected_gw, manager_id_input),
    "👕 My Team & Pitch": lambda: render_my_team_view(selected_gw, manager_id_input),
    "👑 Captaincy Engine": lambda: render_captains_view(selected_gw),
    "🎯 Position Rankings": lambda: render_rankings_view(selected_gw),
    "🔄 Transfer Advisor": lambda: render_transfers_view(selected_gw, manager_id_input),
    "⚽ Goal Distribution": lambda: render_goal_distribution_view(selected_gw),
    "📅 Fixture Matrix (FDR)": lambda: render_fixtures_view(selected_gw),
    "💎 Differentials Radar": lambda: render_differentials_view(selected_gw),
    "🏥 Injury & Availability": lambda: render_injuries_view(selected_gw),
    "⚙️ AI Model Lab": lambda: render_model_lab_view(selected_gw),
}

if nav_selection in VIEW_DISPATCHER:
    VIEW_DISPATCHER[nav_selection]()
