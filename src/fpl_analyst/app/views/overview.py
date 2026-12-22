"""Overview / Landing view for FPL Analyst dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from fpl_analyst.app.components.api_client import fetch_api, format_deadline_countdown
from fpl_analyst.app.components.pitch import render_pitch_html


def render_overview_view(selected_gw: int, manager_id_input: str) -> None:
    """Render the Main Gameweek Command Center."""
    # ── 1. Gameweek Overview Hero Header ──────────────────────────────────
    gw_overview = fetch_api(f"overview/{selected_gw}") or {}
    status_data = fetch_api("model/status") or {}

    deadline_raw = gw_overview.get("deadline_time", "")
    countdown_text = format_deadline_countdown(deadline_raw)

    model_arch = (
        gw_overview.get("model_architecture")
        or status_data.get("active_model_architecture")
        or (status_data.get("active_model_name", "None").replace("Predictor", "") if status_data else "None")
    )
    model_ver = gw_overview.get("model_version") or status_data.get("active_model_version") or "Production"
    model_err = gw_overview.get("model_error") or status_data.get("model_error")

    st.title(f"⚽ Gameweek {selected_gw} Analytics Command Center")

    if model_err:
        st.warning(f"⚠️ **Model Alert**: {model_err}")

    col_h1, col_h2, col_h3, col_h4, col_h5 = st.columns(5)
    with col_h1:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-title">Next Deadline</div>'
            f'<div class="metric-value">{countdown_text}</div>'
            f'<div class="metric-sub">{deadline_raw[:10] if deadline_raw else "Upcoming"}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_h2:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-title">Fixtures Scheduled</div>'
            f'<div class="metric-value">{gw_overview.get("fixture_count", 10)} Matches</div>'
            f'<div class="metric-sub">Full Premier League Slate</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_h3:
        avg_xp = gw_overview.get("avg_predicted_points", 3.8)
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-title">Average Player xP</div>'
            f'<div class="metric-value">{avg_xp:.2f} pts</div>'
            f'<div class="metric-sub">Expected return per starter</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_h4:
        sub_text = f"{model_ver} | Validated" if not model_err else "⚠️ Fallback Active"
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-title">Model Architecture</div>'
            f'<div class="metric-value">{model_arch}</div>'
            f'<div class="metric-sub">{sub_text}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col_h5:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-title">Schedule Status</div>'
            f'<div class="metric-value">Active</div>'
            f'<div class="metric-sub">{gw_overview.get("alerts", ["Regular round"])[0]}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── 2. AI Executive Briefing / Strategic Recommendations ──────────────
    st.subheader(f"🧠 AI Gameweek Strategic Briefing ({model_arch} Engine)")

    col_ai1, col_ai2 = st.columns([1, 1])

    captain_data = fetch_api(f"captains/{selected_gw}", params={"n": 5}) or {}
    top_cap = captain_data.get("recommended_captain") or {}
    vice_cap = captain_data.get("recommended_vice_captain") or {}
    fdr_data = fetch_api("fixtures/fdr-matrix", params={"gameweek": selected_gw, "count": 5}) or {}
    easiest_club = fdr_data.get("easiest_teams", [{}])[0]
    diff_data = fetch_api(f"differentials/{selected_gw}", params={"max_ownership": 12.0}) or {}
    top_diff = diff_data.get("differentials", [{}])[0] if diff_data.get("differentials") else {}

    with col_ai1:
        st.markdown(
            f'<div class="insight-card">'
            f'<div class="insight-title">👑 Optimal Captain Verdict: {top_cap.get("web_name", "Top Pick")} ({top_cap.get("team", "")})</div>'
            f'<div>Predicted output of <b>{top_cap.get("predicted_points", 0):.1f} xP</b> (doubled to <b>{top_cap.get("captain_points_2x", 0):.1f} pts</b>). {top_cap.get("reason", "")} '
            f'Vice-captain insurance: <b>{vice_cap.get("web_name", "Alternative")}</b> ({vice_cap.get("predicted_points", 0):.1f} xP).</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="insight-card">'
            f'<div class="insight-title">💎 High-Upside Differential: {top_diff.get("web_name", "Gem")} ({top_diff.get("team", "")})</div>'
            f'<div>Ownership is only <b>{top_diff.get("ownership_pct", 0):.1f}%</b> despite a projected return of <b>{top_diff.get("predicted_points", 0):.1f} points</b>. {top_diff.get("reason", "")}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with col_ai2:
        st.markdown(
            f'<div class="insight-card">'
            f'<div class="insight-title">📅 Prime Fixture Target: {easiest_club.get("team_name", "Top Club")} ({easiest_club.get("short_name", "")})</div>'
            f'<div>Average Fixture Difficulty Rating over the next 5 matches is an enticing <b>{easiest_club.get("avg_difficulty", 2.2):.2f}</b>. Priority club for rolling attacking and defensive transfers.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        inj_data = fetch_api("injuries-alerts") or {}
        flagged_count = inj_data.get("total_flagged", 0)
        st.markdown(
            f'<div class="insight-card">'
            f'<div class="insight-title">⚠️ Availability Watch: {flagged_count} Players Flagged</div>'
            f'<div>Check your bench for red and yellow flags before deadline lock. High-profile doubtful players include {len(inj_data.get("doubtful", []))} questionable starters across the league.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── 3. Full-Width Visual Football Pitch: My Squad Live Formation ───────
    st.subheader("🏟️ My Squad Live Formation & Projections")
    try:
        mid = int(manager_id_input) if manager_id_input.isdigit() else 1
        team_res = fetch_api(f"manager/{mid}/team", params={"gameweek": selected_gw})
    except Exception:
        team_res = None

    if team_res and "starting_xi" in team_res:
        mgr = team_res.get("manager", {})
        st.caption(f"Connected: **{mgr.get('team_name')}** ({mgr.get('first_name')} {mgr.get('last_name')}) — Overall Rank: **{mgr.get('overall_rank', 0):,}**")

        # Mini KPI ribbon
        m_c1, m_c2, m_c3, m_c4 = st.columns(4)
        with m_c1:
            st.metric("Starting XI xP", f"{team_res.get('projected_points', 0):.1f} pts")
        with m_c2:
            st.metric("Bench xP", f"{team_res.get('bench_projected_points', 0):.1f} pts")
        with m_c3:
            st.metric("Team Value", f"£{mgr.get('team_value', 100):.1f}m")
        with m_c4:
            st.metric("In Bank", f"£{mgr.get('bank', 0):.1f}m")

        # Render full-width pitch
        starters = team_res.get("starting_xi", [])
        bench = team_res.get("bench", [])
        pitch_html = render_pitch_html(starters, bench, detailed=False)
        st.markdown(pitch_html, unsafe_allow_html=True)
    else:
        st.info("Enter an FPL Manager ID in the sidebar to view your squad visual pitch.")

    st.markdown("---")

    # ── 4. Top Predicted Players & Projections (Positioned Below Pitch) ────
    col_top_table, col_top_chart = st.columns([1, 1])

    top_preds = fetch_api(f"predictions/{selected_gw}/top", params={"n": 10}) or {}
    top_list = top_preds.get("top_players", [])
    top_df = pd.DataFrame(top_list) if top_list else pd.DataFrame()

    with col_top_table:
        st.subheader("🌟 Top Predicted Players (Gameweek xP)")
        if not top_df.empty:
            st.dataframe(
                top_df[["web_name", "position", "team", "price", "predicted_points", "form_3gw"]].rename(
                    columns={
                        "web_name": "Player",
                        "position": "Pos",
                        "team": "Club",
                        "price": "£m",
                        "predicted_points": "xP",
                        "form_3gw": "Form",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No prediction data available for this gameweek.")

    with col_top_chart:
        st.subheader("📊 Top Projected Expected Points")
        if not top_df.empty:
            fig_xp = px.bar(
                top_df.head(10),
                x="web_name",
                y="predicted_points",
                color="position",
                labels={"web_name": "Player", "predicted_points": "Expected Points (xP)"},
                text="predicted_points",
                color_discrete_map={"GKP": "#eab308", "DEF": "#3b82f6", "MID": "#10b981", "FWD": "#ef4444"},
            )
            fig_xp.update_layout(
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#f8fafc"),
            )
            st.plotly_chart(fig_xp, use_container_width=True)
        else:
            st.info("No projection chart data available.")
