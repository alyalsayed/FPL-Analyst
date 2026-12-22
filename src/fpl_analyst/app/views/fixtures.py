"""Fixture Difficulty Rating (FDR) Matrix view for FPL Analyst dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from fpl_analyst.app.components.api_client import fetch_api


def render_fixtures_view(selected_gw: int) -> None:
    """Render the 5-match fixture difficulty run for all 20 clubs."""
    st.title("📅 Fixture Difficulty Rating (FDR) Matrix")
    st.markdown("Interactive 5-match fixture run analyzer for all 20 Premier League clubs.")

    fdr_data = fetch_api("fixtures/fdr-matrix", params={"gameweek": selected_gw, "count": 5}) or {}
    teams_fdr = fdr_data.get("teams", [])

    if teams_fdr:
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            st.success("### 🟢 Top 5 Easiest Upcoming Runs")
            for t in fdr_data.get("easiest_teams", []):
                t_name = t.get("team_name", "Unknown")
                t_short = t.get("short_name") or t.get("team_short") or ""
                t_diff = float(t.get("avg_difficulty", t.get("avg_fdr", 3.0)))
                st.write(f"**{t_name}** ({t_short}): Avg Difficulty **{t_diff:.2f}**")
        with col_f2:
            st.error("### 🔴 Top 5 Hardest Upcoming Runs")
            for t in fdr_data.get("hardest_teams", []):
                t_name = t.get("team_name", "Unknown")
                t_short = t.get("short_name") or t.get("team_short") or ""
                t_diff = float(t.get("avg_difficulty", t.get("avg_fdr", 3.0)))
                st.write(f"**{t_name}** ({t_short}): Avg Difficulty **{t_diff:.2f}**")

        st.markdown("---")
        st.subheader("📋 All 20 Clubs — 5-Gameweek Schedule")

        rows = []
        for t in teams_fdr:
            t_name = t.get("team_name", "Unknown")
            t_diff = float(t.get("avg_difficulty", t.get("avg_fdr", 3.0)))
            row_dict = {"Club": t_name, "Avg FDR": t_diff}
            for f in t.get("fixtures", []):
                col_name = f"GW{f['gameweek']}"
                row_dict[col_name] = f"{f['display']} [{f['difficulty']}]"
            rows.append(row_dict)

        fdr_table_df = pd.DataFrame(rows)
        st.dataframe(fdr_table_df, use_container_width=True, hide_index=True)
    else:
        st.info("Fixture difficulty data could not be computed.")
