"""Injury & Availability Watch view for FPL Analyst dashboard."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from fpl_analyst.app.components.api_client import fetch_api


def render_injuries_view(selected_gw: Optional[int] = None) -> None:
    """Render medical room updates, suspensions, and availability doubts."""
    gw_label = f" (GW{selected_gw})" if selected_gw else ""
    st.title(f"🏥 Premier League Injury & Availability Watch{gw_label}")
    st.markdown("Live medical room updates, suspensions, and rotation risks.")

    params = {"gameweek": selected_gw} if selected_gw else None
    inj_data = fetch_api("injuries-alerts", params=params) or {}

    c_m1, c_m2, c_m3 = st.columns(3)
    with c_m1:
        st.metric("Total Flagged Players", f"{inj_data.get('total_flagged', 0)}")
    with c_m2:
        st.metric("Injured Out (🔴)", f"{len(inj_data.get('injured', []))}")
    with c_m3:
        st.metric("Doubtful / Questionable (🟡)", f"{len(inj_data.get('doubtful', []))}")

    st.markdown("---")
    flagged_list = inj_data.get("all_flagged", [])
    if flagged_list:
        inj_df = pd.DataFrame(flagged_list)
        st.dataframe(
            inj_df[["web_name", "team_name", "position", "price", "ownership_pct", "status", "chance_of_playing_next_round", "news"]].rename(
                columns={
                    "web_name": "Player",
                    "team_name": "Club",
                    "position": "Pos",
                    "price": "Price (£m)",
                    "ownership_pct": "Ownership %",
                    "status": "Status Code",
                    "chance_of_playing_next_round": "Chance to Play %",
                    "news": "Official Medical / Suspension Note",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No flagged players at this time.")
