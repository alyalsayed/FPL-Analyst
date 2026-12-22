"""Differentials Radar view for FPL Analyst dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from fpl_analyst.app.components.api_client import fetch_api


def render_differentials_view(selected_gw: int) -> None:
    """Render differential picks with low ownership and high projected xP."""
    st.title("💎 Differentials Radar (< 12% Ownership)")
    st.markdown("Uncover hidden gems with high expected points and low ownership to climb your mini-leagues.")

    diff_data = fetch_api(f"differentials/{selected_gw}", params={"max_ownership": 12.0}) or {}
    diffs = diff_data.get("differentials", [])

    if diffs:
        d_df = pd.DataFrame(diffs)
        st.dataframe(
            d_df[["web_name", "position", "team", "price", "predicted_points", "ownership_pct", "form_3gw", "fixture_difficulty", "reason"]].rename(
                columns={
                    "web_name": "Player",
                    "position": "Pos",
                    "team": "Club",
                    "price": "Price (£m)",
                    "predicted_points": "Predicted xP",
                    "ownership_pct": "Ownership %",
                    "form_3gw": "Form",
                    "fixture_difficulty": "Next FDR",
                    "reason": "AI Analysis",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        fig_diff = px.scatter(
            d_df,
            x="ownership_pct",
            y="predicted_points",
            color="position",
            text="web_name",
            title="Differentials: Ownership % vs Projected Points",
            labels={"ownership_pct": "Ownership %", "predicted_points": "Expected Points (xP)"},
        )
        fig_diff.update_traces(textposition="top center")
        st.plotly_chart(fig_diff, use_container_width=True)
    else:
        st.info("No differential picks found matching criteria.")
