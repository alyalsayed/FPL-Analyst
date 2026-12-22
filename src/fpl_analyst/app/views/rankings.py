"""Position Rankings view for FPL Analyst dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from fpl_analyst.app.components.api_client import fetch_api


def render_rankings_view(selected_gw: int) -> None:
    """Render position-by-position rankings with interactive price and ownership filters."""
    st.title("🎯 Position Rankings & Advanced Filters")

    pos_tab1, pos_tab2, pos_tab3, pos_tab4 = st.tabs([
        "🧤 Goalkeepers (GKP)",
        "🛡️ Defenders (DEF)",
        "⚡ Midfielders (MID)",
        "🎯 Forwards (FWD)",
    ])

    preds_all = fetch_api(f"predictions/{selected_gw}", params={"limit": 150}) or {}
    model_arch = preds_all.get("model_architecture") or "Production ML Model"
    st.caption(f"Forecasts powered by active production model: **{model_arch}**")

    preds_list = preds_all.get("predictions", [])
    preds_df = pd.DataFrame(preds_list) if preds_list else pd.DataFrame()

    def _render_tab(pos_code: str) -> None:
        if preds_df.empty or "position" not in preds_df.columns:
            st.info("No prediction data available.")
            return

        pos_df = preds_df[preds_df["position"] == pos_code].copy()

        c_f1, c_f2, c_f3 = st.columns(3)
        with c_f1:
            max_p = st.slider(f"Max Price (£m) - {pos_code}", 4.0, 15.0, 14.5, 0.5, key=f"p_{pos_code}")
        with c_f2:
            max_own = st.slider(f"Max Ownership % - {pos_code}", 5.0, 100.0, 100.0, 5.0, key=f"o_{pos_code}")
        with c_f3:
            sort_by_metric = st.selectbox("Sort By", ["predicted_points", "form_3gw", "value_score", "price"], key=f"s_{pos_code}")

        filtered = pos_df[(pos_df["price"] <= max_p) & (pos_df["ownership_pct"] <= max_own)].copy()
        if sort_by_metric in filtered.columns:
            filtered = filtered.sort_values(sort_by_metric, ascending=False)

        cols_show = ["web_name", "team", "price", "predicted_points", "form_3gw", "fixture_difficulty_next_1", "ownership_pct", "value_score"]
        valid_cols = [c for c in cols_show if c in filtered.columns]

        st.dataframe(
            filtered[valid_cols].head(25).rename(
                columns={
                    "web_name": "Player",
                    "team": "Club",
                    "price": "Price (£m)",
                    "predicted_points": "Expected Points (xP)",
                    "form_3gw": "Recent Form",
                    "fixture_difficulty_next_1": "Next FDR",
                    "ownership_pct": "Ownership %",
                    "value_score": "Value Score",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        fig_p = px.scatter(
            filtered.head(20),
            x="price",
            y="predicted_points",
            color="form_3gw",
            text="web_name",
            title=f"Cost vs Expected Points Frontier — {pos_code}",
            labels={"price": "Price (£m)", "predicted_points": "Predicted xP", "form_3gw": "Form"},
            color_continuous_scale="Teal",
        )
        fig_p.update_traces(textposition="top center")
        st.plotly_chart(fig_p, use_container_width=True)

    with pos_tab1:
        _render_tab("GKP")
    with pos_tab2:
        _render_tab("DEF")
    with pos_tab3:
        _render_tab("MID")
    with pos_tab4:
        _render_tab("FWD")
