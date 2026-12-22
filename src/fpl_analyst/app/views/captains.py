"""Captaincy Decision Engine view for FPL Analyst dashboard."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fpl_analyst.app.components.api_client import fetch_api


def render_captains_view(selected_gw: int) -> None:
    """Render comprehensive data-driven captain selection engine."""
    st.title(f"👑 Captaincy Decision Engine (Gameweek {selected_gw})")
    st.markdown(
        "A rigorous, data-driven captain selection system combining machine learning expected points (xP), "
        "Monte Carlo outcome distributions (floor, ceiling, return & haul probabilities), set-piece involvement, "
        "and four distinct strategic recommendation archetypes."
    )

    cap_tab_live, cap_tab_backtest = st.tabs([
        "🎯 Gameweek Selection Command",
        "📈 Historical Strategy Backtest",
    ])

    # ======================================================================= #
    # TAB 1: GAMEWEEK SELECTION COMMAND
    # ======================================================================= #
    with cap_tab_live:
        cap_data = fetch_api(f"captains/{selected_gw}", params={"n": 10}) or {}
        model_arch = cap_data.get("model_architecture", "ML Model")
        st.caption(f"Captain projections & Monte Carlo distributions powered by active model: **{model_arch}**")
        candidates = cap_data.get("candidates", [])

        if not candidates:
            st.info("No captaincy candidate data available for this gameweek.")
            return

        best_overall = cap_data.get("best_overall") or candidates[0]
        safest_pick = cap_data.get("safest_pick") or candidates[0]
        best_diff = cap_data.get("best_differential") or candidates[0]
        highest_upside = cap_data.get("highest_upside") or candidates[0]
        vice_captain = cap_data.get("recommended_vice_captain") or (candidates[1] if len(candidates) > 1 else candidates[0])

        # ── 1. Top 4 Recommendation Archetypes ─────────────────────────────
        st.subheader("🏆 Distinct Strategic Recommendations")
        st.caption("Four distinct strategic archetypes tailored to your mini-league standing and risk appetite.")

        arch_col1, arch_col2, arch_col3, arch_col4 = st.columns(4)

        with arch_col1:
            st.markdown(
                f'<div class="archetype-card archetype-best">'
                f'<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">'
                f'<span class="badge-best">🥇 BEST OVERALL</span>'
                f'<span style="font-weight: 800; color: #eab308;">{best_overall.get("captain_points_2x", 0):.1f} pts (2x)</span>'
                f'</div>'
                f'<div style="font-size: 1.25rem; font-weight: 800; color: #f8fafc;">{best_overall.get("web_name")}</div>'
                f'<div style="font-size: 0.8rem; color: #94a3b8; margin-bottom: 8px;">{best_overall.get("team")} • {best_overall.get("position")} • £{best_overall.get("price", 0):.1f}m</div>'
                f'<hr style="border: 0; border-top: 1px solid rgba(255,255,255,0.1); margin: 6px 0;">'
                f'<div style="font-size: 0.8rem;"><b>Base xP:</b> {best_overall.get("predicted_points", 0):.1f} pts</div>'
                f'<div style="font-size: 0.8rem;"><b>Range (P10–P90):</b> {best_overall.get("floor_p10", 0):.1f} – {best_overall.get("ceiling_p90", 0):.1f} pts</div>'
                f'<div style="font-size: 0.8rem;"><b>Haul Prob (10+):</b> {best_overall.get("haul_probability_pct", 0):.0f}%</div>'
                f'<div style="font-size: 0.8rem;"><b>Fixture:</b> {best_overall.get("opponent_name")} (FDR {best_overall.get("fixture_difficulty", 3):.0f})</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with arch_col2:
            st.markdown(
                f'<div class="archetype-card archetype-safe">'
                f'<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">'
                f'<span class="badge-safe">🛡️ SAFEST PICK</span>'
                f'<span style="font-weight: 800; color: #3b82f6;">{safest_pick.get("captain_points_2x", 0):.1f} pts (2x)</span>'
                f'</div>'
                f'<div style="font-size: 1.25rem; font-weight: 800; color: #f8fafc;">{safest_pick.get("web_name")}</div>'
                f'<div style="font-size: 0.8rem; color: #94a3b8; margin-bottom: 8px;">{safest_pick.get("team")} • {safest_pick.get("position")} • £{safest_pick.get("price", 0):.1f}m</div>'
                f'<hr style="border: 0; border-top: 1px solid rgba(255,255,255,0.1); margin: 6px 0;">'
                f'<div style="font-size: 0.8rem;"><b>Start Prob:</b> {safest_pick.get("start_probability_pct", 100):.0f}% ({safest_pick.get("expected_minutes", 90)}m)</div>'
                f'<div style="font-size: 0.8rem;"><b>Highest Floor (P10):</b> {safest_pick.get("floor_p10", 0):.1f} pts</div>'
                f'<div style="font-size: 0.8rem;"><b>Return Prob (6+):</b> {safest_pick.get("return_probability_pct", 0):.0f}%</div>'
                f'<div style="font-size: 0.8rem;"><b>Risk Rating:</b> {safest_pick.get("risk_level", "Low")}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with arch_col3:
            st.markdown(
                f'<div class="archetype-card archetype-diff">'
                f'<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">'
                f'<span class="badge-diff">💎 BEST DIFFERENTIAL</span>'
                f'<span style="font-weight: 800; color: #a855f7;">{best_diff.get("captain_points_2x", 0):.1f} pts (2x)</span>'
                f'</div>'
                f'<div style="font-size: 1.25rem; font-weight: 800; color: #f8fafc;">{best_diff.get("web_name")}</div>'
                f'<div style="font-size: 0.8rem; color: #94a3b8; margin-bottom: 8px;">{best_diff.get("team")} • {best_diff.get("position")} • £{best_diff.get("price", 0):.1f}m</div>'
                f'<hr style="border: 0; border-top: 1px solid rgba(255,255,255,0.1); margin: 6px 0;">'
                f'<div style="font-size: 0.8rem;"><b>Ownership:</b> <span style="color:#a855f7; font-weight:700;">{best_diff.get("ownership_pct", 0):.1f}%</span> (&lt;15%)</div>'
                f'<div style="font-size: 0.8rem;"><b>Base xP:</b> {best_diff.get("predicted_points", 0):.1f} pts</div>'
                f'<div style="font-size: 0.8rem;"><b>Haul Prob (10+):</b> {best_diff.get("haul_probability_pct", 0):.0f}%</div>'
                f'<div style="font-size: 0.8rem;"><b>Rank Upside:</b> High Leverage</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with arch_col4:
            st.markdown(
                f'<div class="archetype-card archetype-upside">'
                f'<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">'
                f'<span class="badge-upside">🚀 HIGHEST UPSIDE</span>'
                f'<span style="font-weight: 800; color: #ef4444;">{highest_upside.get("captain_points_2x", 0):.1f} pts (2x)</span>'
                f'</div>'
                f'<div style="font-size: 1.25rem; font-weight: 800; color: #f8fafc;">{highest_upside.get("web_name")}</div>'
                f'<div style="font-size: 0.8rem; color: #94a3b8; margin-bottom: 8px;">{highest_upside.get("team")} • {highest_upside.get("position")} • £{highest_upside.get("price", 0):.1f}m</div>'
                f'<hr style="border: 0; border-top: 1px solid rgba(255,255,255,0.1); margin: 6px 0;">'
                f'<div style="font-size: 0.8rem;"><b>Ceiling (P90):</b> <span style="color:#ef4444; font-weight:700;">{highest_upside.get("ceiling_p90", 0):.1f} pts</span></div>'
                f'<div style="font-size: 0.8rem;"><b>Haul Prob (10+):</b> {highest_upside.get("haul_probability_pct", 0):.0f}%</div>'
                f'<div style="font-size: 0.8rem;"><b>xGI/90:</b> {highest_upside.get("xGI_per90", 0):.2f}</div>'
                f'<div style="font-size: 0.8rem;"><b>Penalty Taker:</b> {"Yes" if highest_upside.get("is_penalty_taker") else "No"}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # ── 2. Vice-Captain Insurance Banner ───────────────────────────────
        vc_venue = "Home" if vice_captain.get("is_home") else "Away"
        st.markdown(
            f'<div class="archetype-card archetype-vc" style="margin-top: 4px;">'
            f'<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;">'
            f'<div>'
            f'<span class="badge-vc-alt">🥈 RECOMMENDED VICE-CAPTAIN</span> &nbsp;'
            f'<b style="font-size: 1.1rem; color: #f8fafc;">{vice_captain.get("web_name")}</b> ({vice_captain.get("team")} • {vice_captain.get("position")} • £{vice_captain.get("price", 0):.1f}m) — '
            f'<b>{vice_captain.get("predicted_points", 0):.1f} xP</b> ({vice_captain.get("captain_points_2x", 0):.1f} pts if activated)'
            f'</div>'
            f'<div style="font-size: 0.85rem; color: #cbd5e1;">'
            f'<b>Start Probability:</b> {vice_captain.get("start_probability_pct", 100):.0f}% ({vice_captain.get("expected_minutes", 90)} mins) | '
            f'<b>Fixture:</b> vs {vice_captain.get("opponent_name")} ({vc_venue}, FDR {vice_captain.get("fixture_difficulty", 3):.0f})'
            f'</div>'
            f'</div>'
            f'<div style="margin-top: 8px; font-size: 0.85rem; color: #94a3b8;">'
            f'💡 <b>Fixture Insurance:</b> Selected as a secure fallback with high guaranteed playing time in an independent fixture, ensuring full points protection if your captain is unexpectedly rested.'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("---")

        # ── 3. Top 10 Captain Candidates Ranking Table ─────────────────────
        st.subheader("📋 Top 10 Captain Candidates (Ranked by Expected Points)")
        st.caption(
            "Primary ranking is ordered strictly by projected Expected Points (xP). "
            "Monte Carlo simulations (4,000 runs) derive the floor (10th percentile), ceiling (90th percentile), "
            "return rate (6+ pts), and haul probability (10+ pts)."
        )

        cand_rows = []
        for idx, c in enumerate(candidates, start=1):
            set_piece_desc = []
            if c.get("is_penalty_taker"):
                set_piece_desc.append("⚽ Pens")
            if c.get("is_set_piece_taker"):
                set_piece_desc.append("🎯 FK/Corners")
            sp_label = " + ".join(set_piece_desc) if set_piece_desc else "Open Play"

            badges_str = " | ".join(c.get("category_badges", []))

            cand_rows.append({
                "Rank": f"#{idx}",
                "Player": c.get("web_name"),
                "Club": c.get("team"),
                "Pos": c.get("position"),
                "Price": f"£{c.get('price', 0):.1f}m",
                "Base xP": c.get("predicted_points", 0),
                "Captain (2x)": c.get("captain_points_2x", 0),
                "Floor (P10)": c.get("floor_p10", 0),
                "Ceiling (P90)": c.get("ceiling_p90", 0),
                "Return % (6+)": f"{c.get('return_probability_pct', 0):.0f}%",
                "Haul % (10+)": f"{c.get('haul_probability_pct', 0):.0f}%",
                "Blank % (≤3)": f"{c.get('blank_probability_pct', 0):.0f}%",
                "Exp Mins": f"{c.get('expected_minutes', 90)}m",
                "Ownership": f"{c.get('ownership_pct', 0):.1f}%",
                "Opponent": c.get("opponent_name"),
                "FDR": f"FDR {c.get('fixture_difficulty', 3):.0f}",
                "Confidence": f"{c.get('confidence_pct', 75):.0f}%",
                "Set-Pieces": sp_label,
                "Risk": c.get("risk_level", "Low"),
                "Archetype": badges_str,
            })

        cand_table_df = pd.DataFrame(cand_rows)
        st.dataframe(
            cand_table_df,
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("---")

        # ── 4. Interactive Outcome Visualizations ──────────────────────────
        st.subheader("📊 Probabilistic Outcome Distributions & Frontiers")
        chart_col1, chart_col2 = st.columns([1, 1])

        df_candidates = pd.DataFrame(candidates)

        with chart_col1:
            st.markdown("##### 📈 Expected Points with Floor & Ceiling Range")
            if (
                not df_candidates.empty
                and "ceiling_p90" in df_candidates.columns
                and "predicted_points" in df_candidates.columns
                and "floor_p10" in df_candidates.columns
            ):
                fig_range = go.Figure()

                error_high = np.maximum(0, df_candidates["ceiling_p90"] - df_candidates["predicted_points"])
                error_low = np.maximum(0, df_candidates["predicted_points"] - df_candidates["floor_p10"])

                fig_range.add_trace(go.Bar(
                    x=df_candidates["web_name"],
                    y=df_candidates["predicted_points"],
                    text=df_candidates["predicted_points"].round(1),
                    textposition="auto",
                    marker_color="#0284c7",
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=error_high,
                        arrayminus=error_low,
                        color="#f8fafc",
                        thickness=2,
                        width=6,
                    ),
                    name="Expected Points (xP)",
                ))

                fig_range.update_layout(
                    title="1-GW xP with P10 Floor & P90 Ceiling Bars",
                    xaxis_title="Candidate",
                    yaxis_title="Points (Base 1x)",
                    margin=dict(l=10, r=10, t=30, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#f8fafc"),
                )
                st.plotly_chart(fig_range, use_container_width=True)
            else:
                st.info("Simulation range data not available for plotting.")

        with chart_col2:
            st.markdown("##### 🎯 Return Probability vs Haul Probability Frontier")
            if (
                not df_candidates.empty
                and "return_probability_pct" in df_candidates.columns
                and "haul_probability_pct" in df_candidates.columns
            ):
                fig_frontier = px.scatter(
                    df_candidates,
                    x="return_probability_pct",
                    y="haul_probability_pct",
                    size="predicted_points" if "predicted_points" in df_candidates.columns else None,
                    color="risk_level" if "risk_level" in df_candidates.columns else None,
                    text="web_name" if "web_name" in df_candidates.columns else None,
                    title="Safety (P ≥ 6) vs Explosive Potential (P ≥ 10)",
                    labels={
                        "return_probability_pct": "Return Probability % (P ≥ 6)",
                        "haul_probability_pct": "Haul Probability % (P ≥ 10)",
                        "risk_level": "Risk Level",
                    },
                    color_discrete_map={"Low": "#22c55e", "Moderate": "#f59e0b", "High": "#ef4444"},
                )
                fig_frontier.update_traces(textposition="top center")
                fig_frontier.update_layout(
                    margin=dict(l=10, r=10, t=30, b=10),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#f8fafc"),
                )
                st.plotly_chart(fig_frontier, use_container_width=True)
            else:
                st.info("Probability frontier data not available for plotting.")

        st.markdown("---")

        # ── 5. Candidate Deep-Dive Tactical Dossiers ───────────────────────
        st.subheader("🔍 Deep-Dive Tactical Dossiers for Top Candidates")
        selected_candidate_names = [f"#{idx} {c['web_name']} ({c['team']} - {c['predicted_points']:.1f} xP)" for idx, c in enumerate(candidates, start=1)]
        selected_card_idx = st.selectbox("Select Candidate to Inspect:", options=list(range(len(candidates))), format_func=lambda i: selected_candidate_names[i])

        chosen = candidates[selected_card_idx]
        d_c1, d_c2 = st.columns([2, 1])

        with d_c1:
            st.markdown(
                f'<div class="transfer-box">'
                f'<h4 style="margin: 0 0 8px 0; color: #38bdf8;">{chosen["web_name"]} — {chosen["team"]} ({chosen["position"]})</h4>'
                f'<p style="margin-bottom: 12px; font-size: 0.9rem; line-height: 1.5;">{chosen["reason"]}</p>'
                f'<div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; font-size: 0.85rem;">'
                f'<div><b>Expected Minutes:</b> {chosen["expected_minutes"]} mins</div>'
                f'<div><b>Start Probability:</b> {chosen["start_probability_pct"]:.0f}%</div>'
                f'<div><b>Price:</b> £{chosen["price"]:.1f}m</div>'
                f'<div><b>xG / 90:</b> {chosen["xG_per90"]:.2f}</div>'
                f'<div><b>xA / 90:</b> {chosen["xA_per90"]:.2f}</div>'
                f'<div><b>Combined xGI / 90:</b> {chosen["xGI_per90"]:.2f}</div>'
                f'<div><b>Recent 3-GW Form:</b> {chosen["form_3gw"]:.1f} pts/gm</div>'
                f'<div><b>Fixture Difficulty:</b> FDR {chosen["fixture_difficulty"]:.0f} ({chosen["opponent_name"]})</div>'
                f'<div><b>Venue:</b> {"Home" if chosen["is_home"] else "Away"}</div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with d_c2:
            st.markdown(
                f'<div class="transfer-box">'
                f'<h5 style="margin: 0 0 8px 0; color: #22c55e;">🎲 Simulation Profile</h5>'
                f'<div style="font-size: 0.85rem; line-height: 1.8;">'
                f'• <b>Captain Return (2x):</b> {chosen["captain_points_2x"]:.1f} pts<br>'
                f'• <b>10th % Floor:</b> {chosen["floor_p10"]:.1f} pts<br>'
                f'• <b>90th % Ceiling:</b> {chosen["ceiling_p90"]:.1f} pts<br>'
                f'• <b>Blank Probability (≤3):</b> {chosen["blank_probability_pct"]:.0f}%<br>'
                f'• <b>Return Probability (≥6):</b> {chosen["return_probability_pct"]:.0f}%<br>'
                f'• <b>Haul Probability (≥10):</b> {chosen["haul_probability_pct"]:.0f}%<br>'
                f'• <b>Risk Classification:</b> {chosen["risk_level"]}'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ======================================================================= #
    # TAB 2: HISTORICAL STRATEGY BACKTEST
    # ======================================================================= #
    with cap_tab_backtest:
        st.subheader("📈 Historical Backtesting & Strategy Performance")
        st.markdown(
            "Rigorously evaluates how different captain selection policies would have performed across past gameweeks. "
            "Compare the **Machine Learning Model (Model xP)** against heuristic baselines: "
            "**Form Captain** (picking highest 3-GW form player), **Ownership Captain** (following the crowd), and the **Theoretical Max**."
        )

        b_c1, b_c2 = st.columns([1, 3])
        with b_c1:
            backtest_span = st.slider("Historical Gameweeks Range", 1, max(2, selected_gw), (1, max(1, selected_gw - 1)))
            run_backtest_btn = st.button("🚀 Run Backtest Benchmark", type="primary", use_container_width=True)

        bt_state_key = f"backtest_results_{selected_gw}_{backtest_span[0]}_{backtest_span[1]}_{model_arch}"
        if run_backtest_btn or bt_state_key in st.session_state:
            with st.spinner("Executing historical captaincy backtest..."):
                if run_backtest_btn or bt_state_key not in st.session_state:
                    b_data = fetch_api(
                        "captains/backtest/history",
                        params={"min_gw": backtest_span[0], "max_gw": backtest_span[1]},
                    ) or {}
                    st.session_state[bt_state_key] = b_data
                else:
                    b_data = st.session_state[bt_state_key]

            summary = b_data.get("summary", {})
            history_rows = b_data.get("history", [])

            if summary and history_rows:
                st.markdown("#### 🏆 Strategy Benchmark Summary")
                m_stat = summary.get("model_xp_strategy", {})
                f_stat = summary.get("form_strategy", {})
                o_stat = summary.get("ownership_strategy", {})
                max_stat = summary.get("theoretical_max", {})

                kpi_m1, kpi_m2, kpi_m3, kpi_m4 = st.columns(4)
                with kpi_m1:
                    st.metric(
                        "Model xP Total Pts",
                        f"{m_stat.get('total_points', 0):.0f} pts",
                        f"{m_stat.get('avg_points_per_gw', 0):.1f} pts/gw",
                    )
                with kpi_m2:
                    st.metric(
                        "Form Strategy Total Pts",
                        f"{f_stat.get('total_points', 0):.0f} pts",
                        f"{f_stat.get('avg_points_per_gw', 0):.1f} pts/gw",
                    )
                with kpi_m3:
                    st.metric(
                        "Ownership Strategy Total Pts",
                        f"{o_stat.get('total_points', 0):.0f} pts",
                        f"{o_stat.get('avg_points_per_gw', 0):.1f} pts/gw",
                    )
                with kpi_m4:
                    st.metric(
                        "Theoretical Perfect Captain",
                        f"{max_stat.get('total_points', 0):.0f} pts",
                        f"{max_stat.get('avg_points_per_gw', 0):.1f} pts/gw",
                    )

                st.markdown("---")
                st.markdown("#### 📊 Points per Gameweek Comparison")
                b_df = pd.DataFrame(history_rows)
                if not b_df.empty:
                    fig_b = go.Figure()
                    fig_b.add_trace(go.Bar(x=b_df["gameweek"], y=b_df["model_points"], name="Model xP Captain", marker_color="#22c55e"))
                    fig_b.add_trace(go.Bar(x=b_df["gameweek"], y=b_df["form_points"], name="Form Captain", marker_color="#38bdf8"))
                    fig_b.add_trace(go.Bar(x=b_df["gameweek"], y=b_df["ownership_points"], name="Ownership Captain", marker_color="#a855f7"))
                    fig_b.update_layout(
                        barmode="group",
                        title="Captain Points (Doubled) by Gameweek",
                        xaxis_title="Gameweek",
                        yaxis_title="Captain Points (2x)",
                        margin=dict(l=10, r=10, t=30, b=10),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#f8fafc"),
                    )
                    st.plotly_chart(fig_b, use_container_width=True)

                    st.markdown("#### 📋 Detailed Round-by-Round Log")
                    st.dataframe(
                        b_df[["gameweek", "model_captain", "model_points", "form_captain", "form_points", "ownership_captain", "ownership_points", "perfect_points"]].rename(
                            columns={
                                "gameweek": "GW",
                                "model_captain": "Model Pick",
                                "model_points": "Model Pts",
                                "form_captain": "Form Pick",
                                "form_points": "Form Pts",
                                "ownership_captain": "Popularity Pick",
                                "ownership_points": "Popularity Pts",
                                "perfect_points": "Max Possible",
                            }
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                st.info("No historical matches found in the selected range to evaluate.")
