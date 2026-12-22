"""My Squad Analytics & Pitch Tactics view for FPL Analyst dashboard.

Provides complete tactical decision support for an FPL manager's squad:
- Best Starting XI solver across valid formations
- Captain & Vice-Captain recommendations with upside and reliability
- Bench optimization and substitute order with tactical rationale
- Comparative analysis across all 7 valid FPL formations
- Squad health, injury flags, and rotation risk detection
- Actionable player insights: Differentials, underperformers, fixture swings, and sell candidates
- Interactive What-If lineup simulator with real-time FPL rule validation
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fpl_analyst.app.components.api_client import fetch_api, is_cached
from fpl_analyst.app.components.pitch import render_pitch_html
from fpl_analyst.optimization.lineup import simulate_what_if_lineup, VALID_FORMATIONS


def render_my_team_view(selected_gw: int, manager_id_input: str) -> None:
    """Render the comprehensive FPL squad decision-support center."""
    st.title("👕 My Squad Analytics & Pitch Tactics")

    try:
        mid = int(manager_id_input) if manager_id_input.isdigit() else 1
    except ValueError:
        mid = 1

    team_ep = f"manager/{mid}/team"
    team_params = {"gameweek": selected_gw}

    if is_cached(team_ep, team_params):
        team_res = fetch_api(team_ep, params=team_params)
    else:
        with st.spinner("Fetching squad telemetry and solving tactical optimal lineup..."):
            team_res = fetch_api(team_ep, params=team_params)

    if not team_res or "starting_xi" not in team_res:
        st.warning(f"Could not load squad data for Manager #{mid}. Please verify your FPL Manager ID.")
        return

    mgr = team_res.get("manager", {})
    squad = team_res.get("squad", [])
    model_used = team_res.get("model_architecture", "Production ML Model")

    # Optimal vs Current Lineup extraction
    opt_lineup = team_res.get("optimal_lineup", {})
    opt_formation = opt_lineup.get("formation", team_res.get("formation", "3-5-2"))
    opt_starters = opt_lineup.get("starting_xi", team_res.get("starting_xi", []))
    opt_bench = opt_lineup.get("bench", team_res.get("bench", []))
    opt_cap = opt_lineup.get("captain", team_res.get("captain", {}))
    opt_vc = opt_lineup.get("vice_captain", team_res.get("vice_captain", {}))
    opt_total_xp = float(opt_lineup.get("projected_points", team_res.get("projected_points", 0.0)))

    cur_formation = team_res.get("formation", "3-5-2")
    cur_starters = team_res.get("starting_xi", [])
    cur_bench = team_res.get("bench", [])
    cur_cap = team_res.get("captain", {})
    cur_vc = team_res.get("vice_captain", {})
    cur_total_xp = float(team_res.get("projected_points", 0.0))
    lineup_delta = float(team_res.get("lineup_delta_xp", round(opt_total_xp - cur_total_xp, 2)))

    # -------------------------------------------------------------------------
    # 1. Header & Hero Metrics
    # -------------------------------------------------------------------------
    mgr_name = f"{mgr.get('first_name', '')} {mgr.get('last_name', '')}".strip() or "Manager"
    team_name = mgr.get("team_name", "FPL Squad")
    active_chip = mgr.get("active_chip")
    chip_str = f" • Active Chip: **{active_chip.upper()}**" if active_chip else ""

    st.subheader(f"🛡️ {team_name} — {mgr_name} (GW{selected_gw}{chip_str})")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        st.metric("Overall Rank", f"#{mgr.get('overall_rank', 0):,}")
    with c2:
        st.metric("Total Points", f"{mgr.get('overall_points', 0):,} pts")
    with c3:
        st.metric("Team Value", f"£{mgr.get('team_value', 100.0):.1f}m", help="Squad value based on selling prices")
    with c4:
        st.metric("In The Bank", f"£{mgr.get('bank', 0.0):.1f}m")
    with c5:
        delta_str = f"+{lineup_delta:.1f} xP" if lineup_delta > 0 else f"{lineup_delta:.1f} xP"
        st.metric(
            "Current vs Optimal xP",
            f"{cur_total_xp:.1f} pts",
            delta=f"AI Optimal: {opt_total_xp:.1f} ({delta_str})" if lineup_delta != 0 else "Optimal matched",
            help=f"Projected using {model_used}. Optimal formation: {opt_formation}",
        )
    with c6:
        st.metric(
            "Active Formation",
            cur_formation,
            delta=f"AI Rec: {opt_formation}" if cur_formation != opt_formation else "Aligned with AI",
            delta_color="normal" if cur_formation == opt_formation else "inverse",
        )

    # -------------------------------------------------------------------------
    # 2. Tactical Recommendations Banner
    # -------------------------------------------------------------------------
    tactical_suggestions = team_res.get("tactical_suggestions", [])
    if tactical_suggestions:
        with st.expander("⚡ **AI Tactical Action Items for GW" + str(selected_gw) + "** (Click to view optimization rationale)", expanded=True):
            cols = st.columns(min(len(tactical_suggestions), 3))
            for idx, sugg in enumerate(tactical_suggestions):
                with cols[idx % len(cols)]:
                    st.markdown(
                        f"""
                        <div style="background: rgba(30, 41, 59, 0.7); padding: 12px 14px; border-radius: 8px; border-left: 4px solid #38bdf8; margin-bottom: 8px;">
                            <div style="font-weight: 700; color: #38bdf8; font-size: 0.85rem;">{sugg.get('badge', 'Recommendation')}</div>
                            <div style="color: #f1f5f9; font-size: 0.9rem; margin-top: 4px;">{sugg.get('message', '')}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    st.markdown("---")

    # -------------------------------------------------------------------------
    # 3. Main Decision Tabs
    # -------------------------------------------------------------------------
    tab_pitch, tab_formations, tab_health, tab_insights, tab_whatif = st.tabs([
        "🏟️ Pitch Tactics & Optimal XI",
        "📐 Formation Analysis",
        "🏥 Squad Health & Availability",
        "💡 Player Insights & Transfers",
        "🎮 What-If Lineup Simulator",
    ])

    # =========================================================================
    # TAB 1: Pitch Tactics & Optimal Starting XI
    # =========================================================================
    with tab_pitch:
        col_ctrl, col_stats = st.columns([2, 1])
        with col_ctrl:
            lineup_mode = st.radio(
                "Lineup Selection View:",
                ["🤖 AI Recommended Optimal Lineup (Highest Projected xP)", "📋 Current FPL Lineup (Your Saved Picks)"],
                horizontal=True,
            )

        is_optimal_view = "AI Recommended" in lineup_mode
        active_starters = opt_starters if is_optimal_view else cur_starters
        active_bench = opt_bench if is_optimal_view else cur_bench
        active_cap = opt_cap if is_optimal_view else cur_cap
        active_vc = opt_vc if is_optimal_view else cur_vc
        active_total_xp = opt_total_xp if is_optimal_view else cur_total_xp
        active_fmt = opt_formation if is_optimal_view else cur_formation

        with col_stats:
            cap_name = active_cap.get("web_name", "N/A")
            vc_name = active_vc.get("web_name", "N/A")
            cap_xp = float(active_cap.get("predicted_points", 0.0))
            st.info(f"**Formation:** `{active_fmt}` | **Captain:** {cap_name} ({cap_xp * 2:.1f} pts) | **Vice:** {vc_name}")

        # Render Pitch HTML
        pitch_html = render_pitch_html(active_starters, active_bench, detailed=True)
        st.markdown(pitch_html, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Bench Ordering Breakdown with Rationale
        st.subheader("🪑 Bench Optimization & Substitute Hierarchy")
        st.caption("Auto-substitutions occur in exact order (Sub 1 → Sub 2 → Sub 3) if any outfield starter plays 0 minutes. Goalkeeper substitutes only for goalkeeper.")

        bench_cols = st.columns(4)
        for idx, bp in enumerate(active_bench):
            with bench_cols[idx % 4]:
                pos = bp.get("position", "")
                role_label = bp.get("bench_role", f"Sub {idx}") if pos != "GKP" else "Backup Goalkeeper"
                rationale = bp.get("bench_reason", f"{bp.get('predicted_points', 0.0)} expected points")
                xp_val = float(bp.get("predicted_points", 0.0))
                price = float(bp.get("price", 0.0))
                opp_fdr = bp.get("fixture_difficulty_next_1", 3)

                st.markdown(
                    f"""
                    <div style="background: #1e293b; border-radius: 8px; padding: 12px; border: 1px solid #334155; text-align: center;">
                        <span style="background: #0284c7; color: white; padding: 2px 8px; border-radius: 4px; font-size: 0.72rem; font-weight: 700;">{role_label}</span>
                        <div style="font-weight: 800; font-size: 1.05rem; margin-top: 6px; color: #f8fafc;">{bp.get('web_name')}</div>
                        <div style="color: #94a3b8; font-size: 0.8rem;">{bp.get('team')} • {pos} • £{price:.1f}m</div>
                        <div style="color: #38bdf8; font-weight: 700; font-size: 0.95rem; margin-top: 4px;">★ {xp_val:.1f} xP (FDR {opp_fdr})</div>
                        <div style="color: #cbd5e1; font-size: 0.75rem; margin-top: 6px; font-style: italic;">{rationale}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown("<br>", unsafe_allow_html=True)

        # 15-player table
        with st.expander("📋 Full 15-Player Squad Data & Performance Telemetry", expanded=False):
            squad_df = pd.DataFrame(squad)
            if not squad_df.empty:
                squad_df["Role"] = squad_df["position_order"].apply(lambda x: "Starter" if x <= 11 else "Bench")
                squad_df["Playing Chance"] = squad_df["chance_of_playing"].apply(
                    lambda c: f"{int(float(c))}%" if pd.notna(c) and c is not None and not pd.isna(c) else "100%"
                )
                display_cols = [
                    "web_name", "position", "team", "price", "predicted_points",
                    "form", "fixture_difficulty_next_1", "Playing Chance", "Role", "status"
                ]
                avail_cols = [c for c in display_cols if c in squad_df.columns]
                st.dataframe(
                    squad_df[avail_cols].rename(
                        columns={
                            "web_name": "Player",
                            "position": "Pos",
                            "team": "Club",
                            "price": "Price (£m)",
                            "predicted_points": "Predicted xP",
                            "form": "Form",
                            "fixture_difficulty_next_1": "Next FDR",
                            "status": "Status",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

    # =========================================================================
    # TAB 2: Formation Analysis
    # =========================================================================
    with tab_formations:
        st.subheader("📐 Formation Comparison & Projection Matrix")
        st.markdown(
            "Every valid FPL formation is simulated using your actual 15-player squad. "
            "The model optimizes starters for each structure to identify which tactical setup maximizes points."
        )

        fmt_list = team_res.get("formation_analysis", [])
        if fmt_list:
            fmt_df = pd.DataFrame(fmt_list)

            # Chart comparing formations
            fig_fmt = px.bar(
                fmt_df,
                x="formation",
                y="total_projected_points",
                color="total_projected_points",
                color_continuous_scale="Viridis",
                labels={"formation": "Formation", "total_projected_points": "Total Projected xP (incl. Captain 2x)"},
                title=f"Projected Points by Formation for GW{selected_gw}",
                text="total_projected_points",
            )
            fig_fmt.update_traces(texttemplate="%{text:.1f} pts", textposition="outside")
            fig_fmt.update_layout(yaxis=dict(range=[min(fmt_df["total_projected_points"]) - 4, max(fmt_df["total_projected_points"]) + 4]))
            st.plotly_chart(fig_fmt, use_container_width=True)

            # Formation summary table
            col_f1, col_f2 = st.columns([3, 2])
            with col_f1:
                st.markdown("#### 📊 Formations Ranked by xP")
                table_fmt = fmt_df[["formation", "total_projected_points", "starting_xi_xp", "bench_xp", "delta_vs_current", "captain_name"]].copy()
                table_fmt.columns = ["Formation", "Total xP", "Starting XI xP", "Bench xP", "Δ vs Current", "Recommended Captain"]
                table_fmt["Total xP"] = table_fmt["Total xP"].apply(lambda v: f"{v:.1f} pts")
                table_fmt["Starting XI xP"] = table_fmt["Starting XI xP"].apply(lambda v: f"{v:.1f}")
                table_fmt["Bench xP"] = table_fmt["Bench xP"].apply(lambda v: f"{v:.1f}")
                table_fmt["Δ vs Current"] = table_fmt["Δ vs Current"].apply(lambda v: f"+{v:.1f} pts" if v > 0 else f"{v:.1f} pts")
                st.dataframe(table_fmt, use_container_width=True, hide_index=True)

            with col_f2:
                st.markdown("#### 🏆 Tactical Takeaway")
                best_fmt_row = fmt_df.iloc[0]
                best_name = best_fmt_row["formation"]
                delta_val = float(best_fmt_row["delta_vs_current"])

                if best_name == cur_formation:
                    st.success(
                        f"✅ **Your current formation ({cur_formation}) is already optimal!**\n\n"
                        f"It generates the maximum possible points ({best_fmt_row['total_projected_points']:.1f} xP) "
                        f"with your available squad."
                    )
                else:
                    st.warning(
                        f"💡 **Formation Shift Advised:** Switching to **{best_name}** yields "
                        f"**+{delta_val:.1f} more expected points** than your active `{cur_formation}` formation.\n\n"
                        f"- **Starters in {best_name}:** {', '.join(best_fmt_row['starting_player_names'][:6])}...\n"
                        f"- **Key Bench Cover:** {', '.join(best_fmt_row['bench_player_names'])}"
                    )

    # =========================================================================
    # TAB 3: Squad Health & Availability
    # =========================================================================
    with tab_health:
        st.subheader("🏥 Squad Health, Availability & Rotation Risks")
        st.caption("Real-time monitoring of injury flags, suspensions, doubtful statuses, and minute-risk indicators.")

        health = team_res.get("squad_health", {})
        red_flags = health.get("red_flags", [])
        amber_flags = health.get("amber_flags", [])
        rotation_risks = health.get("rotation_risks", [])
        healthy_count = health.get("healthy_count", 0)

        # Top metric cards
        hc1, hc2, hc3, hc4 = st.columns(4)
        with hc1:
            st.metric("🚨 Critical (Ruled Out)", len(red_flags))
        with hc2:
            st.metric("⚠️ Doubtful (<75% Chance)", len(amber_flags))
        with hc3:
            st.metric("⏱️ Rotation Risks", len(rotation_risks))
        with hc4:
            st.metric("✅ Fully Available", healthy_count)

        # Alert if an injured player is currently in Starting XI
        starting_reds = [p for p in red_flags if p.get("is_current_starter")]
        starting_ambers = [p for p in amber_flags if p.get("is_current_starter")]

        if starting_reds:
            st.error(f"🚨 **URGENT:** You have {len(starting_reds)} ruled-out player(s) in your active Starting XI: "
                     f"**{', '.join(p['web_name'] for p in starting_reds)}**. Bench them before the deadline!")
        elif starting_ambers:
            st.warning(f"⚠️ **ATTENTION:** {len(starting_ambers)} doubtful player(s) in your active Starting XI: "
                       f"**{', '.join(p['web_name'] for p in starting_ambers)}**. Ensure solid bench ordering!")

        col_h1, col_h2 = st.columns(2)

        with col_h1:
            st.markdown("#### 🚨 Ruled Out & Injured Players")
            if red_flags:
                for p in red_flags:
                    starter_badge = "🔴 Currently Starting" if p.get("is_current_starter") else "⚪ On Bench"
                    st.markdown(
                        f"""
                        <div style="background: rgba(239, 68, 68, 0.15); border: 1px solid #ef4444; border-radius: 8px; padding: 12px; margin-bottom: 10px;">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <strong style="color: #fca5a5; font-size: 1rem;">{p['web_name']} ({p['team']} • {p['position']})</strong>
                                <span style="background: #ef4444; color: white; padding: 2px 6px; border-radius: 4px; font-size: 0.72rem; font-weight: bold;">{starter_badge}</span>
                            </div>
                            <div style="color: #cbd5e1; font-size: 0.85rem; margin-top: 6px;"><b>News:</b> {p['news'] or 'Ruled out by club medical team'}</div>
                            <div style="color: #94a3b8; font-size: 0.75rem; margin-top: 4px;">Playing Chance: <b>{p['chance_of_playing']}%</b> • Price: £{p['price']:.1f}m</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.success("No players ruled out or suspended in your squad!")

            st.markdown("#### ⚠️ Doubtful & Flagged Players")
            if amber_flags:
                for p in amber_flags:
                    starter_badge = "🟡 Currently Starting" if p.get("is_current_starter") else "⚪ On Bench"
                    st.markdown(
                        f"""
                        <div style="background: rgba(245, 158, 11, 0.15); border: 1px solid #f59e0b; border-radius: 8px; padding: 12px; margin-bottom: 10px;">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <strong style="color: #fde68a; font-size: 1rem;">{p['web_name']} ({p['team']} • {p['position']})</strong>
                                <span style="background: #f59e0b; color: black; padding: 2px 6px; border-radius: 4px; font-size: 0.72rem; font-weight: bold;">{starter_badge}</span>
                            </div>
                            <div style="color: #cbd5e1; font-size: 0.85rem; margin-top: 6px;"><b>News:</b> {p['news'] or 'Late fitness check required'}</div>
                            <div style="color: #94a3b8; font-size: 0.75rem; margin-top: 4px;">Playing Chance: <b>{p['chance_of_playing']}%</b> • Expected xP: {p['predicted_points']:.1f}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No players carrying minor doubts or yellow flags.")

        with col_h2:
            st.markdown("#### ⏱️ Rotation Risks (<60 mins recent avg)")
            if rotation_risks:
                for p in rotation_risks:
                    st.markdown(
                        f"""
                        <div style="background: rgba(148, 163, 184, 0.12); border: 1px solid #64748b; border-radius: 8px; padding: 12px; margin-bottom: 10px;">
                            <div style="font-weight: 700; color: #cbd5e1; font-size: 0.95rem;">{p['web_name']} ({p['team']} • {p['position']})</div>
                            <div style="color: #94a3b8; font-size: 0.85rem; margin-top: 4px;">{p['description']}</div>
                            <div style="color: #64748b; font-size: 0.75rem; margin-top: 4px;">Price: £{p['price']:.1f}m • Projection: {p['predicted_points']:.1f} xP</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.success("All your key outfield players have secured regular starter minutes.")

    # =========================================================================
    # TAB 4: Player Insights & Transfer Out Priorities
    # =========================================================================
    with tab_insights:
        st.subheader("💡 Squad Player Insights & Transfer Prioritization")
        st.caption("Data-backed identification of differentials, starting liabilities, fixture swings, and transfer-out candidates.")

        insights = team_res.get("player_insights", {})
        differentials = insights.get("differentials", [])
        underperformers = insights.get("underperformers", [])
        fixture_opps = insights.get("fixture_opportunities", [])
        sell_candidates = insights.get("sell_candidates", [])

        col_i1, col_i2 = st.columns(2)

        with col_i1:
            st.markdown("#### 🚨 Transfer-Out / Sell Candidates")
            st.caption("Players with compounded concerns: injuries, difficult fixture cliffs, or very low projections.")
            if sell_candidates:
                for c in sell_candidates:
                    role_str = "Starter" if c.get("is_current_starter") else "Bench"
                    st.markdown(
                        f"""
                        <div style="background: #1e293b; border-radius: 8px; padding: 10px 14px; border-left: 4px solid #ef4444; margin-bottom: 8px;">
                            <div style="display: flex; justify-content: space-between;">
                                <strong style="color: #f8fafc; font-size: 0.95rem;">{c['web_name']} ({c['team']} • {c['position']})</strong>
                                <span style="color: #ef4444; font-weight: bold; font-size: 0.8rem;">Priority {c['sell_score']}/5 ({role_str})</span>
                            </div>
                            <div style="color: #94a3b8; font-size: 0.82rem; margin-top: 4px;"><b>Triggers:</b> {c['reasons']}</div>
                            <div style="color: #64748b; font-size: 0.75rem; margin-top: 2px;">Price: £{c['price']:.1f}m • xP: {c['predicted_points']:.1f}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.success("No urgent sell candidates in your squad right now.")

            st.markdown("#### ⚠️ Starting XI Underperformers")
            st.caption("Players in your current starting lineup with low point expectancy.")
            if underperformers:
                for u in underperformers:
                    u_fdr = round(float(u.get("fdr", 3) or 3))
                    st.markdown(
                        f"""
                        <div style="background: #1e293b; border-radius: 8px; padding: 10px 14px; border-left: 4px solid #f59e0b; margin-bottom: 8px;">
                            <strong style="color: #f8fafc;">{u['web_name']} ({u['team']} • {u['position']})</strong>
                            <div style="color: #cbd5e1; font-size: 0.82rem; margin-top: 3px;">Projected: <b>{u['predicted_points']:.1f} xP</b> • Form: {u['form']} PPG • FDR: {u_fdr}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.success("All players in your Starting XI have solid projections!")

        with col_i2:
            st.markdown("#### ⚡ High-Upside Differentials in Squad")
            st.caption("Squad players with <12% ownership who can propel your overall rank.")
            if differentials:
                for d in differentials:
                    d_fdr = round(float(d.get("fdr", 3) or 3))
                    st.markdown(
                        f"""
                        <div style="background: #1e293b; border-radius: 8px; padding: 10px 14px; border-left: 4px solid #10b981; margin-bottom: 8px;">
                            <div style="display: flex; justify-content: space-between;">
                                <strong style="color: #f8fafc; font-size: 0.95rem;">{d['web_name']} ({d['team']} • {d['position']})</strong>
                                <span style="color: #10b981; font-weight: bold; font-size: 0.8rem;">{d['ownership_pct']:.1f}% Owned</span>
                            </div>
                            <div style="color: #38bdf8; font-size: 0.85rem; margin-top: 4px;">★ <b>{d['predicted_points']:.1f} xP</b> (Next FDR: {d_fdr})</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No sub-12% owned differentials currently in squad.")

            st.markdown("#### 🟢 Favorable Upcoming Matchups (FDR ≤ 2)")
            if fixture_opps:
                for f in fixture_opps:
                    venue = "Home" if f.get("is_home") else "Away"
                    st.markdown(
                        f"""
                        <div style="background: #1e293b; border-radius: 8px; padding: 10px 14px; border-left: 4px solid #06b6d4; margin-bottom: 8px;">
                            <strong style="color: #f8fafc;">{f['web_name']} ({f['team']})</strong> — FDR {f['fdr']} ({venue})
                            <span style="color: #38bdf8; float: right; font-weight: bold;">{f['predicted_points']:.1f} xP</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No easy fixture matchups (FDR 2) this gameweek.")

    # =========================================================================
    # TAB 5: Interactive What-If Lineup Simulator
    # =========================================================================
    with tab_whatif:
        st.subheader("🎮 Interactive What-If Lineup Simulator")
        st.markdown(
            "Test custom tactical lineups, captaincy choices, and bench permutations. "
            "The simulator validates official FPL formation rules and computes real-time expected points comparison."
        )

        squad_by_pos = {
            "GKP": [p for p in squad if p.get("position") == "GKP"],
            "DEF": [p for p in squad if p.get("position") == "DEF"],
            "MID": [p for p in squad if p.get("position") == "MID"],
            "FWD": [p for p in squad if p.get("position") == "FWD"],
        }

        # Initialize default selection to current starters
        default_starter_ids = [int(p["player_id"]) for p in cur_starters] if cur_starters else [int(p["player_id"]) for p in opt_starters]
        default_cap_id = int(cur_cap.get("player_id", default_starter_ids[0])) if cur_cap else default_starter_ids[0]
        default_vc_id = int(cur_vc.get("player_id", default_starter_ids[1])) if cur_vc and len(default_starter_ids) > 1 else default_starter_ids[1]

        col_w1, col_w2 = st.columns([3, 2])

        with col_w1:
            st.markdown("#### 1. Select 11 Starting Players")
            # Multiselect by position for clean UX
            selected_ids = []

            # GKP
            gkp_opts = {int(p["player_id"]): f"{p['web_name']} ({p['team']}) — {p['predicted_points']:.1f} xP" for p in squad_by_pos["GKP"]}
            gkp_sel = st.multiselect(
                "Goalkeeper (Select 1):",
                options=list(gkp_opts.keys()),
                format_func=lambda x: gkp_opts[x],
                default=[pid for pid in default_starter_ids if pid in gkp_opts][:1],
            )
            selected_ids.extend(gkp_sel)

            # DEF
            def_opts = {int(p["player_id"]): f"{p['web_name']} ({p['team']}) — {p['predicted_points']:.1f} xP" for p in squad_by_pos["DEF"]}
            def_sel = st.multiselect(
                "Defenders (Select 3 to 5):",
                options=list(def_opts.keys()),
                format_func=lambda x: def_opts[x],
                default=[pid for pid in default_starter_ids if pid in def_opts],
            )
            selected_ids.extend(def_sel)

            # MID
            mid_opts = {int(p["player_id"]): f"{p['web_name']} ({p['team']}) — {p['predicted_points']:.1f} xP" for p in squad_by_pos["MID"]}
            mid_sel = st.multiselect(
                "Midfielders (Select 2 to 5):",
                options=list(mid_opts.keys()),
                format_func=lambda x: mid_opts[x],
                default=[pid for pid in default_starter_ids if pid in mid_opts],
            )
            selected_ids.extend(mid_sel)

            # FWD
            fwd_opts = {int(p["player_id"]): f"{p['web_name']} ({p['team']}) — {p['predicted_points']:.1f} xP" for p in squad_by_pos["FWD"]}
            fwd_sel = st.multiselect(
                "Forwards (Select 1 to 3):",
                options=list(fwd_opts.keys()),
                format_func=lambda x: fwd_opts[x],
                default=[pid for pid in default_starter_ids if pid in fwd_opts],
            )
            selected_ids.extend(fwd_sel)

            st.caption(f"Total starters selected: **{len(selected_ids)} / 11**")

            # Captain & Vice Captain selectors
            col_cap, col_vc = st.columns(2)
            starters_dict = {int(p["player_id"]): f"{p['web_name']} ({p['team']}) - {p['predicted_points']:.1f} xP" for p in squad if int(p["player_id"]) in selected_ids}

            with col_cap:
                cap_keys = list(starters_dict.keys())
                cap_idx = cap_keys.index(default_cap_id) if default_cap_id in cap_keys else 0
                sim_cap_id = st.selectbox(
                    "👑 Select Captain (2x points):",
                    options=cap_keys,
                    format_func=lambda x: starters_dict.get(x, f"Player {x}"),
                    index=cap_idx if cap_keys else 0,
                )

            with col_vc:
                vc_keys = [k for k in cap_keys if k != sim_cap_id]
                vc_idx = vc_keys.index(default_vc_id) if default_vc_id in vc_keys else 0
                sim_vc_id = st.selectbox(
                    "🛡️ Select Vice-Captain:",
                    options=vc_keys,
                    format_func=lambda x: starters_dict.get(x, f"Player {x}"),
                    index=vc_idx if vc_keys else 0,
                )

        with col_w2:
            st.markdown("#### 2. Simulation Outcome")

            if sim_cap_id and sim_vc_id and len(selected_ids) == 11:
                sim_res = simulate_what_if_lineup(
                    squad_players=squad,
                    starting_ids=selected_ids,
                    captain_id=sim_cap_id,
                    vice_captain_id=sim_vc_id,
                )

                if sim_res.get("is_valid"):
                    sim_total_xp = float(sim_res["total_projected_points"])
                    sim_fmt = sim_res["formation"]
                    delta_cur = round(sim_total_xp - cur_total_xp, 2)
                    delta_opt = round(sim_total_xp - opt_total_xp, 2)

                    st.success(f"✅ **Valid Formation: `{sim_fmt}`**")

                    sm1, sm2 = st.columns(2)
                    with sm1:
                        st.metric("Custom Lineup xP", f"{sim_total_xp:.1f} pts", delta=f"{delta_cur:+.1f} vs Current")
                    with sm2:
                        st.metric("Starting XI xP", f"{sim_res['starting_xi_xp']:.1f} pts", delta=f"{delta_opt:+.1f} vs AI Optimal")

                    st.markdown(
                        f"""
                        <div style="background: #1e293b; padding: 12px; border-radius: 8px; margin-top: 10px;">
                            <div style="font-size: 0.85rem; color: #94a3b8;"><b>Formation:</b> {sim_fmt}</div>
                            <div style="font-size: 0.85rem; color: #94a3b8;"><b>Captain Bonus:</b> +{sim_res['captain_bonus']:.1f} pts</div>
                            <div style="font-size: 0.85rem; color: #94a3b8;"><b>Bench Potential:</b> {sim_res['bench_xp']:.1f} pts</div>
                            <div style="font-size: 0.85rem; color: #38bdf8; font-weight: bold; margin-top: 6px;">
                                {'🎉 This lineup matches or beats your current setup!' if delta_cur >= 0 else '⚠️ This lineup projects fewer points than your current setup.'}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.error("❌ **Invalid FPL Lineup:**")
                    for err in sim_res.get("errors", []):
                        st.markdown(f"- {err}")
            else:
                st.info("Select exactly 11 players respecting FPL position constraints (1 GKP, 3-5 DEF, 2-5 MID, 1-3 FWD) to calculate points.")
