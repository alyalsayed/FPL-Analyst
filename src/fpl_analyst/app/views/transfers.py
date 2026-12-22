"""Transfer Advisor & Squad Replacements view for FPL Analyst dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fpl_analyst.config import TRANSFER_HIT_COST
from fpl_analyst.app.components.api_client import fetch_api, post_api
from fpl_analyst.services.fpl_service import fpl_service as service
from fpl_analyst.optimization.multi_gw_planner import MultiGWTransferPlanner
from fpl_analyst.optimization.transfers import (
    backtest_transfer_strategies,
    compute_multi_gw_projection,
    diagnose_squad_problems,
    find_dual_transfer_combos,
    find_replacement_candidates,
    get_market_transfer_targets,
    simulate_transfer_combination,
)


def _render_fixture_badge(f: dict) -> str:
    """Format single fixture as a colored mini-badge."""
    if f.get("is_blank"):
        return '<span style="background: rgba(239,68,68,0.2); color: #ef4444; border: 1px solid rgba(239,68,68,0.4); padding: 2px 6px; border-radius: 4px; font-size: 0.72rem; font-weight: 700;">BLANK</span>'
    
    diff = int(round(float(f.get("difficulty", 3))))
    venue = "H" if f.get("is_home") else "A"
    opp = f.get("opponent", "TBC")
    double_flag = " (DGW)" if f.get("is_double") else ""

    if diff <= 2:
        bg, col, bdr = "rgba(34,197,94,0.18)", "#22c55e", "rgba(34,197,94,0.4)"
    elif diff == 3:
        bg, col, bdr = "rgba(148,163,184,0.15)", "#cbd5e1", "rgba(148,163,184,0.3)"
    elif diff == 4:
        bg, col, bdr = "rgba(245,158,11,0.2)", "#f59e0b", "rgba(245,158,11,0.4)"
    else:
        bg, col, bdr = "rgba(239,68,68,0.25)", "#f87171", "rgba(239,68,68,0.5)"

    return f'<span style="background: {bg}; color: {col}; border: 1px solid {bdr}; padding: 2px 6px; border-radius: 4px; font-size: 0.72rem; font-weight: 700;">GW{f.get("gw")}: {opp} ({venue}){double_flag}</span>'


def render_transfers_view(selected_gw: int, manager_id_input: str) -> None:
    """Render the intelligent transfer recommendation engine."""
    st.title("🔄 Intelligent Transfer Recommendation Engine")
    st.markdown(
        "Data-driven transfer intelligence combining multi-horizon machine learning projections (1, 3, and 5 GWs), "
        "accurate FPL selling economics, transfer hit (-4) payback analysis, Blank/Double Gameweek awareness, "
        "and dual-move budget unlockers."
    )

    try:
        mid = int(manager_id_input) if manager_id_input.isdigit() else 1
        team_res = fetch_api(f"manager/{mid}/team", params={"gameweek": selected_gw})
    except Exception:
        team_res = None

    # Load baseline predictions & fixtures
    preds_df = service.compute_predictions(selected_gw) if service else None
    if preds_df is None:
        preds_raw = fetch_api(f"predictions/{selected_gw}", params={"limit": 600}) or {}
        preds_df = pd.DataFrame(preds_raw.get("predictions", []))

    fixtures_df = getattr(service, "fixtures_df", None)
    teams_df = getattr(service, "teams_df", None)

    # ── Master Tab Navigation ──────────────────────────────────────────────
    tab_matcher, tab_multi_gw, tab_combos, tab_simulator, tab_market, tab_backtest = st.tabs([
        "🔍 Squad Diagnostics & Replacement Matcher",
        "📅 Multi-Gameweek Transfer Planner (5 & 10 GWs)",
        "⚡ Multi-Transfer Combos & Dual Moves",
        "🧪 Live Transfer Simulator & Team Re-optimizer",
        "🌐 Market Transfer Radar (Best Buys & Sells)",
        "📈 Historical Strategy Backtest",
    ])

    squad = team_res.get("squad", []) if (team_res and "squad" in team_res) else []
    mgr_info = team_res.get("manager", {}) if team_res else {}
    default_bank = float(mgr_info.get("bank", 0.0))

    # ======================================================================= #
    # TAB 1: SQUAD DIAGNOSTICS & REPLACEMENT MATCHER
    # ======================================================================= #
    with tab_matcher:
        if squad:
            st.markdown(
                f'<div class="transfer-box">'
                f'<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;">'
                f'<div><b>Connected Team:</b> {mgr_info.get("team_name", "My Team")} ({mgr_info.get("first_name", "")} {mgr_info.get("last_name", "")}) '
                f'| <b>Overall Rank:</b> #{mgr_info.get("overall_rank", 0):,} | <b>Squad Value:</b> £{mgr_info.get("team_value", 100):.1f}m</div>'
                f'<div><span class="badge-c">GW{selected_gw} Transfer Window</span></div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                free_transfers_input = st.number_input(
                    "🎟️ Free Transfers Available",
                    min_value=0,
                    max_value=5,
                    value=1,
                    key="matcher_ft",
                    help="Official FPL rules allow rolling up to 5 free transfers.",
                )
            with c2:
                bank_override = st.number_input(
                    "💰 Money in Bank (£m)",
                    min_value=0.0,
                    max_value=15.0,
                    value=default_bank,
                    step=0.1,
                    format="%.1f",
                    key="matcher_bank",
                    help="Available cash in your bank to fund transfers.",
                )
            with c3:
                strategy_selection = st.selectbox(
                    "🎯 Priority Strategy",
                    [
                        "Expected Points Gain (Next 3 GWs)",
                        "Immediate Upside (Next 1 GW)",
                        "Best Value for Money (xP / £m)",
                        "Differential Upside (<15% Ownership)",
                        "Long-Term Run (Next 5 GWs)",
                    ],
                    index=0,
                    key="matcher_strat",
                )
            with c4:
                hit_cost_display = "0 pts" if free_transfers_input >= 1 else f"-{TRANSFER_HIT_COST} pts"
                st.metric("🛑 Next Transfer Hit", hit_cost_display)

            strategy_key_map = {
                "Expected Points Gain (Next 3 GWs)": "expected_points",
                "Immediate Upside (Next 1 GW)": "short_term",
                "Best Value for Money (xP / £m)": "value",
                "Differential Upside (<15% Ownership)": "differential",
                "Long-Term Run (Next 5 GWs)": "long_term",
            }
            chosen_strategy = strategy_key_map[strategy_selection]

            diagnosed_squad = diagnose_squad_problems(
                squad=squad,
                predictions_df=preds_df,
                target_gw=selected_gw,
                fixtures_df=fixtures_df,
                teams_df=teams_df,
            )

            st.subheader("🎯 Squad Health & Transfer-Out Urgency Diagnostics")
            st.caption(
                "Every player in your 15-man squad is analyzed for injury/suspension status, upcoming fixture difficulty runs, "
                "underlying form, real selling value, and predicted returns across 1, 3, and 5 gameweeks."
            )

            diag_rows = []
            for dp in diagnosed_squad:
                diag_rows.append({
                    "Player": dp["web_name"],
                    "Pos": dp["position"],
                    "Club": dp["team"],
                    "Current Price": f"£{dp['price']:.1f}m",
                    "Selling Price": f"£{dp.get('selling_price', dp['price']):.1f}m",
                    "Status": dp["status"].upper(),
                    "Next FDR": f"FDR {dp['fdr_1']:.0f}",
                    "Form": dp["form"],
                    "1-GW xP": dp["xp_1gw"],
                    "3-GW xP": dp["xp_3gw"],
                    "5-GW xP": dp["xp_5gw"],
                    "Urgency": dp["urgency_badge"],
                    "Reason Flags": " | ".join(dp["flags"]) if dp["flags"] else "Healthy regular starter",
                    "player_id": dp["player_id"],
                })

            diag_table_df = pd.DataFrame(diag_rows)
            st.dataframe(
                diag_table_df[["Player", "Pos", "Club", "Selling Price", "Urgency", "1-GW xP", "3-GW xP", "5-GW xP", "Next FDR", "Form", "Reason Flags"]],
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("---")
            st.subheader("🔁 Intelligent Replacement Matcher")
            st.caption("Select any player from your squad to discover position-matched, budget-compliant upgrades.")

            player_options = {
                f"{p['web_name']} ({p['position']} - {p['team']} - Sell: £{p.get('selling_price', p['price']):.1f}m) — {p['urgency_badge']}": p["player_id"]
                for p in diagnosed_squad
            }
            selected_option_label = st.selectbox(
                "Select Squad Player to Replace (Transfer Out):",
                options=list(player_options.keys()),
                index=0,
                key="rep_target_select",
            )
            target_pid = player_options[selected_option_label]
            target_outgoing = next((p for p in diagnosed_squad if p["player_id"] == target_pid), diagnosed_squad[0])

            replacements = find_replacement_candidates(
                outgoing_player=target_outgoing,
                current_squad=squad,
                bank=bank_override,
                predictions_df=preds_df,
                target_gw=selected_gw,
                sort_strategy=chosen_strategy,
                max_results=8,
                free_transfers=int(free_transfers_input),
                fixtures_df=fixtures_df,
                teams_df=teams_df,
            )

            if replacements:
                top_rep = replacements[0]

                st.markdown("#### ⚖️ Side-by-Side Tactical Comparison")

                delta_1gw_class = "transfer-delta-pos" if top_rep["gain_1gw"] >= 0 else "transfer-delta-neg"
                delta_3gw_class = "transfer-delta-pos" if top_rep["gain_3gw"] >= 0 else "transfer-delta-neg"
                delta_5gw_class = "transfer-delta-pos" if top_rep["gain_5gw"] >= 0 else "transfer-delta-neg"
                price_sign = "+" if top_rep["price_diff"] > 0 else ""
                bank_impact_label = f"Saves £{abs(top_rep['price_diff']):.1f}m" if top_rep["price_diff"] < 0 else (f"Costs £{top_rep['price_diff']:.1f}m" if top_rep["price_diff"] > 0 else "Even price")

                out_fixes_html = " ".join(_render_fixture_badge(f) for f in target_outgoing.get("next_fixtures", [])[:4]) or f"FDR {target_outgoing['fdr_1']:.0f}"
                in_fixes_html = " ".join(_render_fixture_badge(f) for f in top_rep.get("next_fixtures", [])[:4]) or f"FDR {top_rep['fdr_1']:.0f}"

                comp_html = (
                    f'<div class="transfer-box">'
                    f'<div style="display: grid; grid-template-columns: 1fr 150px 1fr; gap: 16px; align-items: center; text-align: center;">'
                    f'<div style="background: rgba(239, 68, 68, 0.1); border: 1px solid rgba(239, 68, 68, 0.3); border-radius: 10px; padding: 14px; text-align: left;">'
                    f'<div style="color: #ef4444; font-weight: 800; font-size: 0.8rem; text-transform: uppercase;">OUTGOING PLAYER</div>'
                    f'<div style="font-size: 1.3rem; font-weight: 800; color: #f8fafc; margin: 4px 0;">{target_outgoing["web_name"]}</div>'
                    f'<div style="color: #94a3b8; font-size: 0.85rem;">{target_outgoing["team"]} • {target_outgoing["position"]} • Selling: £{target_outgoing.get("selling_price", target_outgoing["price"]):.1f}m</div>'
                    f'<hr style="border: 0; border-top: 1px solid rgba(255,255,255,0.1); margin: 8px 0;">'
                    f'<div style="font-size: 0.85rem;"><b>1-GW xP:</b> {target_outgoing["xp_1gw"]:.1f} pts</div>'
                    f'<div style="font-size: 0.85rem;"><b>3-GW xP:</b> {target_outgoing["xp_3gw"]:.1f} pts</div>'
                    f'<div style="font-size: 0.85rem;"><b>5-GW xP:</b> {target_outgoing["xp_5gw"]:.1f} pts</div>'
                    f'<div style="font-size: 0.85rem; margin-top: 6px;"><b>Next Fixtures:</b><br>{out_fixes_html}</div>'
                    f'<div style="font-size: 0.85rem; margin-top: 4px;"><b>Form:</b> {target_outgoing["form"]:.1f} pts/gm</div>'
                    f'</div>'
                    f'<div>'
                    f'<div style="font-size: 1.8rem;">➡️</div>'
                    f'<div class="{delta_1gw_class}">+{top_rep["gain_1gw"]:.1f} pts (1GW)</div>'
                    f'<div class="{delta_3gw_class}">+{top_rep["gain_3gw"]:.1f} pts (3GW)</div>'
                    f'<div class="{delta_5gw_class}">+{top_rep["gain_5gw"]:.1f} pts (5GW)</div>'
                    f'<div style="margin-top: 8px; font-size: 0.8rem; color: #38bdf8; font-weight: 700;">{bank_impact_label}</div>'
                    f'<div style="font-size: 0.75rem; color: #94a3b8;">New Bank: £{top_rep["remaining_bank"]:.1f}m</div>'
                    f'<div style="margin-top: 6px;"><span class="badge-safe" style="font-size: 0.7rem;">{top_rep.get("payback_classification", "Free Transfer")}</span></div>'
                    f'</div>'
                    f'<div style="background: rgba(34, 197, 94, 0.1); border: 1px solid rgba(34, 197, 94, 0.3); border-radius: 10px; padding: 14px; text-align: left;">'
                    f'<div style="color: #22c55e; font-weight: 800; font-size: 0.8rem; text-transform: uppercase;">RECOMMENDED INCOMING</div>'
                    f'<div style="font-size: 1.3rem; font-weight: 800; color: #f8fafc; margin: 4px 0;">{top_rep["web_name"]}</div>'
                    f'<div style="color: #94a3b8; font-size: 0.85rem;">{top_rep["team"]} • {top_rep["position"]} • £{top_rep["price"]:.1f}m ({price_sign}£{top_rep["price_diff"]:.1f}m)</div>'
                    f'<hr style="border: 0; border-top: 1px solid rgba(255,255,255,0.1); margin: 8px 0;">'
                    f'<div style="font-size: 0.85rem;"><b>1-GW xP:</b> <span class="transfer-delta-pos">{top_rep["xp_1gw"]:.1f} pts</span></div>'
                    f'<div style="font-size: 0.85rem;"><b>3-GW xP:</b> <span class="transfer-delta-pos">{top_rep["xp_3gw"]:.1f} pts</span></div>'
                    f'<div style="font-size: 0.85rem;"><b>5-GW xP:</b> <span class="transfer-delta-pos">{top_rep["xp_5gw"]:.1f} pts</span></div>'
                    f'<div style="font-size: 0.85rem; margin-top: 6px;"><b>Next Fixtures:</b><br>{in_fixes_html}</div>'
                    f'<div style="font-size: 0.85rem; margin-top: 4px;"><b>Threat / Form:</b> {top_rep["xGI_per90"]:.2f} xGI/90 • {top_rep["form"]:.1f} Form</div>'
                    f'</div>'
                    f'</div>'
                    f'<div style="margin-top: 12px; padding: 10px 14px; background: rgba(56, 189, 248, 0.1); border-left: 3px solid #38bdf8; border-radius: 6px; font-size: 0.85rem;">'
                    f'<b>💡 Tactical Verdict:</b> {top_rep["rationale"]}'
                    f'</div>'
                    f'</div>'
                )
                st.markdown(comp_html, unsafe_allow_html=True)

                st.markdown("#### 📋 Top Replacement Candidates (Ranked by Strategy)")
                rep_rows = []
                for idx, r in enumerate(replacements, start=1):
                    diff_badge = "💎 Differential" if r["is_differential"] else "Standard"
                    rep_rows.append({
                        "Rank": f"#{idx}",
                        "Replacement": r["web_name"],
                        "Club": r["team"],
                        "Price": f"£{r['price']:.1f}m",
                        "Price Delta": f"{'+' if r['price_diff'] > 0 else ''}£{r['price_diff']:.1f}m",
                        "Bank Left": f"£{r['remaining_bank']:.1f}m",
                        "1-GW Gain": f"+{r['gain_1gw']:.1f} pts" if r['gain_1gw'] >= 0 else f"{r['gain_1gw']:.1f} pts",
                        "3-GW Gain": f"+{r['gain_3gw']:.1f} pts" if r['gain_3gw'] >= 0 else f"{r['gain_3gw']:.1f} pts",
                        "5-GW Gain": f"+{r['gain_5gw']:.1f} pts" if r['gain_5gw'] >= 0 else f"{r['gain_5gw']:.1f} pts",
                        "Hit Payback": r.get("payback_classification", "Free Transfer"),
                        "Form": r["form"],
                        "xGI/90": r["xGI_per90"],
                        "Ownership": f"{r['ownership_pct']:.1f}%",
                        "Profile": diff_badge,
                        "Tactical Reason": r["rationale"],
                    })

                st.dataframe(
                    pd.DataFrame(rep_rows),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.warning(
                    f"No eligible {target_outgoing['position']} replacements found within budget "
                    f"(Max Budget: £{target_outgoing.get('selling_price', target_outgoing['price']) + bank_override:.1f}m)."
                )
        else:
            st.info("Please enter your Manager ID in the sidebar to view personalized squad diagnostics and replacements.")

    # ======================================================================= #
    # TAB 2: MULTI-GAMEWEEK TRANSFER PLANNER (5 & 10 GWs)
    # ======================================================================= #
    with tab_multi_gw:
        st.subheader("📅 Multi-Gameweek Transfer Planner (Horizon Strategy)")
        st.caption(
            "Evaluates transfer decisions non-greedily across a 5-Gameweek or 10-Gameweek horizon using multi-period beam search. "
            "Optimizes transfer timing, models free-transfer accumulation (up to 5 banked FTs), accounts for fixture swings and Double/Blank GWs, "
            "and prevents unnecessary transfers when rolling provides higher expected value."
        )

        if squad:
            p_c1, p_c2, p_c3, p_c4 = st.columns(4)
            with p_c1:
                horizon_choice = st.radio(
                    "🔭 Planning Horizon",
                    [5, 10],
                    index=0,
                    horizontal=True,
                    format_func=lambda h: f"{h} Gameweeks (GW{selected_gw}–GW{selected_gw + h - 1})",
                    key="planner_horizon_choice",
                )
            with p_c2:
                planner_ft = st.number_input(
                    "🎟️ Current Free Transfers",
                    min_value=1,
                    max_value=5,
                    value=1,
                    key="planner_ft_input",
                )
            with p_c3:
                planner_bank = st.number_input(
                    "💰 Current Bank (£m)",
                    min_value=0.0,
                    max_value=15.0,
                    value=float(default_bank),
                    step=0.1,
                    format="%.1f",
                    key="planner_bank_input",
                )
            with p_c4:
                run_planner_btn = st.button(
                    "🚀 Compute Multi-Period Plan",
                    type="primary",
                    use_container_width=True,
                    key="run_multi_gw_plan_btn",
                )

            # Check cache or trigger computation
            plan_cache_key = f"multi_plan_{mid}_{selected_gw}_{horizon_choice}_{planner_ft}_{planner_bank}_{getattr(service, 'active_model_name', 'default')}"
            if run_planner_btn or plan_cache_key in st.session_state:
                if run_planner_btn or plan_cache_key not in st.session_state:
                    with st.spinner(f"Computing non-greedy transfer strategy over next {horizon_choice} Gameweeks..."):
                        plan_results = service.plan_multi_gameweek_transfers(
                            current_squad=squad,
                            bank=planner_bank,
                            free_transfers=planner_ft,
                            start_gw=selected_gw,
                            horizon=horizon_choice,
                        )
                        st.session_state[plan_cache_key] = plan_results
                else:
                    plan_results = st.session_state[plan_cache_key]

                if plan_results:
                    opt_plan = plan_results.get("optimal_plan", {})
                    pat_plan = plan_results.get("patient_plan", {})
                    agg_plan = plan_results.get("aggressive_plan", {})
                    hld_plan = plan_results.get("hold_benchmark", {})
                    gain_over_hold = plan_results.get("points_gained_over_hold", 0.0)

                    # Executive Summary Card
                    st.markdown(
                        f'<div class="transfer-box" style="border-left: 4px solid #22c55e;">'
                        f'<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">'
                        f'<span style="font-size: 1.15rem; font-weight: 800; color: #22c55e;">{opt_plan.get("strategy_badge", "🏆 OPTIMAL PLAN")}</span>'
                        f'<span style="font-size: 1.25rem; font-weight: 900; color: #f8fafc;">Total Net: {opt_plan.get("total_net_points", 0):.1f} pts '
                        f'(<span style="color: #22c55e;">+{gain_over_hold:.1f} pts vs holding</span>)</span>'
                        f'</div>'
                        f'<div style="margin: 8px 0; font-size: 0.9rem; color: #cbd5e1;"><b>📋 Executive Summary:</b> {plan_results.get("executive_summary", "")}</div>'
                        f'<div style="font-size: 0.8rem; color: #94a3b8;">'
                        f'Gameweeks: <b>GW{plan_results.get("start_gw")}–GW{plan_results.get("end_gw")}</b> | '
                        f'Total Hits Taken: <b>{opt_plan.get("total_hits_taken", 0)} (-{opt_plan.get("total_hit_penalty", 0)} pts)</b> | '
                        f'Final Bank Left: <b>£{opt_plan.get("final_bank", 0):.1f}m</b> | '
                        f'Final FTs Banked: <b>{opt_plan.get("final_free_transfers", 1)}</b>'
                        f'</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    # Multi-Strategy Comparison Selector
                    st.markdown("#### ⚖️ Strategic Archetype Comparison")
                    sc1, sc2, sc3, sc4 = st.columns(4)
                    with sc1:
                        st.metric("🏆 Optimal Plan", f"{opt_plan.get('total_net_points', 0):.1f} pts", delta=f"+{gain_over_hold:.1f} vs hold")
                    with sc2:
                        pat_adv = round(pat_plan.get("total_net_points", 0) - hld_plan.get("total_net_points", 0), 1)
                        st.metric("🛡️ Patient (0 Hits)", f"{pat_plan.get('total_net_points', 0):.1f} pts", delta=f"{'+' if pat_adv >= 0 else ''}{pat_adv:.1f} vs hold")
                    with sc3:
                        agg_adv = round(agg_plan.get("total_net_points", 0) - hld_plan.get("total_net_points", 0), 1)
                        st.metric("🚀 Aggressive", f"{agg_plan.get('total_net_points', 0):.1f} pts", delta=f"{'+' if agg_adv >= 0 else ''}{agg_adv:.1f} vs hold")
                    with sc4:
                        st.metric("⏸️ Hold Baseline", f"{hld_plan.get('total_net_points', 0):.1f} pts")

                    # Strategy view selector
                    active_strat_name = st.selectbox(
                        "Inspect Gameweek-by-Gameweek Transfer Schedule For:",
                        [
                            "🏆 Recommended Optimal Strategy",
                            "🛡️ Patient Zero-Hit Strategy",
                            "🚀 Aggressive Impact Strategy",
                            "⏸️ Hold Baseline Reference",
                        ],
                        index=0,
                        key="active_strat_select",
                    )
                    active_plan = opt_plan
                    if "Patient" in active_strat_name:
                        active_plan = pat_plan
                    elif "Aggressive" in active_strat_name:
                        active_plan = agg_plan
                    elif "Hold" in active_strat_name:
                        active_plan = hld_plan

                    # Trajectory Comparison Chart
                    st.markdown("#### 📈 Cumulative Projected Points Trajectory")
                    opt_steps = opt_plan.get("steps", [])
                    pat_steps = pat_plan.get("steps", [])
                    agg_steps = agg_plan.get("steps", [])
                    hld_steps = hld_plan.get("steps", [])

                    gws_x = [f"GW{s.get('gameweek')}" for s in opt_steps]
                    opt_cum = pd.Series([s.get("net_points", 0) for s in opt_steps]).cumsum().tolist()
                    pat_cum = pd.Series([s.get("net_points", 0) for s in pat_steps]).cumsum().tolist()
                    agg_cum = pd.Series([s.get("net_points", 0) for s in agg_steps]).cumsum().tolist()
                    hld_cum = pd.Series([s.get("net_points", 0) for s in hld_steps]).cumsum().tolist()

                    traj_fig = go.Figure()
                    traj_fig.add_trace(go.Scatter(x=gws_x, y=opt_cum, mode="lines+markers", name="Optimal Multi-Period", line=dict(color="#22c55e", width=3)))
                    traj_fig.add_trace(go.Scatter(x=gws_x, y=pat_cum, mode="lines+markers", name="Patient (Zero Hits)", line=dict(color="#38bdf8", width=2, dash="dash")))
                    traj_fig.add_trace(go.Scatter(x=gws_x, y=agg_cum, mode="lines+markers", name="Aggressive Impact", line=dict(color="#f59e0b", width=2, dash="dot")))
                    traj_fig.add_trace(go.Scatter(x=gws_x, y=hld_cum, mode="lines", name="Hold / Roll Baseline", line=dict(color="#94a3b8", width=1.5, dash="longdash")))

                    traj_fig.update_layout(
                        title=f"Cumulative Net Points Curve ({horizon_choice}-Gameweek Horizon)",
                        xaxis_title="Gameweek",
                        yaxis_title="Cumulative Net Points",
                        template="plotly_dark",
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        height=360,
                        margin=dict(l=20, r=20, t=40, b=20),
                    )
                    st.plotly_chart(traj_fig, use_container_width=True)

                    # Roadmap Table
                    st.markdown("#### 🗺️ Gameweek-by-Gameweek Transfer Action Roadmap")
                    roadmap_rows = []
                    for stp in active_plan.get("steps", []):
                        transfers = stp.get("transfers", [])
                        if not transfers:
                            t_desc = "None (Rolled Free Transfer)"
                        else:
                            t_desc = ", ".join(f"OUT: {t.get('player_out_name')} (£{t.get('player_out_price'):.1f}m) ➡️ IN: {t.get('player_in_name')} (£{t.get('player_in_price'):.1f}m)" for t in transfers)

                        hit_disp = f"-{stp.get('hit_penalty')} pts" if stp.get("hit_penalty", 0) > 0 else "0 pts"

                        roadmap_rows.append({
                            "Gameweek": f"GW{stp.get('gameweek')}",
                            "Action": stp.get("action_type"),
                            "Planned Transfers": t_desc,
                            "FT Start": stp.get("free_transfers_start"),
                            "FT Used": stp.get("free_transfers_used"),
                            "FT Banked": stp.get("free_transfers_banked"),
                            "Hit Penalty": hit_disp,
                            "Captain (xP)": f"{stp.get('captain_name')} ({stp.get('captain_xp', 0):.1f} pts)",
                            "XI xP": f"{stp.get('starting_xi_xp', 0):.1f}",
                            "Net Points": f"{stp.get('net_points', 0):.1f}",
                            "Bank Left": f"£{stp.get('bank', 0):.1f}m",
                            "Strategic Rationale": stp.get("rationale", ""),
                        })

                    st.dataframe(
                        pd.DataFrame(roadmap_rows),
                        use_container_width=True,
                        hide_index=True,
                    )
            else:
                st.info("Click 'Compute Multi-Period Plan' to calculate the optimal multi-gameweek transfer roadmap.")
        else:
            st.info("Connect an FPL Manager ID in the sidebar to generate a multi-gameweek transfer plan.")

    # ======================================================================= #
    # TAB 3: MATHEMATICAL COMBOS & DUAL MOVES
    # ======================================================================= #
    with tab_combos:
        st.subheader("⚡ Mathematical Multi-Transfer Combos & Dual Moves")
        st.caption(
            "Combines Mixed-Integer Linear Programming (PuLP) and Dual-Transfer Enabler pairing to unlock high-impact transfers."
        )

        if squad:
            st.markdown("#### 1️⃣ Dual-Transfer Enabler Pairs (Downgrade + Premium Upgrade)")
            st.caption(
                "Frequently in FPL, upgrading a key starter to an elite asset requires concurrently downgrading an expensive bench player "
                "or cold-form asset to a reliable budget enabler. Here are the top paired transfer moves for your squad:"
            )

            dual_combos = service.find_dual_transfer_combos(
                current_squad=squad,
                bank=default_bank,
                free_transfers=1,
                gameweek=selected_gw,
                limit=4,
            )

            if dual_combos:
                for c_idx, combo in enumerate(dual_combos, start=1):
                    outs_str = " + ".join(f"{p['web_name']} (£{p['price']:.1f}m)" for p in combo["transfers_out"])
                    ins_str = " + ".join(f"{p['web_name']} (£{p['price']:.1f}m, {p.get('xp_3gw', 0):.1f} xP)" for p in combo["transfers_in"])
                    hit_info = f"-{combo['hit_penalty']} pts hit" if combo["hit_penalty"] > 0 else "0 hit penalty (Free)"

                    st.markdown(
                        f'<div class="transfer-box" style="border-left: 4px solid #38bdf8; margin-bottom: 12px;">'
                        f'<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">'
                        f'<span style="font-weight: 800; font-size: 0.95rem; color: #38bdf8;">COMBO #{c_idx}: {combo["combo_type"]}</span>'
                        f'<span style="font-size: 1.15rem; font-weight: 900; color: #22c55e;">3-GW Net Gain: +{combo["net_gain_3gw"]:.1f} pts</span>'
                        f'</div>'
                        f'<div style="margin: 8px 0; font-size: 0.9rem;">'
                        f'<b>📤 SELL:</b> <span style="color: #ef4444; font-weight: 700;">{outs_str}</span> &nbsp;➡️&nbsp; '
                        f'<b>📥 BUY:</b> <span style="color: #22c55e; font-weight: 700;">{ins_str}</span>'
                        f'</div>'
                        f'<div style="font-size: 0.8rem; color: #94a3b8;">'
                        f'1-GW Net Gain: <b>+{combo["net_gain_1gw"]:.1f} pts</b> | '
                        f'5-GW Gross Gain: <b>+{combo["gain_5gw"]:.1f} pts</b> | '
                        f'Hit: <b>{hit_info}</b> | '
                        f'Remaining Bank: <b>£{combo["remaining_bank"]:.1f}m</b> | '
                        f'Payback: <b>{combo["payback"]}</b>'
                        f'</div>'
                        f'<div style="margin-top: 6px; font-size: 0.8rem; color: #cbd5e1;"><b>💡 Rationale:</b> {combo["rationale"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No dual-transfer combos generated for current budget.")

            st.markdown("---")
            st.markdown("#### 2️⃣ Integer Linear Programming Optimization (PuLP)")
            current_pids = [p["player_id"] for p in squad]
            opt_res = post_api("optimize/transfers", {
                "gameweek": selected_gw,
                "current_squad": current_pids,
                "bank": default_bank,
                "free_transfers": 1,
                "max_transfers": 3,
            })

            if opt_res and "options" in opt_res:
                options = opt_res.get("options", [])
                for opt in options:
                    num_t = opt.get("num_transfers", 1)
                    t_in = ", ".join(p.get("web_name", "") for p in opt.get("transfers_in", []))
                    t_out = ", ".join(p.get("web_name", "") for p in opt.get("transfers_out", []))
                    raw_gain = opt.get("points_gain", 0.0)

                    hits_incurred = max(0, num_t - 1)
                    hit_penalty = hits_incurred * TRANSFER_HIT_COST
                    net_gain = round(raw_gain, 2)

                    is_rec = opt.get("recommended", False)
                    badge_label = "⭐ RECOMMENDED MOVE" if is_rec else (f"OPTION ({num_t} Transfers)" if hits_incurred == 0 else f"AGGRESSIVE MOVE (-{hit_penalty} pts hit)")
                    border_color = "#22c55e" if is_rec else ("#38bdf8" if hits_incurred == 0 else "#f59e0b")

                    st.markdown(
                        f'<div class="transfer-box" style="border-left: 4px solid {border_color};">'
                        f'<div style="display: flex; justify-content: space-between; align-items: center;">'
                        f'<span style="font-weight: 800; font-size: 0.95rem; color: {border_color};">{badge_label}</span>'
                        f'<span style="font-size: 1.1rem; font-weight: 900; color: #22c55e;">Net Gain: +{net_gain:.1f} pts</span>'
                        f'</div>'
                        f'<div style="margin: 8px 0; font-size: 0.9rem;">'
                        f'<b>📥 TRANSFERS IN:</b> <span style="color: #22c55e; font-weight: 700;">{t_in}</span> &nbsp;|&nbsp; '
                        f'<b>📤 TRANSFERS OUT:</b> <span style="color: #ef4444; font-weight: 700;">{t_out}</span>'
                        f'</div>'
                        f'<div style="font-size: 0.8rem; color: #94a3b8;">'
                        f'Projected New XI Total: <b>{opt.get("new_squad_expected", 0):.1f} pts</b> | '
                        f'Transfer Hits: <b>{hits_incurred} (-{hit_penalty} pts)</b>'
                        f'</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.info("Connect an FPL Manager ID in the sidebar to evaluate mathematical transfer combinations.")

    # ======================================================================= #
    # TAB 3: LIVE TRANSFER SIMULATOR
    # ======================================================================= #
    with tab_simulator:
        st.subheader("🧪 Live Interactive Transfer Simulator")
        st.caption(
            "Test custom single or double transfers before committing them on the official FPL website. "
            "Validates official FPL budget rules, club limits, and re-optimizes your starting XI and captain."
        )

        if squad:
            sim_col1, sim_col2 = st.columns(2)

            with sim_col1:
                st.markdown("##### 📤 Step 1: Choose Outgoing Player(s)")
                sim_out_options = {f"{p['web_name']} ({p['position']} - {p['team']} - £{p['price']:.1f}m)": p["player_id"] for p in squad}
                sim_out_1_label = st.selectbox("Transfer Out #1:", options=list(sim_out_options.keys()), index=0, key="sim_out_1")
                sim_out_1_pid = sim_out_options[sim_out_1_label]
                sim_out_1_player = next(p for p in squad if p["player_id"] == sim_out_1_pid)

                enable_second_transfer = st.checkbox("Include a 2nd Transfer (Double Move)", key="sim_enable_second")
                sim_out_2_pid = None
                sim_out_2_player = None
                if enable_second_transfer:
                    remaining_squad_options = {k: v for k, v in sim_out_options.items() if v != sim_out_1_pid}
                    sim_out_2_label = st.selectbox("Transfer Out #2:", options=list(remaining_squad_options.keys()), index=0, key="sim_out_2")
                    sim_out_2_pid = remaining_squad_options[sim_out_2_label]
                    sim_out_2_player = next(p for p in squad if p["player_id"] == sim_out_2_pid)

            with sim_col2:
                st.markdown("##### 📥 Step 2: Choose Incoming Replacement(s)")

                cand_pool_1 = find_replacement_candidates(
                    outgoing_player=sim_out_1_player,
                    current_squad=squad,
                    bank=default_bank,
                    predictions_df=preds_df,
                    target_gw=selected_gw,
                    sort_strategy="expected_points",
                    max_results=12,
                    fixtures_df=fixtures_df,
                    teams_df=teams_df,
                )
                cand_map_1 = {f"{c['web_name']} ({c['team']} - £{c['price']:.1f}m - {c['gain_1gw']:+.1f} xP)": c["player_id"] for c in cand_pool_1}

                if cand_map_1:
                    sim_in_1_label = st.selectbox(f"Transfer In #1 (for {sim_out_1_player['web_name']}):", options=list(cand_map_1.keys()), index=0, key="sim_in_1")
                    sim_in_1_pid = cand_map_1[sim_in_1_label]
                else:
                    st.error(f"No affordable {sim_out_1_player['position']} replacements available.")
                    sim_in_1_pid = None

                sim_in_2_pid = None
                if enable_second_transfer and sim_out_2_player:
                    cand_pool_2 = find_replacement_candidates(
                        outgoing_player=sim_out_2_player,
                        current_squad=squad,
                        bank=default_bank,
                        predictions_df=preds_df,
                        target_gw=selected_gw,
                        sort_strategy="expected_points",
                        max_results=12,
                        fixtures_df=fixtures_df,
                        teams_df=teams_df,
                    )
                    cand_map_2 = {f"{c['web_name']} ({c['team']} - £{c['price']:.1f}m - {c['gain_1gw']:+.1f} xP)": c["player_id"] for c in cand_pool_2 if c["player_id"] != sim_in_1_pid}
                    if cand_map_2:
                        sim_in_2_label = st.selectbox(f"Transfer In #2 (for {sim_out_2_player['web_name']}):", options=list(cand_map_2.keys()), index=0, key="sim_in_2")
                        sim_in_2_pid = cand_map_2[sim_in_2_label]
                    else:
                        st.error(f"No affordable {sim_out_2_player['position']} replacements available.")

            st.markdown("<br>", unsafe_allow_html=True)
            run_sim_btn = st.button("🚀 Run Simulation & Re-Optimize Starting XI", type="primary", use_container_width=True, key="run_sim_btn")

            if run_sim_btn and sim_in_1_pid:
                outs = [sim_out_1_pid] + ([sim_out_2_pid] if (enable_second_transfer and sim_out_2_pid) else [])
                ins = [sim_in_1_pid] + ([sim_in_2_pid] if (enable_second_transfer and sim_in_2_pid) else [])

                sim_result = simulate_transfer_combination(
                    current_squad=squad,
                    transfers_out_pids=outs,
                    transfers_in_pids=ins,
                    bank=default_bank,
                    free_transfers=1,
                    predictions_df=preds_df,
                    target_gw=selected_gw,
                )

                if sim_result.get("valid"):
                    st.success("🎉 Simulation Successful! All FPL budget, club limits, and squad rules verified.")

                    k1, k2, k3, k4, k5 = st.columns(5)
                    with k1:
                        st.metric("Baseline XI xP", f"{sim_result['baseline_points']:.1f} pts")
                    with k2:
                        st.metric("Simulated XI xP", f"{sim_result['new_projected_points']:.1f} pts")
                    with k3:
                        st.metric("Gross Gain", f"+{sim_result['gross_points_gain']:.1f} pts")
                    with k4:
                        hit_val = sim_result['transfer_hit_penalty']
                        st.metric("Transfer Hit Penalty", f"-{hit_val} pts" if hit_val > 0 else "0 pts")
                    with k5:
                        net_g = sim_result['net_points_gain']
                        st.metric("Net Points Gain", f"+{net_g:.1f} pts" if net_g >= 0 else f"{net_g:.1f} pts")

                    st.markdown(
                        f'<div class="transfer-box">'
                        f'<b>Transfer Summary:</b> Replaced <span style="color:#ef4444; font-weight:700;">{", ".join(sim_result["transfers_out"])}</span> with '
                        f'<span style="color:#22c55e; font-weight:700;">{", ".join(sim_result["transfers_in"])}</span> | '
                        f'Remaining Bank: <b>£{sim_result["new_bank"]:.1f}m</b> | '
                        f'3-GW Projected Net Gain: <b>+{sim_result["gain_3gw"]:.1f} pts</b> | '
                        f'5-GW Projected Net Gain: <b>+{sim_result["gain_5gw"]:.1f} pts</b>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.error(f"❌ Transfer Constraint Error: {sim_result.get('error', 'Invalid transfer combination')}")
        else:
            st.info("Enter your Manager ID in the sidebar to simulate custom squad transfers.")

    # ======================================================================= #
    # TAB 4: MARKET TRANSFER RADAR (BEST BUYS & SELLS)
    # ======================================================================= #
    with tab_market:
        st.subheader("🌐 Global Market Transfer Radar")
        st.caption(
            "League-wide radar evaluating every player in the Premier League. "
            "Identifies top transfer-in targets, position leaders, unmissable budget enablers, and urgent sell-offs."
        )

        market_data = service.get_transfer_market_targets(gameweek=selected_gw, limit=10)

        # 1. Top 10 Overall Transfers-In
        st.markdown("#### 💎 Top 10 Transfer-In Targets (All Positions)")
        top_ins = market_data.get("top_transfers_in", [])
        if top_ins:
            in_rows = []
            for idx, p in enumerate(top_ins, start=1):
                in_rows.append({
                    "Rank": f"#{idx}",
                    "Player": p["web_name"],
                    "Pos": p["position"],
                    "Club": p["team"],
                    "Price": f"£{p['price']:.1f}m",
                    "1-GW xP": p["xp_1gw"],
                    "3-GW xP": p["xp_3gw"],
                    "5-GW xP": p["xp_5gw"],
                    "Value (xP/£m)": p["value_3gw"],
                    "xGI/90": p["xGI_per90"],
                    "Form": p["form"],
                    "Ownership": f"{p['ownership_pct']:.1f}%",
                    "Tactical Rationale": p["rationale"],
                })
            st.dataframe(pd.DataFrame(in_rows), use_container_width=True, hide_index=True)

        # 2. Position Breakdown & Budget Enablers in Columns
        st.markdown("---")
        rad_col1, rad_col2 = st.columns(2)

        with rad_col1:
            st.markdown("#### 🏷️ Unmissable Budget Enablers (≤ £4.7m DEF / ≤ £5.6m MID)")
            enablers = market_data.get("budget_enablers", [])
            if enablers:
                e_rows = []
                for p in enablers:
                    e_rows.append({
                        "Player": p["web_name"],
                        "Pos": p["position"],
                        "Club": p["team"],
                        "Price": f"£{p['price']:.1f}m",
                        "3-GW xP": p["xp_3gw"],
                        "Value": p["value_3gw"],
                        "FDR (3GW)": f"{p['fdr_3']:.1f}",
                        "Form": p["form"],
                    })
                st.dataframe(pd.DataFrame(e_rows), use_container_width=True, hide_index=True)

        with rad_col2:
            st.markdown("#### 🚨 Top Transfer-Out Candidates (Sell Urgency)")
            top_outs = market_data.get("top_transfers_out", [])
            if top_outs:
                out_rows = []
                for p in top_outs:
                    out_rows.append({
                        "Player": p["web_name"],
                        "Pos": p["position"],
                        "Club": p["team"],
                        "Price": f"£{p['price']:.1f}m",
                        "Ownership": f"{p['ownership_pct']:.1f}%",
                        "Urgency Score": f"{p['urgency_score']}/5",
                        "Reason to Sell": p.get("sell_rationale", "Declining returns"),
                    })
                st.dataframe(pd.DataFrame(out_rows), use_container_width=True, hide_index=True)

    # ======================================================================= #
    # TAB 5: HISTORICAL TRANSFER STRATEGY BACKTEST
    # ======================================================================= #
    with tab_backtest:
        st.subheader("📈 Historical Transfer Strategy Backtesting")
        st.caption(
            "Empirical backtest evaluating actual historical points yielded by following: "
            "(1) Model xP Transfers vs (2) Form-Based Transfers vs (3) Rolling/Holding Squad."
        )

        b_btn = st.button("🔄 Run Historical Transfer Backtest", key="run_transfer_backtest_btn")

        bt_cache_key = f"transfer_backtest_data_{selected_gw}_{getattr(service, 'active_model_name', 'default')}"
        if b_btn or bt_cache_key in st.session_state:
            if b_btn:
                with st.spinner("Executing historical transfer backtest over completed gameweeks..."):
                    bt_res = service.backtest_transfer_strategies(min_gw=1)
                    st.session_state[bt_cache_key] = bt_res
            else:
                bt_res = st.session_state[bt_cache_key]

            if bt_res and bt_res.get("history"):
                m_st = bt_res.get("model_strategy", {})
                f_st = bt_res.get("form_strategy", {})
                h_st = bt_res.get("hold_strategy", {})

                # Headline KPI metrics
                k1, k2, k3, k4, k5 = st.columns(5)
                with k1:
                    st.metric("Gameweeks Evaluated", f"{bt_res.get('gameweeks_evaluated', 0)}")
                with k2:
                    st.metric("Model xP Total Pts", f"{m_st.get('total_points', 0):.1f}")
                with k3:
                    st.metric("Form Strategy Pts", f"{f_st.get('total_points', 0):.1f}")
                with k4:
                    adv = bt_res.get("model_net_advantage_pts", 0)
                    st.metric("Model Advantage vs Hold", f"+{adv:.1f} pts" if adv >= 0 else f"{adv:.1f} pts")
                with k5:
                    st.metric("Model Win Rate", f"{bt_res.get('model_win_rate_pct', 0):.1f}%")

                # Cumulative trajectory chart
                hist_items = bt_res.get("history", [])
                gws_x = [h["gameweek"] for h in hist_items]
                m_cum = pd.Series([h["model_points"] for h in hist_items]).cumsum().tolist()
                f_cum = pd.Series([h["form_points"] for h in hist_items]).cumsum().tolist()
                h_cum = pd.Series([h["baseline_hold_points"] for h in hist_items]).cumsum().tolist()

                fig = go.Figure()
                fig.add_trace(go.Scatter(x=gws_x, y=m_cum, mode="lines+markers", name="Model xP Transfer", line=dict(color="#22c55e", width=3)))
                fig.add_trace(go.Scatter(x=gws_x, y=f_cum, mode="lines+markers", name="Form-Based Transfer", line=dict(color="#38bdf8", width=2, dash="dash")))
                fig.add_trace(go.Scatter(x=gws_x, y=h_cum, mode="lines", name="Hold / Roll Baseline", line=dict(color="#94a3b8", width=2, dash="dot")))

                fig.update_layout(
                    title="Cumulative Points Yield Across Historical Gameweeks",
                    xaxis_title="Gameweek",
                    yaxis_title="Cumulative Points",
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=350,
                    margin=dict(l=20, r=20, t=40, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)

                # Gameweek ledger
                st.markdown("##### 📜 Gameweek-by-Gameweek Performance Ledger")
                ledger_rows = []
                for h in hist_items:
                    ledger_rows.append({
                        "Gameweek": f"GW{h['gameweek']}",
                        "Model Transfer In": h["model_transfer_in"],
                        "Model Actual Pts": h["model_points"],
                        "Form Transfer In": h["form_transfer_in"],
                        "Form Actual Pts": h["form_points"],
                        "Hold Baseline Pts": h["baseline_hold_points"],
                        "Model Net Gain": f"+{h['model_net_gain']:.1f}" if h['model_net_gain'] >= 0 else f"{h['model_net_gain']:.1f}",
                    })
                st.dataframe(pd.DataFrame(ledger_rows), use_container_width=True, hide_index=True)
            else:
                st.info("Insufficient historical fixture data to compute transfer backtest.")
        else:
            st.info("Click 'Run Historical Transfer Backtest' to benchmark transfer decision models.")
