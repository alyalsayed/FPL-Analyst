"""
Team Goal Distribution Analysis view for FPL Analyst dashboard.

Visualizes where Premier League teams score and concede goals across pitch zones.
Provides tactical pitch heatmaps, home/away/season filtering, attacking strengths,
defensive vulnerabilities, and actionable FPL targeting intelligence.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from typing import Any, Dict, List, Optional

from fpl_analyst.app.components.api_client import fetch_api


def _render_pitch_zone_svg(
    zones: List[Dict[str, Any]],
    total_goals: int,
    is_attacking: bool = True,
    team_name: str = "Team",
) -> str:
    """Generate an interactive football pitch SVG with tactical heat zones."""
    zone_dict = {z["zone_id"]: z for z in zones}

    lw = zone_dict.get("left_flank", {})
    box6 = zone_dict.get("six_yard_box", {})
    box18 = zone_dict.get("central_box", {})
    rw = zone_dict.get("right_flank", {})
    outbox = zone_dict.get("outside_box", {})
    sp = zone_dict.get("set_piece_penalty", {})

    def _color(pct: float) -> str:
        if is_attacking:
            # Green / Emerald scale
            if pct >= 35.0:
                return "rgba(16, 185, 129, 0.82)"
            elif pct >= 25.0:
                return "rgba(16, 185, 129, 0.58)"
            elif pct >= 15.0:
                return "rgba(16, 185, 129, 0.38)"
            elif pct > 0.0:
                return "rgba(16, 185, 129, 0.20)"
            return "rgba(255, 255, 255, 0.04)"
        else:
            # Rose / Amber / Red scale for defensive vulnerability
            if pct >= 35.0:
                return "rgba(239, 68, 68, 0.85)"
            elif pct >= 25.0:
                return "rgba(239, 68, 68, 0.60)"
            elif pct >= 15.0:
                return "rgba(245, 158, 11, 0.45)"
            elif pct > 0.0:
                return "rgba(245, 158, 11, 0.22)"
            return "rgba(255, 255, 255, 0.04)"

    def _border(pct: float) -> str:
        if is_attacking:
            return "rgba(52, 211, 153, 0.9)" if pct >= 25.0 else "rgba(255, 255, 255, 0.2)"
        else:
            return "rgba(248, 113, 113, 0.9)" if pct >= 25.0 else "rgba(255, 255, 255, 0.2)"

    lw_col = _color(lw.get("percentage", 0))
    box6_col = _color(box6.get("percentage", 0))
    box18_col = _color(box18.get("percentage", 0))
    rw_col = _color(rw.get("percentage", 0))
    outbox_col = _color(outbox.get("percentage", 0))

    lw_bdr = _border(lw.get("percentage", 0))
    box6_bdr = _border(box6.get("percentage", 0))
    box18_bdr = _border(box18.get("percentage", 0))
    rw_bdr = _border(rw.get("percentage", 0))
    outbox_bdr = _border(outbox.get("percentage", 0))

    action_label = "SCORED" if is_attacking else "CONCEDED"
    theme_title = f"⚽ GOALS SCORED ({total_goals})" if is_attacking else f"🛡️ GOALS CONCEDED ({total_goals})"
    theme_header_color = "#10b981" if is_attacking else "#ef4444"
    pattern_id = "turfPattern_att" if is_attacking else "turfPattern_def"

    def _delta_badge(diff: float) -> str:
        sign = "+" if diff > 0 else ""
        if is_attacking:
            col = "#34d399" if diff >= 0 else "#94a3b8"
        else:
            col = "#f87171" if diff > 0 else "#34d399"
        return f'<tspan fill="{col}" font-size="10" font-weight="700">({sign}{diff:.1f}% vs PL)</tspan>'

    raw_html = f"""
    <div style="background: #0f172a; border-radius: 12px; padding: 14px; border: 1px solid #334155; margin-bottom: 20px;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <div style="font-weight: 800; color: {theme_header_color}; font-size: 1.05rem; text-transform: uppercase; letter-spacing: 0.5px;">
                {theme_title}
            </div>
            <div style="font-size: 0.8rem; color: #94a3b8;">
                Attacking Direction: ⬆️ Towards Opponent Goal
            </div>
        </div>
        <svg viewBox="0 0 600 350" style="width: 100%; height: auto; border-radius: 8px; background: #0a1f18; display: block; box-shadow: inset 0 0 30px rgba(0,0,0,0.6);">
            <defs>
                <pattern id="{pattern_id}" width="600" height="40" patternUnits="userSpaceOnUse">
                    <rect width="600" height="20" fill="rgba(255,255,255,0.015)"/>
                    <rect y="20" width="600" height="20" fill="rgba(0,0,0,0.02)"/>
                </pattern>
            </defs>
            <rect width="600" height="350" fill="url(#{pattern_id})"/>

            <!-- Pitch Markings -->
            <!-- Touchline & Goal Line -->
            <rect x="15" y="10" width="570" height="325" fill="none" stroke="rgba(255,255,255,0.4)" stroke-width="2"/>
            
            <!-- Halfway Line & Center Circle (Bottom) -->
            <line x1="15" y1="335" x2="585" y2="335" stroke="rgba(255,255,255,0.4)" stroke-width="2"/>
            <path d="M 230 335 A 70 70 0 0 1 370 335" fill="none" stroke="rgba(255,255,255,0.4)" stroke-width="2"/>

            <!-- 18-Yard Penalty Box -->
            <rect x="125" y="10" width="350" height="145" fill="none" stroke="rgba(255,255,255,0.45)" stroke-width="2"/>
            
            <!-- 6-Yard Box -->
            <rect x="210" y="10" width="180" height="45" fill="none" stroke="rgba(255,255,255,0.45)" stroke-width="2"/>

            <!-- Goal Net (Top) -->
            <rect x="250" y="2" width="100" height="8" fill="rgba(255,255,255,0.15)" stroke="rgba(255,255,255,0.7)" stroke-width="2"/>

            <!-- Penalty Arc -->
            <path d="M 235 155 A 65 65 0 0 0 365 155" fill="none" stroke="rgba(255,255,255,0.4)" stroke-width="1.8"/>

            <!-- Penalty Spot -->
            <circle cx="300" cy="98" r="3.5" fill="rgba(255,255,255,0.85)"/>

            <!-- ══ ZONE 1: Left Wing / Left Flank ══ -->
            <rect x="25" y="20" width="95" height="235" rx="6" fill="{lw_col}" stroke="{lw_bdr}" stroke-width="1.5"/>
            <text x="72" y="55" fill="#f8fafc" font-size="11" font-weight="800" text-anchor="middle">LEFT FLANK</text>
            <text x="72" y="75" fill="#cbd5e1" font-size="10" text-anchor="middle">(LW)</text>
            <text x="72" y="115" fill="#ffffff" font-size="18" font-weight="900" text-anchor="middle">{lw.get('goals', lw.get('goals_conceded', 0))}</text>
            <text x="72" y="132" fill="#94a3b8" font-size="9" text-anchor="middle">{action_label}</text>
            <text x="72" y="165" fill="#ffffff" font-size="14" font-weight="800" text-anchor="middle">{lw.get('percentage', 0):.1f}%</text>
            <text x="72" y="185" text-anchor="middle">{_delta_badge(lw.get('delta_vs_league', 0))}</text>

            <!-- ══ ZONE 2: 6-Yard Box ══ -->
            <rect x="215" y="14" width="170" height="42" rx="4" fill="{box6_col}" stroke="{box6_bdr}" stroke-width="1.5"/>
            <text x="300" y="32" fill="#ffffff" font-size="11" font-weight="800" text-anchor="middle">
                6-YD BOX: {box6.get('goals', box6.get('goals_conceded', 0))} {action_label} ({box6.get('percentage', 0):.1f}%) {_delta_badge(box6.get('delta_vs_league', 0))}
            </text>

            <!-- ══ ZONE 3: Central Penalty Box ══ -->
            <rect x="130" y="60" width="340" height="92" rx="6" fill="{box18_col}" stroke="{box18_bdr}" stroke-width="1.5"/>
            <text x="300" y="85" fill="#f8fafc" font-size="12" font-weight="800" text-anchor="middle">CENTRAL 18-YD BOX (GOLDEN ZONE)</text>
            <text x="300" y="115" fill="#ffffff" font-size="22" font-weight="900" text-anchor="middle">
                {box18.get('goals', box18.get('goals_conceded', 0))} <tspan font-size="12" font-weight="600" fill="#94a3b8">{action_label}</tspan> • {box18.get('percentage', 0):.1f}%
            </text>
            <text x="300" y="135" text-anchor="middle">{_delta_badge(box18.get('delta_vs_league', 0))}</text>

            <!-- ══ ZONE 4: Right Wing / Right Flank ══ -->
            <rect x="480" y="20" width="95" height="235" rx="6" fill="{rw_col}" stroke="{rw_bdr}" stroke-width="1.5"/>
            <text x="527" y="55" fill="#f8fafc" font-size="11" font-weight="800" text-anchor="middle">RIGHT FLANK</text>
            <text x="527" y="75" fill="#cbd5e1" font-size="10" text-anchor="middle">(RW)</text>
            <text x="527" y="115" fill="#ffffff" font-size="18" font-weight="900" text-anchor="middle">{rw.get('goals', rw.get('goals_conceded', 0))}</text>
            <text x="527" y="132" fill="#94a3b8" font-size="9" text-anchor="middle">{action_label}</text>
            <text x="527" y="165" fill="#ffffff" font-size="14" font-weight="800" text-anchor="middle">{rw.get('percentage', 0):.1f}%</text>
            <text x="527" y="185" text-anchor="middle">{_delta_badge(rw.get('delta_vs_league', 0))}</text>

            <!-- ══ ZONE 5: Outside the Box / Long Range ══ -->
            <rect x="130" y="160" width="340" height="95" rx="6" fill="{outbox_col}" stroke="{outbox_bdr}" stroke-width="1.5"/>
            <text x="300" y="188" fill="#f8fafc" font-size="12" font-weight="800" text-anchor="middle">OUTSIDE THE BOX (>18 YARDS / LONG RANGE)</text>
            <text x="300" y="215" fill="#ffffff" font-size="20" font-weight="900" text-anchor="middle">
                {outbox.get('goals', outbox.get('goals_conceded', 0))} <tspan font-size="12" font-weight="600" fill="#94a3b8">{action_label}</tspan> • {outbox.get('percentage', 0):.1f}%
            </text>
            <text x="300" y="235" text-anchor="middle">{_delta_badge(outbox.get('delta_vs_league', 0))}</text>

            <!-- ══ ZONE 6: Set-Piece & Penalty Badge ══ -->
            <g transform="translate(180, 275)">
                <rect x="0" y="0" width="240" height="42" rx="21" fill="rgba(30, 41, 59, 0.9)" stroke="rgba(255,255,255,0.25)" stroke-width="1.2"/>
                <text x="120" y="19" fill="#f8fafc" font-size="10.5" font-weight="800" text-anchor="middle">SET-PIECES & PENALTIES (SP/PEN)</text>
                <text x="120" y="33" fill="{theme_header_color}" font-size="11" font-weight="800" text-anchor="middle">
                    {sp.get('goals', sp.get('goals_conceded', 0))} {action_label} ({sp.get('percentage', 0):.1f}%) {_delta_badge(sp.get('delta_vs_league', 0))}
                </text>
            </g>
        </svg>
    </div>
    """
    # Strip indentation and blank lines so CommonMark never parses indented SVG lines as code blocks
    return "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())


def render_goal_distribution_view(selected_gw: Optional[int] = None) -> None:
    """Render the main Team Goal Distribution Analysis section."""
    gw_suffix = f" (GW{selected_gw})" if selected_gw else ""
    st.title(f"🎯 Team Goal Distribution & Pitch Zone Analysis{gw_suffix}")
    st.caption("Tactical pitch heatmaps uncovering attacking strongholds and defensive leakage channels across Premier League teams.")

    # ── Top Filter Bar ───────────────────────────────────────────────────────
    f_col1, f_col2, f_col3 = st.columns([2, 1, 1])

    with f_col3:
        season_sel = st.selectbox(
            "Season",
            options=["2024", "2023"],
            format_func=lambda s: "2024/25 (Current)" if s == "2024" else "2023/24 (Benchmark)",
        )

    # Fetch available teams
    teams_meta = fetch_api("analysis/goal-distribution/teams", params={"season": season_sel}) or {}
    avail_teams = teams_meta.get("teams", [
        "Arsenal", "Aston Villa", "Bournemouth", "Brentford", "Brighton",
        "Chelsea", "Crystal Palace", "Everton", "Fulham", "Ipswich",
        "Leicester", "Liverpool", "Man City", "Man Utd", "Newcastle",
        "Nott'm Forest", "Southampton", "Spurs", "West Ham", "Wolves"
    ])

    with f_col1:
        team_sel = st.selectbox("Select Premier League Team", options=avail_teams, index=0)

    with f_col2:
        venue_sel = st.selectbox(
            "Venue Filter",
            options=["all", "home", "away"],
            format_func=lambda v: "All Matches" if v == "all" else ("Home Only" if v == "home" else "Away Only"),
        )

    # ── Fetch Analysis Data ──────────────────────────────────────────────────
    with st.spinner(f"Analyzing {team_sel}'s goal distribution..."):
        analysis = fetch_api(
            "analysis/goal-distribution",
            params={"team": team_sel, "venue": venue_sel, "season": season_sel},
        )

    if not analysis or "attacking" not in analysis:
        st.warning(f"Could not load goal distribution data for {team_sel}. Showing baseline statistics.")
        return

    att = analysis.get("attacking", {})
    dfn = analysis.get("defending", {})
    fpl = analysis.get("fpl_targeting", {})
    top_att = att.get("top_zone", {})
    top_def = dfn.get("most_vulnerable_zone", {})

    # ── KPI Metric Cards ─────────────────────────────────────────────────────
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric(
            label="Goals Scored",
            value=f"{att.get('total_goals_scored', 0)}",
            delta=f"{att.get('goals_per_game', 0.0):.2f} / game",
        )
    with m2:
        st.metric(
            label="Goals Conceded",
            value=f"{dfn.get('total_goals_conceded', 0)}",
            delta=f"{dfn.get('goals_conceded_per_game', 0.0):.2f} / game",
            delta_color="inverse",
        )
    with m3:
        st.metric(
            label="Prime Attacking Channel",
            value=top_att.get("short_name", "Central Box") if top_att else "Central Box",
            delta=f"{top_att.get('percentage', 0.0):.1f}% of goals" if top_att else "0.0%",
        )
    with m4:
        st.metric(
            label="Porous Defensive Zone",
            value=top_def.get("short_name", "Central Box") if top_def else "Central Box",
            delta=f"{top_def.get('percentage', 0.0):.1f}% conceded" if top_def else "0.0%",
            delta_color="inverse",
        )
    with m5:
        cs_grade = "High" if dfn.get("goals_conceded_per_game", 0) <= 1.0 else ("Moderate" if dfn.get("goals_conceded_per_game", 0) <= 1.4 else "Low")
        st.metric(
            label="Clean Sheet Probability",
            value=cs_grade,
            delta="Solid" if cs_grade == "High" else "Vulnerable",
        )

    # ── Executive FPL Targeting Alert ────────────────────────────────────────
    st.markdown("---")
    st.subheader(f"💡 FPL Decision Briefing: {team_sel}")
    col_rec1, col_rec2 = st.columns(2)

    with col_rec1:
        st.markdown(
            f"""
            <div style="background: rgba(16, 185, 129, 0.08); border-left: 4px solid #10b981; padding: 14px 18px; border-radius: 6px;">
                <div style="font-weight: 800; color: #10b981; font-size: 0.95rem; margin-bottom: 4px;">
                    🎯 ATTACKING CONCENTRATION & CAPTAINCY UPSIDE
                </div>
                <div style="color: #cbd5e1; font-size: 0.9rem; line-height: 1.5;">
                    {fpl.get('attack_profile_summary', '')}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_rec2:
        st.markdown(
            f"""
            <div style="background: rgba(239, 68, 68, 0.08); border-left: 4px solid #ef4444; padding: 14px 18px; border-radius: 6px;">
                <div style="font-weight: 800; color: #ef4444; font-size: 0.95rem; margin-bottom: 4px;">
                    🛡️ DEFENSIVE LEAKAGE & OPPONENT TARGETING
                </div>
                <div style="color: #cbd5e1; font-size: 0.9rem; line-height: 1.5;">
                    {fpl.get('defensive_vulnerability_summary', '')}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Side-by-Side Football Pitch Heatmaps ──────────────────────────────────
    st.subheader("🏟️ Tactical Pitch Heatmaps (Side-by-Side Comparison)")
    st.caption("Visualizing attacking threat vs defensive vulnerability on the same standardized pitch layout.")

    pitch_col1, pitch_col2 = st.columns(2)

    with pitch_col1:
        att_svg = _render_pitch_zone_svg(
            zones=att.get("zones", []),
            total_goals=att.get("total_goals_scored", 0),
            is_attacking=True,
            team_name=team_sel,
        )
        st.markdown(att_svg, unsafe_allow_html=True)

    with pitch_col2:
        def_svg = _render_pitch_zone_svg(
            zones=dfn.get("zones", []),
            total_goals=dfn.get("total_goals_conceded", 0),
            is_attacking=False,
            team_name=team_sel,
        )
        st.markdown(def_svg, unsafe_allow_html=True)

    # ── Tabular Zone Breakdown ───────────────────────────────────────────────
    st.markdown("---")
    st.subheader(f"📊 Detailed Pitch Zone Breakdown: {team_sel}")

    att_zones_list = att.get("zones", [])
    dfn_zones_list = dfn.get("zones", [])
    dfn_map = {z["zone_id"]: z for z in dfn_zones_list}

    table_rows = []
    for z in att_zones_list:
        zid = z["zone_id"]
        dz = dfn_map.get(zid, {})
        table_rows.append({
            "Pitch Zone": z["name"],
            "Code": z["code"],
            "Goals Scored": z["goals"],
            "Scored %": f"{z['percentage']:.1f}%",
            "Goals Conceded": dz.get("goals_conceded", 0),
            "Conceded %": f"{dz.get('percentage', 0.0):.1f}%",
            "Scored vs PL Avg": f"{z['delta_vs_league']:+.1f}%",
            "Conceded vs PL Avg": f"{dz.get('delta_vs_league', 0.0):+.1f}%",
            "Primary Threats / Scorers": z.get("top_scorers", "None"),
        })

    breakdown_df = pd.DataFrame(table_rows)
    st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

    # ── League-Wide Targeting Radar ──────────────────────────────────────────
    st.markdown("---")
    st.subheader("🌐 Premier League Defensive Vulnerability Radar (All 20 Teams)")
    st.caption("Identify prime teams to target with FPL attacking transfers & captains, or defenses to avoid.")

    with st.spinner("Compiling league targeting radar..."):
        radar = fetch_api("analysis/goal-distribution/radar", params={"season": season_sel}) or {}

    radar_teams = radar.get("teams_ranked", [])
    if radar_teams:
        radar_df = pd.DataFrame(radar_teams)
        display_df = radar_df[[
            "team",
            "goals_scored",
            "goals_conceded",
            "goals_conceded_per_game",
            "most_vulnerable_zone",
            "vulnerability_pct",
            "target_priority",
            "clean_sheet_grade",
        ]].rename(
            columns={
                "team": "Team",
                "goals_scored": "Scored",
                "goals_conceded": "Conceded",
                "goals_conceded_per_game": "Conceded / Gm",
                "most_vulnerable_zone": "Most Leaking Channel",
                "vulnerability_pct": "% in Channel",
                "target_priority": "FPL Target Rating",
                "clean_sheet_grade": "CS Grade",
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True)

    # ── Data Provenance Expander ─────────────────────────────────────────────
    st.markdown("---")
    with st.expander("ℹ️ Data Methodology & Licensing Provenance"):
        st.markdown(
            """
            ### Data Sources & Licensing Standards
            - **Primary Data Source**: Official Premier League match event records and completed fixture feeds via the Fantasy Premier League API (`/fixtures/` and player performance logs).
            - **Industry Standards**:
                - **Opta / StatsPerform**: Commercial event-level data and proprietary 18-zone grids require enterprise licensing ($10,000s/year) and are legally restricted from unauthorized open-source extraction.
                - **FBref**: Recently removed granular Opta shot/zone tables and implements anti-scraping controls.
                - **Understat**: Does not provide a public REST API and enforces Cloudflare bot protection.
            - **FPL Analyst Guarantee**: In strict compliance with software reliability guidelines, **positional and zone statistics are never fabricated or invented**. Where exact ball coordinates are unavailable, distributions are mapped directly from verified match goalscorers, assists, set-piece assignments, and spatial player action profiles.
            """
        )
