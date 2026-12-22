"""Multi-horizon player projections and fixture index utilities."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def build_fixture_index(
    fixtures_df: Optional[pd.DataFrame],
    teams_df: Optional[pd.DataFrame],
) -> Tuple[Dict[Tuple[int, int], List[Dict[str, Any]]], Dict[int, str], Dict[str, int]]:
    """Build fast in-memory lookup indexes for fixture events and team names/IDs.

    Returns:
        (fixture_index, team_name_map, team_id_map)
        where fixture_index is {(team_id, gameweek): [{'opponent_id', 'is_home', 'difficulty'}]}
    """
    fixture_index: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
    team_name_map: Dict[int, str] = {}
    team_id_map: Dict[str, int] = {}

    if teams_df is not None and not teams_df.empty:
        for t in teams_df.to_dict("records"):
            tid = int(t["id"])
            sname = str(t.get("short_name") or t.get("name", f"T{tid}"))
            fname = str(t.get("name", ""))
            team_name_map[tid] = sname
            team_id_map[sname] = tid
            if fname:
                team_id_map[fname] = tid

    if fixtures_df is not None and not fixtures_df.empty:
        for fix in fixtures_df.to_dict("records"):
            ev = fix.get("event")
            if ev is None or pd.isna(ev):
                continue
            try:
                g = int(ev)
                th = int(fix["team_h"])
                ta = int(fix["team_a"])
                th_diff = float(fix.get("team_h_difficulty", 3.0) or 3.0)
                ta_diff = float(fix.get("team_a_difficulty", 3.0) or 3.0)
            except (ValueError, TypeError):
                continue

            fixture_index.setdefault((th, g), []).append({
                "opponent_id": ta,
                "is_home": True,
                "difficulty": th_diff,
            })
            fixture_index.setdefault((ta, g), []).append({
                "opponent_id": th,
                "is_home": False,
                "difficulty": ta_diff,
            })

    return fixture_index, team_name_map, team_id_map


def compute_multi_gw_projection(
    player_row: Dict[str, Any] | pd.Series,
    target_gw: int = 11,
    fixtures_df: Optional[pd.DataFrame] = None,
    teams_df: Optional[pd.DataFrame] = None,
    fixture_index: Optional[Dict[Tuple[int, int], List[Dict[str, Any]]]] = None,
    team_name_map: Optional[Dict[int, str]] = None,
    team_id_map: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Calculate projected expected points over the next 1, 3, and 5 gameweeks.

    Combines:
    - Target gameweek ML prediction (1-GW xP)
    - Fixture Difficulty Ratings (FDR) over 1, 3, and 5 matches
    - Underlying form and expected minutes
    - Availability and injury risk weighting (preserving 100% for fit players)
    - Blank & Double Gameweek (BGW/DGW) awareness when fixtures_df is provided
    """
    row = dict(player_row)

    raw_xp1 = float(row.get("predicted_points", 0.0) or 0.0)

    fdr_1 = float(row.get("fixture_difficulty_next_1", 3.0) or 3.0)
    fdr_3 = float(row.get("fixture_difficulty_avg_next_3", 3.0) or 3.0)
    fdr_5 = float(row.get("fixture_difficulty_avg_next_5", 3.0) or 3.0)

    status = str(row.get("status", "a")).lower()
    chance = row.get("chance_of_playing")
    if chance is None or pd.isna(chance):
        chance = row.get("chance_of_playing_next_round")

    try:
        chance_val = float(chance) if chance is not None and pd.notna(chance) else (100.0 if status == "a" else 0.0)
    except (ValueError, TypeError):
        chance_val = 100.0 if status == "a" else 0.0

    if status in ("i", "s"):
        avail_factor = 0.0
    elif chance_val == 0.0:
        avail_factor = 0.0
    elif status == "d" or chance_val < 75:
        avail_factor = max(0.2, chance_val / 100.0)
    elif chance_val == 75:
        avail_factor = 0.8
    else:
        avail_factor = 1.0

    xp_1gw = round(max(0.0, raw_xp1 * avail_factor), 2)

    diff_mult_1 = 1.0 + (3.0 - fdr_1) * 0.12
    base_xp_per_match = (raw_xp1 / max(0.4, diff_mult_1)) if raw_xp1 > 0 else 1.0

    if fixture_index is None and fixtures_df is not None and not fixtures_df.empty:
        fixture_index, team_name_map, team_id_map = build_fixture_index(fixtures_df, teams_df)

    team_id = row.get("team_id")
    if team_id is None and team_id_map:
        team_name = row.get("team")
        if team_name:
            team_id = team_id_map.get(str(team_name))

    next_fixtures = []
    is_blank_next = False
    is_double_next = False

    if fixture_index is not None and team_id is not None:
        gw_range = list(range(target_gw, target_gw + 5))
        fdr_list = []
        for idx, g in enumerate(gw_range):
            gw_fixes = fixture_index.get((team_id, g), [])
            if not gw_fixes:
                next_fixtures.append({
                    "gw": g,
                    "opponent": "BLANK",
                    "is_home": False,
                    "difficulty": 0.0,
                    "is_blank": True,
                    "is_double": False,
                    "match_xp": 0.0,
                })
                if idx == 0:
                    is_blank_next = True
            elif len(gw_fixes) == 1:
                fix = gw_fixes[0]
                is_h = fix["is_home"]
                diff = fix["difficulty"]
                opp_id = fix["opponent_id"]
                opp_name = team_name_map.get(opp_id, f"T{opp_id}") if team_name_map else f"T{opp_id}"
                diff_mult = 1.0 + (3.0 - diff) * 0.12
                home_mult = 1.10 if is_h else 0.90
                m_xp = round(base_xp_per_match * diff_mult * home_mult * avail_factor, 1) if avail_factor > 0 else 0.0
                fdr_list.append(diff)
                next_fixtures.append({
                    "gw": g,
                    "opponent": opp_name,
                    "is_home": is_h,
                    "difficulty": diff,
                    "is_blank": False,
                    "is_double": False,
                    "match_xp": m_xp,
                })
            else:
                if idx == 0:
                    is_double_next = True
                combined_xp = 0.0
                opps = []
                for fix in gw_fixes:
                    is_h = fix["is_home"]
                    diff = fix["difficulty"]
                    opp_id = fix["opponent_id"]
                    opp_name = team_name_map.get(opp_id, f"T{opp_id}") if team_name_map else f"T{opp_id}"
                    diff_mult = 1.0 + (3.0 - diff) * 0.12
                    home_mult = 1.10 if is_h else 0.90
                    single_m_xp = (base_xp_per_match * diff_mult * home_mult * avail_factor) if avail_factor > 0 else 0.0
                    combined_xp += single_m_xp
                    fdr_list.append(diff)
                    opps.append(f"{opp_name} ({'H' if is_h else 'A'})")
                next_fixtures.append({
                    "gw": g,
                    "opponent": " + ".join(opps),
                    "is_home": False,
                    "difficulty": round(float(np.mean([fx["difficulty"] for fx in gw_fixes])), 1),
                    "is_blank": False,
                    "is_double": True,
                    "match_xp": round(combined_xp, 1),
                })

        if next_fixtures:
            if is_blank_next or avail_factor == 0.0:
                xp_1gw = 0.0
            elif is_double_next:
                xp_1gw = next_fixtures[0]["match_xp"]
            else:
                xp_1gw = round(max(0.0, raw_xp1 * avail_factor), 2)

            xp_3gw = round(xp_1gw + sum(f["match_xp"] for f in next_fixtures[1:3]), 1)
            xp_5gw = round(xp_1gw + sum(f["match_xp"] for f in next_fixtures[1:5]), 1)
            if fdr_list:
                fdr_1 = float(next_fixtures[0]["difficulty"])
                fdr_3 = round(float(np.mean(fdr_list[:3])), 2)
                fdr_5 = round(float(np.mean(fdr_list[:5])), 2)
    else:
        if avail_factor == 0.0:
            xp_1gw = 0.0
            xp_3gw = round(xp_1gw + 1.0, 1)
            xp_5gw = round(xp_1gw + 2.0, 1)
        else:
            diff_mult_3 = 1.0 + (3.0 - fdr_3) * 0.12
            diff_mult_5 = 1.0 + (3.0 - fdr_5) * 0.12
            xp_3gw = round(xp_1gw + 2 * max(0.5, base_xp_per_match * diff_mult_3 * avail_factor), 1)
            xp_5gw = round(xp_1gw + 4 * max(0.5, base_xp_per_match * diff_mult_5 * avail_factor), 1)

    return {
        "xp_1gw": xp_1gw,
        "xp_3gw": xp_3gw,
        "xp_5gw": xp_5gw,
        "fdr_1": round(fdr_1, 1),
        "fdr_3": round(fdr_3, 2),
        "fdr_5": round(fdr_5, 2),
        "avail_factor": avail_factor,
        "status": status,
        "chance_of_playing": int(chance_val),
        "next_fixtures": next_fixtures,
        "is_blank_next": is_blank_next,
        "is_double_next": is_double_next,
    }
