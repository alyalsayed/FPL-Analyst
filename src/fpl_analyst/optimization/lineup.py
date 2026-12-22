"""FPL Squad Lineup, Formation Analysis, and Decision-Support Module.

Provides comprehensive tactical decision support for an FPL manager's squad:
1. Optimal Starting XI solver across all valid FPL formations.
2. Full 7-formation comparative analysis with projected points and lineup deltas.
3. Optimal Captain and Vice-Captain selection with reliability, haul potential, and upside.
4. Intelligent Bench Ordering (GKP + Sub 1-2-3) based on return potential and appearance probability.
5. Squad Health & Availability categorization (Red flags, Amber flags, Rotation risks).
6. Player Insights: Differentials, Starting Underperformers, Fixture Swings, and Transfer-Out candidates.
7. What-If Lineup Simulation with instant constraint validation and delta comparison.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from fpl_analyst.config import VALID_FORMATIONS
from fpl_analyst.utils.helpers import safe_float, safe_int

logger = logging.getLogger(__name__)

_safe_float = safe_float
_safe_int = safe_int


def _parse_formation_str(formation: str) -> Tuple[int, int, int]:
    """Parse 'D-M-F' string into (def_count, mid_count, fwd_count)."""
    parts = formation.split("-")
    if len(parts) == 3:
        try:
            return int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            pass
    return 3, 5, 2


def _safe_chance(chance_val: Any) -> int:
    """Safely parse chance of playing [0, 100], defaulting to 100 on None/NaN."""
    if chance_val is None or pd.isna(chance_val):
        return 100
    try:
        f = float(chance_val)
        if pd.isna(f):
            return 100
        return max(0, min(100, int(f)))
    except (ValueError, TypeError):
        return 100


def _get_player_effective_xp(p: Dict[str, Any]) -> float:
    """Calculate availability-adjusted expected points for lineup optimization."""
    base_xp = _safe_float(p.get("predicted_points", 0.0), 0.0)
    chance = _safe_chance(p.get("chance_of_playing"))
    status = str(p.get("status", "a")).lower()

    if status in ("i", "s") or chance == 0:
        return 0.0
    avail = chance / 100.0
    return round(base_xp * avail, 3)


def evaluate_formation(
    squad_players: List[Dict[str, Any]],
    formation: str,
) -> Dict[str, Any]:
    """Evaluate a specific FPL formation for the given squad.

    Selects the highest effective-xP players for the formation and orders the bench.
    """
    def_req, mid_req, fwd_req = _parse_formation_str(formation)

    gkps = [p for p in squad_players if p.get("position") == "GKP"]
    defs = [p for p in squad_players if p.get("position") == "DEF"]
    mids = [p for p in squad_players if p.get("position") == "MID"]
    fwds = [p for p in squad_players if p.get("position") == "FWD"]

    # Sort each position group by effective xP descending, with raw xP as tiebreaker
    sort_key = lambda x: (_get_player_effective_xp(x), float(x.get("predicted_points", 0.0) or 0.0))

    sorted_gkps = sorted(gkps, key=sort_key, reverse=True)
    sorted_defs = sorted(defs, key=sort_key, reverse=True)
    sorted_mids = sorted(mids, key=sort_key, reverse=True)
    sorted_fwds = sorted(fwds, key=sort_key, reverse=True)

    # Starters for this formation
    start_gkps = sorted_gkps[:1]
    start_defs = sorted_defs[:def_req]
    start_mids = sorted_mids[:mid_req]
    start_fwds = sorted_fwds[:fwd_req]

    starting_xi = start_gkps + start_defs + start_mids + start_fwds

    # Bench for this formation
    bench_gkp = sorted_gkps[1:]
    bench_defs = sorted_defs[def_req:]
    bench_mids = sorted_mids[mid_req:]
    bench_fwds = sorted_fwds[fwd_req:]

    bench_outfield = bench_defs + bench_mids + bench_fwds
    # Order outfield bench by effective xP descending
    bench_outfield_sorted = sorted(bench_outfield, key=sort_key, reverse=True)

    ordered_bench = bench_gkp + bench_outfield_sorted

    # Select captain and vice captain from starting XI
    # Captain: highest raw predicted points among starters
    sorted_xi_xp = sorted(starting_xi, key=lambda p: float(p.get("predicted_points", 0.0) or 0.0), reverse=True)
    captain = sorted_xi_xp[0] if sorted_xi_xp else {}

    # Vice Captain: highest xP player with high availability (>=75%) other than captain
    safe_candidates = [
        p for p in sorted_xi_xp
        if p.get("player_id") != captain.get("player_id")
        and str(p.get("status", "a")).lower() not in ("i", "s")
        and _safe_chance(p.get("chance_of_playing")) >= 75
    ]
    vice_captain = safe_candidates[0] if safe_candidates else (sorted_xi_xp[1] if len(sorted_xi_xp) > 1 else {})

    starter_xp = sum(float(p.get("predicted_points", 0.0) or 0.0) for p in starting_xi)
    cap_bonus = float(captain.get("predicted_points", 0.0) or 0.0) if captain else 0.0
    total_xp = round(starter_xp + cap_bonus, 2)
    bench_xp = round(sum(float(p.get("predicted_points", 0.0) or 0.0) for p in ordered_bench), 2)

    return {
        "formation": formation,
        "is_valid": len(starting_xi) == 11,
        "starting_xi": starting_xi,
        "bench": ordered_bench,
        "captain": captain,
        "vice_captain": vice_captain,
        "starting_xi_xp": round(starter_xp, 2),
        "bench_xp": bench_xp,
        "captain_bonus": round(cap_bonus, 2),
        "total_projected_points": total_xp,
    }


def analyze_all_formations(
    squad_players: List[Dict[str, Any]],
    current_lineup_xp: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Evaluate and compare all 7 standard FPL formations for the squad."""
    results = []
    base_xp = current_lineup_xp if current_lineup_xp is not None else 0.0

    for fmt in VALID_FORMATIONS:
        eval_res = evaluate_formation(squad_players, fmt)
        delta = round(eval_res["total_projected_points"] - base_xp, 2) if base_xp > 0 else 0.0
        results.append({
            "formation": fmt,
            "starting_xi_xp": eval_res["starting_xi_xp"],
            "bench_xp": eval_res["bench_xp"],
            "total_projected_points": eval_res["total_projected_points"],
            "delta_vs_current": delta,
            "captain_name": eval_res["captain"].get("web_name", "N/A"),
            "starters_count": len(eval_res["starting_xi"]),
            "starting_player_names": [p.get("web_name", "") for p in eval_res["starting_xi"]],
            "bench_player_names": [p.get("web_name", "") for p in eval_res["bench"]],
        })

    # Sort formations by total projected points descending
    results.sort(key=lambda x: x["total_projected_points"], reverse=True)
    return results


def optimize_squad_lineup(
    squad_players: List[Dict[str, Any]],
    current_picks: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Calculate the global optimal Starting XI, Bench, and tactical recommendations.

    Compares all valid FPL formations and returns the highest projected points lineup,
    complete bench ordering with rationale, captaincy analysis, squad health flags,
    and actionable player insights.
    """
    if not squad_players:
        return {}

    # 1. Evaluate all valid formations
    formation_evals = [evaluate_formation(squad_players, fmt) for fmt in VALID_FORMATIONS]
    # Filter valid solutions and sort descending by total projected points
    valid_evals = [e for e in formation_evals if e["is_valid"]]
    if not valid_evals:
        # Fallback to 3-5-2
        best_eval = evaluate_formation(squad_players, "3-5-2")
    else:
        best_eval = max(valid_evals, key=lambda e: e["total_projected_points"])

    best_starting_xi = best_eval["starting_xi"]
    best_bench = best_eval["bench"]
    best_formation = best_eval["formation"]
    best_captain = best_eval["captain"]
    best_vice_captain = best_eval["vice_captain"]

    # 2. Assign structured roles & badges to optimal starters and bench
    optimal_starters_enriched = []
    for p in best_starting_xi:
        p_copy = dict(p)
        p_copy["is_captain"] = bool(p.get("player_id") == best_captain.get("player_id"))
        p_copy["is_vice_captain"] = bool(p.get("player_id") == best_vice_captain.get("player_id"))
        p_copy["multiplier"] = 2 if p_copy["is_captain"] else 1
        p_copy["role"] = "Starter"
        optimal_starters_enriched.append(p_copy)

    # 3. Enrich bench with order & tactical rationale
    bench_enriched = []
    outfield_sub_idx = 1
    for p in best_bench:
        p_copy = dict(p)
        p_copy["is_captain"] = False
        p_copy["is_vice_captain"] = False
        p_copy["multiplier"] = 1
        pos = p_copy.get("position", "")

        if pos == "GKP":
            p_copy["bench_order"] = 0
            p_copy["bench_role"] = "Backup Goalkeeper"
            p_copy["bench_reason"] = "Substituted only if starting goalkeeper plays 0 minutes"
        else:
            p_copy["bench_order"] = outfield_sub_idx
            p_copy["bench_role"] = f"Sub {outfield_sub_idx}"
            xp_val = float(p_copy.get("predicted_points", 0.0) or 0.0)
            if outfield_sub_idx == 1:
                p_copy["bench_reason"] = f"Primary Sub: Highest expected returns ({xp_val:.1f} xP) if a starter rests"
            elif outfield_sub_idx == 2:
                p_copy["bench_reason"] = f"Secondary Cover ({xp_val:.1f} xP)"
            else:
                p_copy["bench_reason"] = f"Emergency Cover ({xp_val:.1f} xP)"
            outfield_sub_idx += 1
        bench_enriched.append(p_copy)

    # 4. Calculate Current Lineup stats if picks provided
    current_starters = [p for p in squad_players if p.get("position_order", 99) <= 11]
    current_bench = [p for p in squad_players if p.get("position_order", 99) > 11]
    current_cap = next((p for p in squad_players if p.get("is_captain")), current_starters[0] if current_starters else {})
    current_vc = next((p for p in squad_players if p.get("is_vice_captain")), current_starters[1] if len(current_starters) > 1 else {})

    current_starter_xp = sum(float(p.get("predicted_points", 0.0) or 0.0) for p in current_starters)
    current_cap_bonus = float(current_cap.get("predicted_points", 0.0) or 0.0) if current_cap else 0.0
    current_total_xp = round(current_starter_xp + current_cap_bonus, 2)
    current_bench_xp = round(sum(float(p.get("predicted_points", 0.0) or 0.0) for p in current_bench), 2)

    # Current formation
    pos_counts = {"DEF": 0, "MID": 0, "FWD": 0}
    for p in current_starters:
        pos = p.get("position")
        if pos in pos_counts:
            pos_counts[pos] += 1
    current_formation = f"{pos_counts['DEF']}-{pos_counts['MID']}-{pos_counts['FWD']}"

    # Overall delta
    lineup_gain = round(best_eval["total_projected_points"] - current_total_xp, 2)

    # 5. Formation comparison table
    formation_comparison = analyze_all_formations(squad_players, current_lineup_xp=current_total_xp)

    # 6. Squad Health Evaluation
    squad_health = evaluate_squad_health(squad_players, current_starters=current_starters)

    # 7. Player Insights
    player_insights = generate_squad_insights(squad_players, current_starters=current_starters)

    # 8. Specific Tactical Recommendations / Swaps
    tactical_suggestions = []
    # Check captaincy improvement
    if best_captain.get("player_id") != current_cap.get("player_id"):
        cap_diff = round(float(best_captain.get("predicted_points", 0.0)) - float(current_cap.get("predicted_points", 0.0)), 2)
        if cap_diff > 0.0:
            tactical_suggestions.append({
                "type": "CAPTAIN_CHANGE",
                "badge": "👑 Captaincy Upgrade",
                "message": f"Switch captain from {current_cap.get('web_name')} to {best_captain.get('web_name')} (+{cap_diff:.1f} pts expected)",
                "player_in": best_captain.get("web_name"),
                "player_out": current_cap.get("web_name"),
                "gain": cap_diff,
            })

    # Check starter/bench swaps between optimal and current
    current_starter_ids = {p.get("player_id") for p in current_starters}
    optimal_starter_ids = {p.get("player_id") for p in best_starting_xi}

    players_to_start = [p for p in best_starting_xi if p.get("player_id") not in current_starter_ids]
    players_to_bench = [p for p in current_starters if p.get("player_id") not in optimal_starter_ids]

    for p_in in players_to_start:
        # Find matching player to bench with lowest xP
        p_in_xp = float(p_in.get("predicted_points", 0.0) or 0.0)
        p_out = min(players_to_bench, key=lambda x: float(x.get("predicted_points", 0.0) or 0.0)) if players_to_bench else None
        p_out_name = p_out.get("web_name") if p_out else "Bench player"
        p_out_xp = float(p_out.get("predicted_points", 0.0) or 0.0) if p_out else 0.0
        gain = round(p_in_xp - p_out_xp, 2)

        tactical_suggestions.append({
            "type": "LINEUP_SWAP",
            "badge": "🔄 Lineup Optimization",
            "message": f"Promote {p_in.get('web_name')} ({p_in.get('position')}, {p_in_xp:.1f} xP) into Starting XI over {p_out_name} ({p_out_xp:.1f} xP)",
            "player_in": p_in.get("web_name"),
            "player_out": p_out_name,
            "gain": gain,
        })

    # Check formation shift
    if best_formation != current_formation:
        tactical_suggestions.append({
            "type": "FORMATION_CHANGE",
            "badge": "📐 Tactical Formation Shift",
            "message": f"Change active formation from {current_formation} to {best_formation} (+{lineup_gain:.1f} total team xP)",
            "player_in": best_formation,
            "player_out": current_formation,
            "gain": lineup_gain,
        })

    return {
        "optimal_formation": best_formation,
        "optimal_starting_xi": optimal_starters_enriched,
        "optimal_bench": bench_enriched,
        "optimal_captain": best_captain,
        "optimal_vice_captain": best_vice_captain,
        "optimal_starting_xi_xp": best_eval["starting_xi_xp"],
        "optimal_bench_xp": best_eval["bench_xp"],
        "optimal_total_projected_points": best_eval["total_projected_points"],
        "current_formation": current_formation,
        "current_starting_xi": current_starters,
        "current_bench": current_bench,
        "current_captain": current_cap,
        "current_vice_captain": current_vc,
        "current_starting_xi_xp": round(current_starter_xp, 2),
        "current_bench_xp": current_bench_xp,
        "current_total_projected_points": current_total_xp,
        "lineup_delta_xp": lineup_gain,
        "formation_analysis": formation_comparison,
        "squad_health": squad_health,
        "player_insights": player_insights,
        "tactical_suggestions": tactical_suggestions,
    }


def evaluate_squad_health(
    squad_players: List[Dict[str, Any]],
    current_starters: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Categorize squad availability, injuries, suspensions, and rotation risks."""
    starter_ids = {p.get("player_id") for p in current_starters} if current_starters else set()

    red_flags = []       # Ruled Out or 0% chance
    amber_flags = []     # Doubtful 25-75%
    rotation_risks = []  # Fit but low minutes / bench risk
    healthy_players = []

    for p in squad_players:
        pid = p.get("player_id")
        status = str(p.get("status", "a")).lower()
        chance = _safe_chance(p.get("chance_of_playing"))
        news = str(p.get("news", "") or "") if not pd.isna(p.get("news", "")) else ""
        avg_mins = _safe_float(p.get("avg_minutes_3", 90.0), 90.0)
        is_starter = pid in starter_ids

        p_info = {
            "player_id": pid,
            "web_name": p.get("web_name", ""),
            "team": p.get("team", ""),
            "position": p.get("position", ""),
            "status": status,
            "chance_of_playing": chance,
            "news": news,
            "avg_minutes": round(avg_mins, 1),
            "is_current_starter": is_starter,
            "price": _safe_float(p.get("price", 0.0), 0.0),
            "predicted_points": _safe_float(p.get("predicted_points", 0.0), 0.0),
        }

        if status in ("i", "s") or chance == 0:
            p_info["urgency"] = "Critical"
            p_info["flag_badge"] = "🚨 OUT"
            p_info["description"] = news if news else ("Suspended" if status == "s" else "Injured / Ruled Out")
            red_flags.append(p_info)
        elif status == "d" or chance < 75:
            p_info["urgency"] = "High"
            p_info["flag_badge"] = f"⚠️ {chance}% CHANCE"
            p_info["description"] = news if news else f"Questionable ({chance}% chance of playing)"
            amber_flags.append(p_info)
        elif avg_mins < 60.0 and p_info["price"] >= 5.0:
            p_info["urgency"] = "Moderate"
            p_info["flag_badge"] = "⏱️ ROTATION RISK"
            p_info["description"] = f"Averaging only {avg_mins:.0f} mins per match recently"
            rotation_risks.append(p_info)
        else:
            healthy_players.append(p_info)

    return {
        "red_flags": red_flags,
        "amber_flags": amber_flags,
        "rotation_risks": rotation_risks,
        "healthy_count": len(healthy_players),
        "total_flagged": len(red_flags) + len(amber_flags) + len(rotation_risks),
    }


def generate_squad_insights(
    squad_players: List[Dict[str, Any]],
    current_starters: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Generate actionable tactical insights: differentials, underperformers, fixture opportunities, and sell candidates."""
    starter_ids = {p.get("player_id") for p in current_starters} if current_starters else set()

    differentials = []
    underperformers = []
    fixture_opportunities = []
    sell_candidates = []

    for p in squad_players:
        pid = p.get("player_id")
        w_name = p.get("web_name", "")
        xp = _safe_float(p.get("predicted_points", 0.0), 0.0)
        fdr = _safe_float(p.get("fixture_difficulty_next_1", 3), 3.0)
        form = _safe_float(p.get("form", 0.0), 0.0)
        price = _safe_float(p.get("price", 0.0), 0.0)
        ownership = _safe_float(p.get("selected_by_percent", 15.0), 15.0)
        status = str(p.get("status", "a")).lower()
        chance = _safe_chance(p.get("chance_of_playing"))
        is_starter = pid in starter_ids

        # 1. Differentials: ownership < 12% and good projection or easy fixture
        if ownership < 12.0 and (xp >= 3.8 or (fdr <= 2 and xp >= 3.0)):
            differentials.append({
                "web_name": w_name,
                "team": p.get("team", ""),
                "position": p.get("position", ""),
                "ownership_pct": ownership,
                "predicted_points": xp,
                "fdr": fdr,
                "tag": "High-Upside Differential",
            })

        # 2. Starting Underperformers: currently starting but low xP or bad form
        if is_starter and (xp < 3.0 or form < 2.5) and status == "a":
            underperformers.append({
                "web_name": w_name,
                "team": p.get("team", ""),
                "position": p.get("position", ""),
                "predicted_points": xp,
                "form": form,
                "fdr": fdr,
                "tag": "Low Return Threat",
            })

        # 3. Fixture Opportunities: easy next match (FDR <= 2)
        if fdr <= 2 and status == "a":
            fixture_opportunities.append({
                "web_name": w_name,
                "team": p.get("team", ""),
                "position": p.get("position", ""),
                "fdr": _safe_int(fdr, 2),
                "is_home": bool(p.get("is_home_next", 0)),
                "predicted_points": xp,
            })

        # 4. Sell Candidates: combining injury/doubt, tough fixture (FDR >= 4), or very low xP
        sell_score = 0
        reasons = []
        if status in ("i", "s") or chance == 0:
            sell_score += 4
            reasons.append("Ruled out")
        elif status == "d" or chance < 75:
            sell_score += 2
            reasons.append(f"Doubtful ({chance}%)")

        if fdr >= 4.0:
            sell_score += 2
            reasons.append(f"Tough fixture (FDR {_safe_int(fdr, 4)})")

        if xp < 2.5:
            sell_score += 2
            reasons.append(f"Low xP ({xp:.1f})")

        if form < 2.0 and price >= 6.0:
            sell_score += 1
            reasons.append(f"Poor form ({form:.1f})")

        if sell_score >= 3:
            sell_candidates.append({
                "web_name": w_name,
                "team": p.get("team", ""),
                "position": p.get("position", ""),
                "price": price,
                "predicted_points": xp,
                "sell_score": sell_score,
                "reasons": ", ".join(reasons),
                "is_current_starter": is_starter,
            })

    # Sort each list logically
    differentials.sort(key=lambda x: x["predicted_points"], reverse=True)
    underperformers.sort(key=lambda x: x["predicted_points"])
    fixture_opportunities.sort(key=lambda x: x["predicted_points"], reverse=True)
    sell_candidates.sort(key=lambda x: x["sell_score"], reverse=True)

    return {
        "differentials": differentials[:5],
        "underperformers": underperformers[:5],
        "fixture_opportunities": fixture_opportunities[:5],
        "sell_candidates": sell_candidates[:5],
    }

    return {
        "differentials": differentials[:5],
        "underperformers": underperformers[:5],
        "fixture_opportunities": fixture_opportunities[:5],
        "sell_candidates": sell_candidates[:5],
    }


def simulate_what_if_lineup(
    squad_players: List[Dict[str, Any]],
    starting_ids: List[int],
    captain_id: int,
    vice_captain_id: int,
) -> Dict[str, Any]:
    """Validate and score a custom user-selected lineup from the squad.

    Checks standard FPL rules:
    - Exactly 11 starting players.
    - Exactly 1 starting GKP.
    - Between 3 and 5 DEF.
    - Between 2 and 5 MID.
    - Between 1 and 3 FWD.
    - Captain and Vice-Captain are starters and distinct.
    """
    player_map = {int(p["player_id"]): p for p in squad_players}
    selected_set = set(starting_ids)

    # 1. Validation
    errors = []
    if len(selected_set) != 11:
        errors.append(f"Must select exactly 11 starting players (currently selected {len(selected_set)}).")

    starters = [player_map[pid] for pid in selected_set if pid in player_map]
    if len(starters) != len(selected_set):
        errors.append("One or more selected player IDs are not in the squad.")

    gkp_count = sum(1 for p in starters if p.get("position") == "GKP")
    def_count = sum(1 for p in starters if p.get("position") == "DEF")
    mid_count = sum(1 for p in starters if p.get("position") == "MID")
    fwd_count = sum(1 for p in starters if p.get("position") == "FWD")

    if gkp_count != 1:
        errors.append(f"Starting XI must have exactly 1 Goalkeeper (selected {gkp_count}).")
    if def_count < 3 or def_count > 5:
        errors.append(f"Starting XI must have 3 to 5 Defenders (selected {def_count}).")
    if mid_count < 2 or mid_count > 5:
        errors.append(f"Starting XI must have 2 to 5 Midfielders (selected {mid_count}).")
    if fwd_count < 1 or fwd_count > 3:
        errors.append(f"Starting XI must have 1 to 3 Forwards (selected {fwd_count}).")

    if captain_id not in selected_set:
        errors.append("Captain must be one of the 11 starting players.")
    if vice_captain_id not in selected_set:
        errors.append("Vice-Captain must be one of the 11 starting players.")
    if captain_id == vice_captain_id:
        errors.append("Captain and Vice-Captain must be different players.")

    formation = f"{def_count}-{mid_count}-{fwd_count}"
    if formation not in VALID_FORMATIONS:
        errors.append(f"Formation {formation} is not an official valid FPL formation.")

    if errors:
        return {
            "is_valid": False,
            "errors": errors,
            "formation": formation,
            "starting_xi_xp": 0.0,
            "bench_xp": 0.0,
            "total_projected_points": 0.0,
        }

    # 2. Bench players (squad players not in starting XI)
    bench = [p for p in squad_players if int(p["player_id"]) not in selected_set]
    bench_gkp = [p for p in bench if p.get("position") == "GKP"]
    bench_outfield = sorted(
        [p for p in bench if p.get("position") != "GKP"],
        key=lambda p: float(p.get("predicted_points", 0.0) or 0.0),
        reverse=True,
    )
    ordered_bench = bench_gkp + bench_outfield

    # Enrich starters with captaincy
    enriched_starters = []
    cap_bonus = 0.0
    for p in starters:
        p_copy = dict(p)
        pid = int(p_copy["player_id"])
        p_copy["is_captain"] = bool(pid == captain_id)
        p_copy["is_vice_captain"] = bool(pid == vice_captain_id)
        p_copy["multiplier"] = 2 if pid == captain_id else 1
        if pid == captain_id:
            cap_bonus = float(p_copy.get("predicted_points", 0.0) or 0.0)
        enriched_starters.append(p_copy)

    starting_xp = sum(float(p.get("predicted_points", 0.0) or 0.0) for p in enriched_starters)
    bench_xp = sum(float(p.get("predicted_points", 0.0) or 0.0) for p in ordered_bench)
    total_xp = round(starting_xp + cap_bonus, 2)

    return {
        "is_valid": True,
        "errors": [],
        "formation": formation,
        "starting_xi": enriched_starters,
        "bench": ordered_bench,
        "captain": player_map.get(captain_id, {}),
        "vice_captain": player_map.get(vice_captain_id, {}),
        "starting_xi_xp": round(starting_xp, 2),
        "bench_xp": round(bench_xp, 2),
        "captain_bonus": round(cap_bonus, 2),
        "total_projected_points": total_xp,
    }
