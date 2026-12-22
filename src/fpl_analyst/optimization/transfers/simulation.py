"""Transfer simulation and FPL constraint validator."""

from __future__ import annotations

import logging
from typing import Any, Dict, List
import pandas as pd

from fpl_analyst.config import MAX_PER_TEAM, SQUAD_SIZE, TRANSFER_HIT_COST
from fpl_analyst.optimization.squad import optimize_starting_xi
from fpl_analyst.optimization.transfers.projections import compute_multi_gw_projection

logger = logging.getLogger(__name__)


def simulate_transfer_combination(
    current_squad: List[Dict[str, Any]],
    transfers_out_pids: List[int],
    transfers_in_pids: List[int],
    bank: float,
    free_transfers: int,
    predictions_df: pd.DataFrame,
    target_gw: int = 11,
) -> Dict[str, Any]:
    """Simulate applying a set of transfers to the current squad and calculate net impact.

    Validates:
    - Squad size exactly 15
    - Budget limit (new squad cost <= previous squad cost + bank)
    - Club limit (max 3 players per team)
    - Position composition (2 GKP, 5 DEF, 5 MID, 3 FWD)

    Calculates:
    - Gross expected points gain
    - Transfer hit penalty (-4 pts per extra transfer beyond FT)
    - Net points gain
    - Re-optimized Starting XI and Captain
    - Updated bank balance
    """
    if len(transfers_out_pids) != len(transfers_in_pids):
        return {
            "valid": False,
            "error": "Number of players transferred out must equal players transferred in.",
        }

    preds_map = {int(r["player_id"]): r for _, r in predictions_df.iterrows()} if not predictions_df.empty else {}

    squad_dict = {int(p["player_id"]): p for p in current_squad}

    for pid in transfers_out_pids:
        if pid not in squad_dict:
            return {"valid": False, "error": f"Player #{pid} to transfer out is not in current squad."}

    for pid in transfers_in_pids:
        if pid not in preds_map:
            return {"valid": False, "error": f"Player #{pid} to transfer in not found in player database."}

    sell_proceeds = sum(
        float(squad_dict[pid].get("selling_price") if squad_dict[pid].get("selling_price") is not None else squad_dict[pid].get("price", 5.0))
        for pid in transfers_out_pids
    )
    buy_cost = sum(
        float(preds_map[pid].get("price", 5.0))
        for pid in transfers_in_pids
    )
    available_funds = round(bank + sell_proceeds, 2)

    new_squad_pids = [pid for pid in squad_dict.keys() if pid not in transfers_out_pids] + transfers_in_pids

    if len(new_squad_pids) != SQUAD_SIZE:
        return {"valid": False, "error": f"Squad size must be exactly {SQUAD_SIZE} (got {len(new_squad_pids)})."}

    new_squad_players: List[Dict[str, Any]] = []
    for pid in new_squad_pids:
        if pid in squad_dict and pid not in transfers_in_pids:
            new_squad_players.append(dict(squad_dict[pid]))
        else:
            p_row = preds_map[pid]
            new_squad_players.append({
                "player_id": pid,
                "web_name": str(p_row.get("web_name", f"Player {pid}")),
                "position": str(p_row.get("position", "MID")),
                "team": str(p_row.get("team", "")),
                "price": round(float(p_row.get("price", 5.0)), 1),
                "selling_price": round(float(p_row.get("price", 5.0)), 1),
                "predicted_points": round(float(p_row.get("predicted_points", 0.0) or 0.0), 2),
                "form": round(float(p_row.get("form_3gw", 0.0) or 0.0), 1),
                "fixture_difficulty_next_1": float(p_row.get("fixture_difficulty_next_1", 3.0)),
                "is_home_next": int(p_row.get("is_home_next", 0)),
                "status": str(p_row.get("status", "a")),
            })

    pos_counts = {"GKP": 0, "DEF": 0, "MID": 0, "FWD": 0}
    for p in new_squad_players:
        pos = p["position"]
        pos_counts[pos] = pos_counts.get(pos, 0) + 1

    expected_pos = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}
    for pos, exp_cnt in expected_pos.items():
        if pos_counts.get(pos, 0) != exp_cnt:
            return {
                "valid": False,
                "error": f"Position mismatch for {pos}: Requires {exp_cnt}, got {pos_counts.get(pos, 0)}.",
            }

    team_counts: Dict[str, int] = {}
    for p in new_squad_players:
        t = p.get("team", "")
        team_counts[t] = team_counts.get(t, 0) + 1
        if team_counts[t] > MAX_PER_TEAM:
            return {
                "valid": False,
                "error": f"Club limit violated: Squad has {team_counts[t]} players from {t} (Max {MAX_PER_TEAM}).",
            }

    if round(buy_cost - available_funds, 2) > 1e-4:
        deficit = round(buy_cost - available_funds, 1)
        return {
            "valid": False,
            "error": f"Budget exceeded by £{deficit}m: Incoming transfers cost £{buy_cost:.1f}m but available funds are £{available_funds:.1f}m (Bank: £{bank:.1f}m, Sales: £{sell_proceeds:.1f}m).",
        }

    new_bank = round(available_funds - buy_cost, 1)
    new_squad_cost = round(sum(p["price"] for p in new_squad_players), 1)

    base_xi = optimize_starting_xi(current_squad)
    base_cap = base_xi.get("captain", {})
    base_xi_xp = sum(p.get("predicted_points", 0.0) for p in base_xi.get("starting_xi", []))
    base_total_xp = round(base_xi_xp + (base_cap.get("predicted_points", 0.0) if base_cap else 0.0), 2)

    new_xi = optimize_starting_xi(new_squad_players)
    new_cap = new_xi.get("captain", {})
    new_xi_xp = sum(p.get("predicted_points", 0.0) for p in new_xi.get("starting_xi", []))
    new_total_xp = round(new_xi_xp + (new_cap.get("predicted_points", 0.0) if new_cap else 0.0), 2)

    num_transfers = len(transfers_in_pids)
    transfer_cost = max(0, num_transfers - free_transfers) * TRANSFER_HIT_COST
    gross_gain = round(new_total_xp - base_total_xp, 2)
    net_gain = round(gross_gain - transfer_cost, 2)

    out_projs = [compute_multi_gw_projection(squad_dict[pid], target_gw) for pid in transfers_out_pids]
    in_projs = [compute_multi_gw_projection(preds_map[pid].to_dict(), target_gw) for pid in transfers_in_pids]

    gain_3gw = round(sum(p["xp_3gw"] for p in in_projs) - sum(p["xp_3gw"] for p in out_projs), 1)
    gain_5gw = round(sum(p["xp_5gw"] for p in in_projs) - sum(p["xp_5gw"] for p in out_projs), 1)

    return {
        "valid": True,
        "num_transfers": num_transfers,
        "free_transfers": free_transfers,
        "transfer_hit_penalty": transfer_cost,
        "baseline_points": base_total_xp,
        "new_projected_points": new_total_xp,
        "gross_points_gain": gross_gain,
        "net_points_gain": net_gain,
        "gain_3gw": gain_3gw,
        "gain_5gw": gain_5gw,
        "new_bank": new_bank,
        "new_squad_cost": new_squad_cost,
        "new_formation": new_xi.get("formation", "3-5-2"),
        "starting_xi": new_xi.get("starting_xi", []),
        "bench": new_xi.get("bench", []),
        "captain": new_cap,
        "vice_captain": new_xi.get("vice_captain", {}),
        "transfers_in": [preds_map[pid]["web_name"] for pid in transfers_in_pids],
        "transfers_out": [squad_dict[pid]["web_name"] for pid in transfers_out_pids],
    }
