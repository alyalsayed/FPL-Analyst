"""Service for manager squad loading, starting XI optimization, health, and what-if scenarios."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from fpl_analyst.utils.helpers import safe_float, safe_int
from fpl_analyst.optimization.lineup import optimize_squad_lineup

logger = logging.getLogger(__name__)


class SquadService:
    """Manages manager squad retrieval, projections, health, and tactical lineup optimizations."""

    def get_manager_team_data(self, service: Any, manager_id: int, gameweek: Optional[int] = None) -> dict:
        """Fetch and evaluate a real FPL manager squad for the upcoming gameweek."""
        service.load_data()
        eval_gw = gameweek or service.determine_target_gameweek()
        cache_key = (manager_id, eval_gw, service.active_model_name)
        if cache_key in service._manager_team_cache:
            service._record_cache_hit("manager_team", cache_key)
            return service._manager_team_cache[cache_key]

        service._record_cache_miss("manager_team", cache_key)
        manager_info = service.fpl_client.get_manager_info(manager_id)
        current_event = manager_info.get("current_event") or 1

        picks_gw = min(current_event, eval_gw) if eval_gw <= current_event else current_event
        picks_data = service.fpl_client.get_manager_picks(manager_id, picks_gw)
        picks = picks_data.get("picks", [])
        active_chip = picks_data.get("active_chip")

        preds_df = service.compute_predictions(eval_gw)
        preds_map = {int(row["player_id"]): row for _, row in preds_df.iterrows()}

        squad = []
        for pick in picks:
            pid = int(pick["element"])
            pred = preds_map.get(pid, {})
            p_orig = service.players_df[service.players_df["id"] == pid]
            orig_row = p_orig.iloc[0].to_dict() if not p_orig.empty else {}

            now_cost = round(orig_row.get("now_cost", 50) / 10.0, 1)
            selling_price = round(pick["selling_price"] / 10.0, 1) if "selling_price" in pick else now_cost
            purchase_price = round(pick["purchase_price"] / 10.0, 1) if "purchase_price" in pick else now_cost

            sel_pct = safe_float(orig_row.get("selected_by_percent"), 0.0)
            chance_val = safe_int(orig_row.get("chance_of_playing_next_round"), 100)
            fdr_val = safe_int(pred.get("fixture_difficulty_next_1"), 3)
            parsed_form = round(safe_float(orig_row.get("form"), 0.0), 1)

            p_data = {
                "player_id": pid,
                "web_name": pred.get("web_name") or orig_row.get("web_name", f"Player {pid}"),
                "team": pred.get("team") or orig_row.get("team_name", ""),
                "position": pred.get("position") or orig_row.get("position", "MID"),
                "price": now_cost,
                "selling_price": selling_price,
                "purchase_price": purchase_price,
                "predicted_points": round(safe_float(pred.get("predicted_points"), 3.0), 2),
                "form": parsed_form,
                "fixture_difficulty_next_1": fdr_val,
                "fixture_difficulty_avg_next_3": round(safe_float(pred.get("fixture_difficulty_avg_next_3"), 3.0), 1),
                "is_home_next": int(pred.get("is_home_next", 0) or 0),
                "status": str(orig_row.get("status", "a")).lower(),
                "news": str(orig_row.get("news", "") or "") if not pd.isna(orig_row.get("news", "")) else "",
                "chance_of_playing": chance_val,
                "selected_by_percent": sel_pct,
                "avg_minutes_3": safe_float(pred.get("avg_minutes_3") or orig_row.get("minutes"), 90.0),
                "is_captain": bool(pick.get("is_captain", False)),
                "is_vice_captain": bool(pick.get("is_vice_captain", False)),
                "multiplier": int(pick.get("multiplier", 1)),
                "position_order": int(pick.get("position", 1)),
            }
            squad.append(p_data)

        starting_xi = [p for p in squad if p["position_order"] <= 11]
        bench = [p for p in squad if p["position_order"] > 11]

        pos_counts = {"DEF": 0, "MID": 0, "FWD": 0}
        for p in starting_xi:
            pos = p["position"]
            if pos in pos_counts:
                pos_counts[pos] += 1
        formation = f"{pos_counts['DEF']}-{pos_counts['MID']}-{pos_counts['FWD']}"

        captain = next((p for p in squad if p["is_captain"]), starting_xi[0] if starting_xi else {})
        vice_captain = next((p for p in squad if p["is_vice_captain"]), starting_xi[1] if len(starting_xi) > 1 else {})

        xi_xp = sum(p["predicted_points"] for p in starting_xi)
        cap_bonus = captain.get("predicted_points", 0.0) if captain else 0.0
        projected_total = round(xi_xp + cap_bonus, 2)
        bench_xp = round(sum(p["predicted_points"] for p in bench), 2)

        lineup_opt = optimize_squad_lineup(squad, current_picks=picks)

        hist_data = service.fpl_client.get_manager_history(manager_id)
        current_season_hist = hist_data.get("current", [])

        bank_millions = round(manager_info.get("last_deadline_bank", 0) / 10.0, 1)
        value_millions = round(manager_info.get("last_deadline_value", 1000) / 10.0, 1)

        mgr_result = {
            "manager": {
                "id": manager_id,
                "first_name": manager_info.get("player_first_name", ""),
                "last_name": manager_info.get("player_last_name", ""),
                "team_name": manager_info.get("name", ""),
                "overall_points": manager_info.get("summary_overall_points", 0),
                "overall_rank": manager_info.get("summary_overall_rank", 0),
                "bank": bank_millions,
                "team_value": value_millions,
                "current_event": current_event,
                "total_transfers": manager_info.get("last_deadline_total_transfers", 0),
                "active_chip": active_chip,
            },
            "gameweek": eval_gw,
            "formation": formation,
            "starting_xi": starting_xi,
            "bench": bench,
            "captain": captain,
            "vice_captain": vice_captain,
            "projected_points": projected_total,
            "bench_projected_points": bench_xp,
            "captain_contribution": round(cap_bonus * 2, 2),
            "squad": squad,
            "history": current_season_hist,
            "model_architecture": service.get_active_model_display_name(),
            "model_name": service.active_model_name,
            "model_version": service.get_active_model_info().get("version", "production"),
            "optimal_lineup": {
                "formation": lineup_opt.get("optimal_formation", formation),
                "starting_xi": lineup_opt.get("optimal_starting_xi", starting_xi),
                "bench": lineup_opt.get("optimal_bench", bench),
                "captain": lineup_opt.get("optimal_captain", captain),
                "vice_captain": lineup_opt.get("optimal_vice_captain", vice_captain),
                "starting_xi_xp": lineup_opt.get("optimal_starting_xi_xp", xi_xp),
                "bench_xp": lineup_opt.get("optimal_bench_xp", bench_xp),
                "projected_points": lineup_opt.get("optimal_total_projected_points", projected_total),
            },
            "lineup_delta_xp": lineup_opt.get("lineup_delta_xp", 0.0),
            "formation_analysis": lineup_opt.get("formation_analysis", []),
            "squad_health": lineup_opt.get("squad_health", {}),
            "player_insights": lineup_opt.get("player_insights", {}),
            "tactical_suggestions": lineup_opt.get("tactical_suggestions", []),
        }
        service._manager_team_cache[cache_key] = mgr_result
        return mgr_result
