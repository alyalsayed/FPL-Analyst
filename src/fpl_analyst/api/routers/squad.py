"""Manager squad, gameweek overview, lineup simulation, and recommendations endpoints."""

from __future__ import annotations

import logging
from typing import Optional
from fastapi import APIRouter, HTTPException

from fpl_analyst.services.fpl_service import fpl_service as service
from fpl_analyst.optimization.lineup import simulate_what_if_lineup
from fpl_analyst.analysis.recommendations import generate_recommendations, format_recommendation_report
from fpl_analyst.api.schemas import WhatIfLineupRequest

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/overview/{gameweek}")
async def get_overview(gameweek: int):
    """Gameweek top-level overview with countdown, match count, and alerts."""
    try:
        return service.get_gameweek_overview(gameweek)
    except Exception as e:
        logger.error("Error generating overview for GW%d: %s", gameweek, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/manager/{manager_id}")
async def get_manager(manager_id: int):
    """Fetch FPL manager profile by FPL Manager ID."""
    try:
        service.load_data()
        info = service.fpl_client.get_manager_info(manager_id)
        return {
            "id": manager_id,
            "first_name": info.get("player_first_name", ""),
            "last_name": info.get("player_last_name", ""),
            "team_name": info.get("name", ""),
            "overall_points": info.get("summary_overall_points", 0),
            "overall_rank": info.get("summary_overall_rank", 0),
            "bank": round(info.get("last_deadline_bank", 0) / 10.0, 1),
            "team_value": round(info.get("last_deadline_value", 1000) / 10.0, 1),
            "current_event": info.get("current_event", 1),
            "total_transfers": info.get("last_deadline_total_transfers", 0),
        }
    except Exception as e:
        logger.error("Failed fetching manager %d: %s", manager_id, e)
        raise HTTPException(status_code=404, detail=f"Manager ID {manager_id} not found: {str(e)}")


@router.get("/manager/{manager_id}/team")
async def get_manager_team(manager_id: int, gameweek: Optional[int] = None):
    """Fetch manager squad, starting XI, substitutes, and performance projections."""
    try:
        return service.get_manager_team_data(manager_id, gameweek)
    except Exception as e:
        logger.error("Failed fetching team for manager %d: %s", manager_id, e)
        raise HTTPException(status_code=500, detail=f"Could not load manager squad: {str(e)}")


@router.post("/manager/{manager_id}/what-if")
async def simulate_manager_what_if(manager_id: int, req: WhatIfLineupRequest, gameweek: Optional[int] = None):
    """Simulate a what-if lineup scenario for a manager squad and calculate projected points."""
    try:
        team_data = service.get_manager_team_data(manager_id, gameweek)
        squad = team_data.get("squad", [])
        sim = simulate_what_if_lineup(
            squad_players=squad,
            starting_ids=req.starting_ids,
            captain_id=req.captain_id,
            vice_captain_id=req.vice_captain_id,
        )
        if sim.get("is_valid"):
            current_xp = float(team_data.get("projected_points", 0.0))
            optimal_xp = float(team_data.get("optimal_lineup", {}).get("projected_points", current_xp))
            sim["delta_vs_current"] = round(sim["total_projected_points"] - current_xp, 2)
            sim["delta_vs_optimal"] = round(sim["total_projected_points"] - optimal_xp, 2)
        return sim
    except Exception as e:
        logger.error("Error simulating what-if scenario for manager %d: %s", manager_id, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/recommendations/{gameweek}")
async def get_recommendations_endpoint(gameweek: int):
    """Generate comprehensive human-readable recommendations for a gameweek."""
    try:
        preds_df = service.compute_predictions(gameweek)
        recs = generate_recommendations(
            predictions_df=preds_df,
            players_df=service.players_df,
            features_df=preds_df,
            gameweek=gameweek,
        )
        report_text = format_recommendation_report(recs)
        recs["report_markdown"] = report_text
        return recs
    except Exception as e:
        logger.error("Recommendations generation failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
