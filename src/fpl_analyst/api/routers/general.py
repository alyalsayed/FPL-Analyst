"""General endpoints: health, players, teams, gameweeks, fixtures, and refresh."""

from __future__ import annotations

import logging
from typing import Optional
import numpy as np
from fastapi import APIRouter, HTTPException, Query

from fpl_analyst.services.fpl_service import fpl_service as service

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", tags=["Health"])
async def router_health():
    """Health check endpoint accessible under /api/v1/health."""
    return {
        "status": "ok",
        "service": "fpl_analyst",
        "active_model": service.active_model_name,
        "model_loaded": service.active_model is not None,
    }


@router.get("/players")
async def get_players(
    position: Optional[str] = None,
    max_price: Optional[float] = None,
    team: Optional[str] = None,
    sort_by: str = "total_points",
    ascending: bool = False,
    limit: int = 50,
):
    """Get player list with optional filtering and sorting."""
    try:
        service.load_data()
        df = service.players_df.copy()

        if position:
            df = df[df["position"].str.upper() == position.upper()]
        if max_price:
            df = df[df["now_cost"] <= (max_price * 10)]
        if team:
            df = df[df["team_name"].str.lower() == team.lower()]

        if sort_by in df.columns:
            df = df.sort_values(sort_by, ascending=ascending)

        df["price"] = np.round(df["now_cost"] / 10.0, 1)

        result = df.head(limit).replace({np.nan: None}).to_dict(orient="records")
        return {"total": len(result), "players": result}
    except Exception as e:
        logger.error("Error fetching players: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/players/{player_id}")
async def get_player_detail(player_id: int):
    """Get detailed player info including recent match history and upcoming fixtures."""
    try:
        service.load_data()
        p_row = service.players_df[service.players_df["id"] == player_id]
        if p_row.empty:
            raise HTTPException(status_code=404, detail=f"Player with ID {player_id} not found.")

        player_info = p_row.iloc[0].replace({np.nan: None}).to_dict()
        player_info["price"] = round(player_info.get("now_cost", 0) / 10.0, 1)

        history_df = service.get_player_history(player_id)
        fixtures_df = service.fpl_client.get_player_fixtures(player_id)

        return {
            "player": player_info,
            "history": history_df.replace({np.nan: None}).to_dict(orient="records"),
            "fixtures": fixtures_df.replace({np.nan: None}).to_dict(orient="records"),
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error fetching player %d detail: %s", player_id, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/gameweeks")
async def get_gameweeks():
    """Get all gameweeks with current/next status."""
    try:
        service.load_data()
        gw_list = service.gameweeks_df.replace({np.nan: None}).to_dict(orient="records")
        return {"gameweeks": gw_list}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/teams")
async def get_teams():
    """Get all Premier League teams with strength ratings."""
    try:
        service.load_data()
        teams = service.teams_df.replace({np.nan: None}).to_dict(orient="records")
        return {"teams": teams}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/fixtures")
async def get_fixtures(gameweek: Optional[int] = None):
    """Get fixtures, optionally filtered by gameweek."""
    try:
        service.load_data()
        df = service.fixtures_df.copy()
        if gameweek is not None:
            df = df[df["event"] == gameweek]
        return {"fixtures": df.replace({np.nan: None}).to_dict(orient="records")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/fixtures/fdr-matrix")
async def get_fdr_matrix(gameweek: Optional[int] = None, count: int = Query(5, ge=1, le=10)):
    """Return Fixture Difficulty Rating (FDR) run for all 20 clubs."""
    try:
        return service.get_fdr_matrix(start_gw=gameweek, count=count)
    except Exception as e:
        logger.error("Error calculating FDR matrix: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/injuries-alerts")
async def get_injuries(gameweek: Optional[int] = None):
    """Return active injury, suspension, and playing availability concerns."""
    try:
        return service.get_injury_alerts(gameweek=gameweek)
    except Exception as e:
        logger.error("Error fetching injury alerts: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/data/refresh")
async def refresh_data():
    """Force cache refresh and reload all FPL data."""
    try:
        service.cache.clear()
        service.load_data(force_refresh=True)
        return {"status": "ok", "message": "Cache cleared and data successfully refreshed."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
