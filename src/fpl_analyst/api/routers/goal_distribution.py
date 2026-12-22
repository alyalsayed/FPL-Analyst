"""Goal distribution and pitch zone vulnerability endpoints."""

from __future__ import annotations

import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, Query

from fpl_analyst.services.fpl_service import fpl_service as service

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/analysis/goal-distribution")
async def get_goal_distribution_endpoint(
    team: Optional[str] = Query(None, description="Team name (e.g., 'Arsenal', 'Liverpool', 'Man City')"),
    venue: str = Query("all", pattern="^(all|home|away)$", description="Venue filter: 'all', 'home', or 'away'"),
    season: str = Query("2024", description="Season year identifier (e.g. '2024')"),
):
    """Analyze pitch-zone goal distribution (scored and conceded) for a specific team."""
    try:
        result = service.get_goal_distribution(team_name=team, venue=venue, season=season)
        return result
    except Exception as e:
        logger.error("Failed to analyze goal distribution: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/analysis/goal-distribution/teams")
async def get_goal_distribution_teams_endpoint(
    season: str = Query("2024", description="Season year identifier"),
):
    """Return all available Premier League teams for goal distribution analysis."""
    try:
        data = service.get_goal_distribution(season=season)
        return {"season": season, "teams": data.get("available_teams", [])}
    except Exception as e:
        logger.error("Failed to list teams for goal distribution: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/analysis/goal-distribution/radar")
async def get_goal_distribution_radar_endpoint(
    season: str = Query("2024", description="Season year identifier"),
):
    """Return league-wide team targeting radar based on pitch zone vulnerabilities."""
    try:
        result = service.get_goal_distribution_radar(season=season)
        return result
    except Exception as e:
        logger.error("Failed to retrieve goal distribution targeting radar: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
