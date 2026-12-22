"""Captaincy decision engine, backtesting, and differential picks endpoints."""

from __future__ import annotations

import logging
from typing import Optional
from fastapi import APIRouter, HTTPException, Query

from fpl_analyst.services.fpl_service import fpl_service as service

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/captains/{gameweek}")
async def get_captains(gameweek: int, n: int = Query(10, ge=1, le=20)):
    """Top captain candidates with simulation floor/ceiling, return/haul probability, and archetype labels."""
    try:
        return service.get_captain_recommendations(gameweek, n=n)
    except Exception as e:
        logger.error("Error generating captain recommendations for GW%d: %s", gameweek, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/captains/backtest/history")
async def get_captain_backtest(min_gw: int = Query(1, ge=1), max_gw: Optional[int] = Query(None, ge=1)):
    """Historical backtesting comparing Model xP captaincy against Form, Ownership, and Theoretical Max."""
    try:
        return service.backtest_captain_strategies(min_gw=min_gw, max_gw=max_gw)
    except Exception as e:
        logger.error("Error running captaincy backtest: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/differentials/{gameweek}")
async def get_differentials(gameweek: int, max_ownership: float = Query(12.0, ge=1.0, le=25.0)):
    """High-upside differential picks under ownership threshold."""
    try:
        picks = service.get_differential_picks(gameweek, max_ownership=max_ownership)
        return {"gameweek": gameweek, "differentials": picks}
    except Exception as e:
        logger.error("Error fetching differentials for GW%d: %s", gameweek, e)
        raise HTTPException(status_code=500, detail=str(e))
