"""Pydantic request and response schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class OptimizeSquadRequest(BaseModel):
    """Request payload for squad optimization."""
    gameweek: int
    budget: float = Field(100.0, ge=50.0, le=150.0)
    existing_squad: Optional[List[int]] = None
    free_transfers: int = Field(1, ge=0, le=5)


class OptimizeTransfersRequest(BaseModel):
    """Request payload for transfer recommendation."""
    gameweek: int
    current_squad: List[int]
    bank: float = Field(0.0, ge=0.0)
    free_transfers: int = Field(1, ge=0, le=5)
    max_transfers: int = Field(3, ge=1, le=5)


class SimulateTransferRequest(BaseModel):
    """Request payload to simulate a specific transfer combination."""
    gameweek: Optional[int] = None
    current_squad: List[int]
    transfers_out: List[int]
    transfers_in: List[int]
    bank: float = Field(0.0, ge=0.0)
    free_transfers: int = Field(1, ge=0, le=5)


class DualCombosRequest(BaseModel):
    """Request payload for finding high-synergy dual transfers."""
    gameweek: Optional[int] = None
    current_squad: List[int]
    bank: float = Field(0.0, ge=0.0)
    free_transfers: int = Field(1, ge=0, le=5)
    limit: int = Field(5, ge=1, le=10)


class MultiGWPlanRequest(BaseModel):
    """Request payload for multi-gameweek transfer planning."""
    current_squad: List[int]
    bank: float = Field(0.0, ge=0.0)
    free_transfers: int = Field(1, ge=1, le=5)
    start_gw: Optional[int] = None
    horizon: int = Field(5, ge=2, le=10)


class TrainModelRequest(BaseModel):
    """Request payload for training a model experiment."""
    model_type: str = "lightgbm"
    min_gw: int = Field(1, ge=1)
    max_gw: Optional[int] = Field(None, ge=1)
    hyperparameters: Optional[Dict[str, Any]] = None
    features: Optional[List[str]] = None
    force_retrain: bool = False
    run_name: Optional[str] = None


class MatchExperimentRequest(BaseModel):
    """Request payload for finding an existing experiment matching exact configuration."""
    model_type: str = "lightgbm"
    min_gw: int = Field(1, ge=1)
    max_gw: Optional[int] = Field(None, ge=1)
    hyperparameters: Optional[Dict[str, Any]] = None
    features: Optional[List[str]] = None


class SelectProductionModelRequest(BaseModel):
    """Request payload for setting the production model."""
    model_type: Optional[str] = None
    experiment_id: Optional[str] = None


class WhatIfLineupRequest(BaseModel):
    """Request payload for what-if lineup simulation."""
    starting_ids: List[int]
    captain_id: int
    vice_captain_id: int
