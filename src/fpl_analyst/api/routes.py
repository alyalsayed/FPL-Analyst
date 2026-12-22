"""FastAPI unified router aggregating modular domain sub-routers."""

from __future__ import annotations

import logging
from fastapi import APIRouter

from fpl_analyst.services.fpl_service import fpl_service
from fpl_analyst.api.schemas import (
    OptimizeSquadRequest,
    OptimizeTransfersRequest,
    SimulateTransferRequest,
    DualCombosRequest,
    MultiGWPlanRequest,
    TrainModelRequest,
    MatchExperimentRequest,
    SelectProductionModelRequest,
    WhatIfLineupRequest,
)
from fpl_analyst.api.routers import (
    general_router,
    predictions_router,
    transfers_router,
    squad_router,
    captaincy_router,
    model_lab_router,
    goal_distribution_router,
)

logger = logging.getLogger(__name__)

# Service singleton reference for backward compatibility with tests
service = fpl_service

# Unified APIRouter
router = APIRouter()

# Mount all modular sub-routers
router.include_router(general_router)
router.include_router(predictions_router)
router.include_router(transfers_router)
router.include_router(squad_router)
router.include_router(captaincy_router)
router.include_router(model_lab_router)
router.include_router(goal_distribution_router)

__all__ = [
    "router",
    "service",
    "OptimizeSquadRequest",
    "OptimizeTransfersRequest",
    "SimulateTransferRequest",
    "DualCombosRequest",
    "MultiGWPlanRequest",
    "TrainModelRequest",
    "MatchExperimentRequest",
    "SelectProductionModelRequest",
    "WhatIfLineupRequest",
]
