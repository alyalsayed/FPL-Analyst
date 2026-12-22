"""Sub-routers for the FPL Analyst API."""

from fpl_analyst.api.routers.general import router as general_router
from fpl_analyst.api.routers.predictions import router as predictions_router
from fpl_analyst.api.routers.transfers import router as transfers_router
from fpl_analyst.api.routers.squad import router as squad_router
from fpl_analyst.api.routers.captaincy import router as captaincy_router
from fpl_analyst.api.routers.model_lab import router as model_lab_router
from fpl_analyst.api.routers.goal_distribution import router as goal_distribution_router

__all__ = [
    "general_router",
    "predictions_router",
    "transfers_router",
    "squad_router",
    "captaincy_router",
    "model_lab_router",
    "goal_distribution_router",
]
