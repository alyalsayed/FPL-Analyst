"""Services package for FPL Analyst."""

from fpl_analyst.services.fpl_service import FPLService, fpl_service
from fpl_analyst.services.model_registry_service import ModelRegistryService
from fpl_analyst.services.squad_service import SquadService
from fpl_analyst.services.captaincy_service import CaptaincyService
from fpl_analyst.services.transfer_service import TransferService
from fpl_analyst.services.goal_distribution_service import GoalDistributionService
from fpl_analyst.services.overview_service import OverviewService

__all__ = [
    "FPLService",
    "fpl_service",
    "ModelRegistryService",
    "SquadService",
    "CaptaincyService",
    "TransferService",
    "GoalDistributionService",
    "OverviewService",
]
