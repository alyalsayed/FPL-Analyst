"""Data ingestion package: official FPL API client, Understat scraping, and goal distribution provider."""

from fpl_analyst.ingestion.fpl_client import FPLClient, POSITION_MAP
from fpl_analyst.ingestion.understat_client import UnderstatClient
from fpl_analyst.ingestion.goal_distribution_provider import (
    GoalDistributionDataProvider,
    PITCH_ZONES,
    ZONE_IDS,
)

__all__ = [
    "FPLClient",
    "POSITION_MAP",
    "UnderstatClient",
    "GoalDistributionDataProvider",
    "PITCH_ZONES",
    "ZONE_IDS",
]
