"""Backwards compatibility shim for config.py."""

from fpl_analyst.config import (
    BUDGET,
    MAX_PER_TEAM,
    POSITION_REQUIREMENTS,
    SQUAD_SIZE,
    STARTING_XI_SIZE,
    TRANSFER_HIT_COST,
    VALID_FORMATIONS,
    Settings,
    get_settings,
    setup_logging,
)

__all__ = [
    "Settings",
    "get_settings",
    "setup_logging",
    "BUDGET",
    "SQUAD_SIZE",
    "MAX_PER_TEAM",
    "POSITION_REQUIREMENTS",
    "STARTING_XI_SIZE",
    "TRANSFER_HIT_COST",
    "VALID_FORMATIONS",
]
