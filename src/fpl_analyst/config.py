"""
FPL Analyst — Application configuration.

Uses pydantic-settings to load environment variables from a .env file
and exposes FPL game-rule constants as plain class attributes.
"""

from __future__ import annotations

import logging
import sys
from functools import lru_cache
from typing import Dict, List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Environment-driven settings ──────────────────────────────────────
    DATABASE_URL: str = "postgresql://fpl_user:fpl_password@localhost:5432/fpl_analyst"
    FPL_BASE_URL: str = "https://fantasy.premierleague.com/api"
    CACHE_DIR: str = "./cache"
    CACHE_TTL_SECONDS: int = 3600
    LOG_LEVEL: str = "INFO"
    MODEL_DIR: str = "./saved_models"

    # ── FPL game-rule constants (not sourced from env) ───────────────────
    BUDGET: float = 100.0
    SQUAD_SIZE: int = 15
    MAX_PER_TEAM: int = 3
    POSITION_REQUIREMENTS: Dict[str, int] = {
        "GKP": 2,
        "DEF": 5,
        "MID": 5,
        "FWD": 3,
    }
    STARTING_XI_SIZE: int = 11
    TRANSFER_HIT_COST: int = 4
    VALID_FORMATIONS: List[str] = [
        "3-4-3",
        "3-5-2",
        "4-3-3",
        "4-4-2",
        "4-5-1",
        "5-3-2",
        "5-4-1",
    ]


# Module-level convenience constants & single source of truth for FPL game rules
BUDGET: float = 100.0
SQUAD_SIZE: int = 15
MAX_PER_TEAM: int = 3
POSITION_REQUIREMENTS: Dict[str, int] = {
    "GKP": 2,
    "DEF": 5,
    "MID": 5,
    "FWD": 3,
}
STARTING_XI_SIZE: int = 11
TRANSFER_HIT_COST: int = 4
VALID_FORMATIONS: List[str] = [
    "3-4-3",
    "3-5-2",
    "4-3-3",
    "4-4-2",
    "4-5-1",
    "5-3-2",
    "5-4-1",
]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached singleton of the application settings."""
    return Settings()


def setup_logging() -> None:
    """Configure the root logger based on the current LOG_LEVEL setting."""
    settings = get_settings()
    level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Avoid adding duplicate handlers on repeated calls
    if not root_logger.handlers:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
