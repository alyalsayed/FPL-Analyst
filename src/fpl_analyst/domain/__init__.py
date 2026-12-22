"""
FPL Analyst — Domain Layer.

Exposes core business entities, rules, constraints, value objects, and exceptions.
"""

from fpl_analyst.domain.constants import (
    BENCH_SIZE,
    BUDGET,
    MAX_BANKED_FREE_TRANSFERS,
    MAX_PER_TEAM,
    POSITION_REQUIREMENTS,
    SQUAD_SIZE,
    STARTING_XI_MAX_REQUIREMENTS,
    STARTING_XI_MIN_REQUIREMENTS,
    STARTING_XI_SIZE,
    TRANSFER_HIT_COST,
    VALID_FORMATIONS,
)
from fpl_analyst.domain.exceptions import (
    BudgetExceededError,
    ClubLimitExceededError,
    FPLDomainError,
    InvalidFormationError,
    InvalidPositionCompositionError,
    InvalidSquadSizeError,
    PlayerNotFoundError,
)
from fpl_analyst.domain.models import (
    Fixture,
    Gameweek,
    Player,
    Squad,
    StartingLineup,
    Team,
)
from fpl_analyst.domain.rules import (
    accumulate_free_transfers,
    calculate_selling_price,
    calculate_transfer_hits,
    validate_budget,
    validate_club_limit,
    validate_position_composition,
    validate_squad_size,
    validate_starting_xi_formation,
)
from fpl_analyst.domain.value_objects import Formation, PlayerStatus, Position

__all__ = [
    # Constants
    "BUDGET",
    "SQUAD_SIZE",
    "STARTING_XI_SIZE",
    "BENCH_SIZE",
    "MAX_PER_TEAM",
    "TRANSFER_HIT_COST",
    "MAX_BANKED_FREE_TRANSFERS",
    "POSITION_REQUIREMENTS",
    "STARTING_XI_MIN_REQUIREMENTS",
    "STARTING_XI_MAX_REQUIREMENTS",
    "VALID_FORMATIONS",
    # Value Objects
    "Position",
    "PlayerStatus",
    "Formation",
    # Models
    "Player",
    "Team",
    "Fixture",
    "Gameweek",
    "Squad",
    "StartingLineup",
    # Exceptions
    "FPLDomainError",
    "BudgetExceededError",
    "ClubLimitExceededError",
    "InvalidSquadSizeError",
    "InvalidPositionCompositionError",
    "InvalidFormationError",
    "PlayerNotFoundError",
    # Rules
    "validate_squad_size",
    "validate_position_composition",
    "validate_club_limit",
    "validate_budget",
    "validate_starting_xi_formation",
    "calculate_selling_price",
    "calculate_transfer_hits",
    "accumulate_free_transfers",
]
