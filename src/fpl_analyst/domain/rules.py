"""
FPL Analyst — Domain validation rules and pure business logic calculations.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from fpl_analyst.domain.constants import (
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
    InvalidFormationError,
    InvalidPositionCompositionError,
    InvalidSquadSizeError,
)


def validate_squad_size(players: Sequence[Any]) -> bool:
    """Validate squad size equals SQUAD_SIZE (15)."""
    if len(players) != SQUAD_SIZE:
        raise InvalidSquadSizeError(count=len(players), expected=SQUAD_SIZE)
    return True


def validate_position_composition(players: Sequence[Mapping[str, Any]]) -> bool:
    """Validate 15-man squad has exactly 2 GKP, 5 DEF, 5 MID, 3 FWD."""
    counts: Dict[str, int] = {"GKP": 0, "DEF": 0, "MID": 0, "FWD": 0}
    for p in players:
        pos = str(p.get("position", "")).upper()
        if pos in counts:
            counts[pos] += 1
        else:
            raise InvalidPositionCompositionError(position=pos, count=1, expected=0)

    for pos, exp in POSITION_REQUIREMENTS.items():
        if counts[pos] != exp:
            raise InvalidPositionCompositionError(position=pos, count=counts[pos], expected=exp)
    return True


def validate_club_limit(players: Sequence[Mapping[str, Any]], max_per_club: int = MAX_PER_TEAM) -> bool:
    """Validate no more than 3 players from any Premier League team."""
    club_counts: Dict[str, int] = {}
    for p in players:
        club = str(p.get("team", ""))
        if club:
            club_counts[club] = club_counts.get(club, 0) + 1
            if club_counts[club] > max_per_club:
                raise ClubLimitExceededError(club=club, count=club_counts[club], max_limit=max_per_club)
    return True


def validate_budget(total_cost: float, available_funds: float) -> bool:
    """Validate total purchase cost does not exceed available funds."""
    if round(total_cost - available_funds, 2) > 1e-4:
        raise BudgetExceededError(cost=round(total_cost, 1), available=round(available_funds, 1))
    return True


def validate_starting_xi_formation(
    starters: Sequence[Mapping[str, Any]]
) -> str:
    """Validate that starting XI adheres to legal FPL formation rules and return formation string."""
    if len(starters) != STARTING_XI_SIZE:
        raise InvalidFormationError(f"Starting XI must have {STARTING_XI_SIZE} players, got {len(starters)}")

    counts = {"GKP": 0, "DEF": 0, "MID": 0, "FWD": 0}
    for p in starters:
        pos = str(p.get("position", "")).upper()
        if pos in counts:
            counts[pos] += 1

    # Check minimums
    for pos, min_req in STARTING_XI_MIN_REQUIREMENTS.items():
        if counts[pos] < min_req:
            raise InvalidFormationError(
                f"Position {pos} requires at least {min_req} starters, got {counts[pos]}"
            )

    # Check maximums
    for pos, max_req in STARTING_XI_MAX_REQUIREMENTS.items():
        if counts[pos] > max_req:
            raise InvalidFormationError(
                f"Position {pos} permits at most {max_req} starters, got {counts[pos]}"
            )

    formation_str = f"{counts['DEF']}-{counts['MID']}-{counts['FWD']}"
    if formation_str not in VALID_FORMATIONS:
        raise InvalidFormationError(f"Formation {formation_str} is not a valid FPL formation")

    return formation_str


def calculate_selling_price(purchase_price: float, current_price: float) -> float:
    """Calculate official FPL player selling price.

    Rule: If selling price exceeds purchase price, manager receives 50% of the profit,
    rounded down to nearest £0.1m. If current price <= purchase price, selling price = current price.
    """
    purchase_cents = int(round(purchase_price * 10))
    current_cents = int(round(current_price * 10))

    if current_cents > purchase_cents:
        profit = current_cents - purchase_cents
        selling_cents = purchase_cents + (profit // 2)
    else:
        selling_cents = current_cents

    return round(selling_cents / 10.0, 1)


def calculate_transfer_hits(
    transfers_made: int,
    free_transfers: int,
    hit_cost: int = TRANSFER_HIT_COST,
) -> Tuple[int, int]:
    """Calculate number of hits taken and total point penalty.

    Returns (hits_taken, point_penalty).
    """
    hits = max(0, int(transfers_made) - int(free_transfers))
    penalty = hits * hit_cost
    return (hits, penalty)


def accumulate_free_transfers(
    current_ft: int,
    ft_used: int,
    max_banked: int = MAX_BANKED_FREE_TRANSFERS,
) -> int:
    """Calculate remaining free transfers rolling over to next gameweek.

    Rule: Remaining FTs + 1 for next round, capped at 5.
    """
    leftover = max(0, int(current_ft) - int(ft_used))
    return min(max_banked, leftover + 1)
