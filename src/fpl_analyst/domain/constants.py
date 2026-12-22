"""
FPL Analyst — Core FPL game rules and mathematical constraints.
"""

from __future__ import annotations

from typing import Dict, List

# Financial and squad limits
BUDGET: float = 100.0
SQUAD_SIZE: int = 15
STARTING_XI_SIZE: int = 11
BENCH_SIZE: int = 4
MAX_PER_TEAM: int = 3
TRANSFER_HIT_COST: int = 4
MAX_BANKED_FREE_TRANSFERS: int = 5

# Exact position composition for full 15-man squad
POSITION_REQUIREMENTS: Dict[str, int] = {
    "GKP": 2,
    "DEF": 5,
    "MID": 5,
    "FWD": 3,
}

# Legal starting XI minimums and maximums
STARTING_XI_MIN_REQUIREMENTS: Dict[str, int] = {
    "GKP": 1,
    "DEF": 3,
    "MID": 2,
    "FWD": 1,
}

STARTING_XI_MAX_REQUIREMENTS: Dict[str, int] = {
    "GKP": 1,
    "DEF": 5,
    "MID": 5,
    "FWD": 3,
}

# Official permitted starting formations in FPL
VALID_FORMATIONS: List[str] = [
    "3-4-3",
    "3-5-2",
    "4-3-3",
    "4-4-2",
    "4-5-1",
    "5-3-2",
    "5-4-1",
    "5-2-3",
]
