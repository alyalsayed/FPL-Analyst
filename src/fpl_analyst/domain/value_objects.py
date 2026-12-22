"""
FPL Analyst — Core domain value objects and enums.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Tuple

from fpl_analyst.domain.constants import VALID_FORMATIONS


class Position(str, Enum):
    """FPL player positions."""
    GKP = "GKP"
    DEF = "DEF"
    MID = "MID"
    FWD = "FWD"

    @classmethod
    def from_element_type(cls, element_type: int) -> Position:
        mapping = {1: cls.GKP, 2: cls.DEF, 3: cls.MID, 4: cls.FWD}
        if element_type not in mapping:
            raise ValueError(f"Unknown FPL element_type: {element_type}")
        return mapping[element_type]


class PlayerStatus(str, Enum):
    """FPL availability status flags."""
    AVAILABLE = "a"
    DOUBTFUL = "d"
    INJURED = "i"
    SUSPENDED = "s"
    UNAVAILABLE = "u"

    @property
    def is_playable(self) -> bool:
        return self in (PlayerStatus.AVAILABLE, PlayerStatus.DOUBTFUL)


@dataclass(frozen=True)
class Formation:
    """Represents a validated tactical outfield formation."""
    defenders: int
    midfielders: int
    forwards: int

    @property
    def name(self) -> str:
        return f"{self.defenders}-{self.midfielders}-{self.forwards}"

    @classmethod
    def parse(cls, formation_str: str) -> Formation:
        if formation_str not in VALID_FORMATIONS:
            raise ValueError(f"Invalid formation '{formation_str}'. Must be one of {VALID_FORMATIONS}")
        parts = [int(p) for p in formation_str.split("-")]
        return cls(defenders=parts[0], midfielders=parts[1], forwards=parts[2])

    def to_tuple(self) -> Tuple[int, int, int]:
        return (self.defenders, self.midfielders, self.forwards)
