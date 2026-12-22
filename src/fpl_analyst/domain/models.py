"""
FPL Analyst — Core domain entities and data models.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from fpl_analyst.domain.constants import BUDGET, SQUAD_SIZE
from fpl_analyst.domain.rules import (
    validate_club_limit,
    validate_position_composition,
    validate_squad_size,
)
from fpl_analyst.domain.value_objects import Position, PlayerStatus


@dataclass
class Player:
    """Core domain representation of an FPL player."""
    id: int
    web_name: str
    position: str  # GKP, DEF, MID, FWD
    team: str
    price: float
    predicted_points: float = 0.0
    form: float = 0.0
    status: str = "a"
    chance_of_playing: Optional[float] = 100.0
    news: str = ""
    selling_price: Optional[float] = None
    purchase_price: Optional[float] = None
    ownership_pct: float = 0.0
    fixture_difficulty_next_1: float = 3.0
    is_home_next: int = 1

    @property
    def effective_selling_price(self) -> float:
        if self.selling_price is not None:
            return float(self.selling_price)
        return float(self.price)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "player_id": self.id,
            "id": self.id,
            "web_name": self.web_name,
            "position": self.position,
            "team": self.team,
            "price": self.price,
            "selling_price": self.effective_selling_price,
            "predicted_points": self.predicted_points,
            "form": self.form,
            "status": self.status,
            "chance_of_playing": self.chance_of_playing,
            "news": self.news,
            "ownership_pct": self.ownership_pct,
            "fixture_difficulty_next_1": self.fixture_difficulty_next_1,
            "is_home_next": self.is_home_next,
        }


@dataclass
class Team:
    """Core domain representation of a Premier League club."""
    id: int
    name: str
    short_name: str
    strength: int = 3
    strength_overall_home: int = 1000
    strength_overall_away: int = 1000
    strength_attack_home: int = 1000
    strength_attack_away: int = 1000
    strength_defence_home: int = 1000
    strength_defence_away: int = 1000


@dataclass
class Fixture:
    """Premier League match fixture."""
    id: int
    event: Optional[int]
    team_h: int
    team_a: int
    team_h_difficulty: int = 3
    team_a_difficulty: int = 3
    team_h_score: Optional[int] = None
    team_a_score: Optional[int] = None
    finished: bool = False
    kickoff_time: Optional[str] = None


@dataclass
class Gameweek:
    """FPL Gameweek."""
    id: int
    name: str
    deadline_time: Optional[str] = None
    is_current: bool = False
    is_next: bool = False
    is_previous: bool = False
    finished: bool = False


@dataclass
class StartingLineup:
    """Starting XI, bench, captaincy, and formation."""
    starting_xi: List[Dict[str, Any]]
    bench: List[Dict[str, Any]]
    formation: str
    captain: Optional[Dict[str, Any]] = None
    vice_captain: Optional[Dict[str, Any]] = None
    total_expected_points: float = 0.0


@dataclass
class Squad:
    """15-player FPL squad with domain validation."""
    players: List[Player] = field(default_factory=list)
    bank: float = 0.0

    @property
    def total_cost(self) -> float:
        return round(sum(p.price for p in self.players), 1)

    @property
    def total_selling_value(self) -> float:
        return round(sum(p.effective_selling_price for p in self.players), 1)

    def validate(self) -> bool:
        """Validate squad against FPL rules."""
        dicts = [p.to_dict() for p in self.players]
        validate_squad_size(self.players)
        validate_position_composition(dicts)
        validate_club_limit(dicts)
        return True
