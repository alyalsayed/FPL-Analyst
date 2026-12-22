"""
FPL Analyst — Core domain business rule exceptions.
"""

from __future__ import annotations


class FPLDomainError(Exception):
    """Base exception for all FPL business rule violations."""
    pass


class BudgetExceededError(FPLDomainError):
    """Raised when squad or transfer cost exceeds available funds."""
    def __init__(self, cost: float, available: float) -> None:
        super().__init__(
            f"Budget exceeded: Required £{cost:.1f}m exceeds available funds £{available:.1f}m."
        )
        self.cost = cost
        self.available = available


class ClubLimitExceededError(FPLDomainError):
    """Raised when more than 3 players from the same club are selected."""
    def __init__(self, club: str, count: int, max_limit: int = 3) -> None:
        super().__init__(
            f"Club limit exceeded for {club}: Squad has {count} players (Max {max_limit})."
        )
        self.club = club
        self.count = count
        self.max_limit = max_limit


class InvalidSquadSizeError(FPLDomainError):
    """Raised when squad size is not exactly 15."""
    def __init__(self, count: int, expected: int = 15) -> None:
        super().__init__(f"Invalid squad size: expected {expected}, got {count}.")
        self.count = count
        self.expected = expected


class InvalidPositionCompositionError(FPLDomainError):
    """Raised when position requirements (2 GKP, 5 DEF, 5 MID, 3 FWD) are violated."""
    def __init__(self, position: str, count: int, expected: int) -> None:
        super().__init__(
            f"Position mismatch for {position}: Requires {expected}, got {count}."
        )
        self.position = position
        self.count = count
        self.expected = expected


class InvalidFormationError(FPLDomainError):
    """Raised when a starting XI formation violates FPL outfield constraints."""
    def __init__(self, formation: str) -> None:
        super().__init__(f"Illegal starting formation: {formation}")
        self.formation = formation


class PlayerNotFoundError(FPLDomainError):
    """Raised when a requested player cannot be located."""
    def __init__(self, player_id: int) -> None:
        super().__init__(f"Player #{player_id} not found in database.")
        self.player_id = player_id
