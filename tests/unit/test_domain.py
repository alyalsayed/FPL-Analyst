"""Unit tests for FPL domain entities, value objects, rules, and exceptions."""

import pytest
from fpl_analyst.domain import (
    Position,
    PlayerStatus,
    Formation,
    Player,
    BudgetExceededError,
    ClubLimitExceededError,
    InvalidSquadSizeError,
    validate_budget,
    validate_club_limit,
    validate_squad_size,
    validate_starting_xi_formation,
    calculate_selling_price,
    calculate_transfer_hits,
    accumulate_free_transfers,
)


def test_position_enum():
    assert Position.GKP.value == "GKP"
    assert Position.from_element_type(1) == Position.GKP
    assert Position.from_element_type(2) == Position.DEF
    assert Position.from_element_type(3) == Position.MID
    assert Position.from_element_type(4) == Position.FWD

    with pytest.raises(ValueError):
        Position.from_element_type(99)


def test_formation_properties():
    f = Formation(defenders=3, midfielders=5, forwards=2)
    assert f.name == "3-5-2"
    assert f.defenders == 3
    assert f.midfielders == 5
    assert f.forwards == 2
    parsed = Formation.parse("4-3-3")
    assert parsed.name == "4-3-3"


def test_calculate_selling_price():
    # Price rise 5.0 -> 6.0: profit is 1.0, 50% is 0.5 -> 5.5
    assert calculate_selling_price(purchase_price=5.0, current_price=6.0) == 5.5
    # Price fall 6.0 -> 5.0: selling price is current price 5.0
    assert calculate_selling_price(purchase_price=6.0, current_price=5.0) == 5.0
    # No price change
    assert calculate_selling_price(purchase_price=5.0, current_price=5.0) == 5.0


def test_calculate_transfer_hits():
    # 1 transfer with 1 FT -> 0 hits, 0 penalty
    hits, penalty = calculate_transfer_hits(transfers_made=1, free_transfers=1)
    assert hits == 0
    assert penalty == 0

    # 2 transfers with 1 FT -> 1 hit, 4 pts penalty
    hits, penalty = calculate_transfer_hits(transfers_made=2, free_transfers=1)
    assert hits == 1
    assert penalty == 4

    # 3 transfers with 1 FT -> 2 hits, 8 pts penalty
    hits, penalty = calculate_transfer_hits(transfers_made=3, free_transfers=1)
    assert hits == 2
    assert penalty == 8


def test_accumulate_free_transfers():
    # Rolled 1 FT (0 used) -> becomes 2
    assert accumulate_free_transfers(current_ft=1, ft_used=0) == 2
    # Used 1 FT -> remaining 0 + 1 = 1 next week
    assert accumulate_free_transfers(current_ft=1, ft_used=1) == 1
    # Max banked free transfers is 5 in modern FPL
    assert accumulate_free_transfers(current_ft=5, ft_used=0) == 5


def test_validate_budget_raises():
    with pytest.raises(BudgetExceededError):
        validate_budget(total_cost=105.0, available_funds=100.0)


def test_validate_club_limit_raises():
    # 4 players from ARS
    players = [
        {"id": 1, "team": "ARS"},
        {"id": 2, "team": "ARS"},
        {"id": 3, "team": "ARS"},
        {"id": 4, "team": "ARS"},
    ]
    with pytest.raises(ClubLimitExceededError):
        validate_club_limit(players, max_per_club=3)


def test_validate_squad_size():
    assert validate_squad_size([{"id": i} for i in range(15)]) is True
    with pytest.raises(InvalidSquadSizeError):
        validate_squad_size([{"id": i} for i in range(14)])
