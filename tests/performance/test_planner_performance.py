"""Performance tests for multi-GW transfer planner and lineup optimization."""

import time
import pandas as pd
import pytest

from fpl_analyst.optimization.multi_gw_planner import MultiGWTransferPlanner
from fpl_analyst.optimization.lineup import optimize_squad_lineup


@pytest.fixture
def dummy_squad():
    squad = [
        {"id": 1, "web_name": "Raya", "position": "GKP", "team": 1, "now_cost": 55, "predicted_points": 5.0, "chance_of_playing_this_round": 100},
        {"id": 2, "web_name": "Fabianski", "position": "GKP", "team": 19, "now_cost": 40, "predicted_points": 1.5, "chance_of_playing_this_round": 100},
        {"id": 3, "web_name": "Saliba", "position": "DEF", "team": 1, "now_cost": 60, "predicted_points": 5.5, "chance_of_playing_this_round": 100},
        {"id": 4, "web_name": "Gabriel", "position": "DEF", "team": 1, "now_cost": 62, "predicted_points": 5.2, "chance_of_playing_this_round": 100},
        {"id": 5, "web_name": "Alexander-Arnold", "position": "DEF", "team": 11, "now_cost": 70, "predicted_points": 6.0, "chance_of_playing_this_round": 100},
        {"id": 6, "web_name": "Gvardiol", "position": "DEF", "team": 13, "now_cost": 60, "predicted_points": 4.5, "chance_of_playing_this_round": 100},
        {"id": 7, "web_name": "Konsa", "position": "DEF", "team": 2, "now_cost": 45, "predicted_points": 3.8, "chance_of_playing_this_round": 100},
        {"id": 8, "web_name": "Saka", "position": "MID", "team": 1, "now_cost": 100, "predicted_points": 7.5, "chance_of_playing_this_round": 100},
        {"id": 9, "web_name": "Palmer", "position": "MID", "team": 6, "now_cost": 110, "predicted_points": 8.0, "chance_of_playing_this_round": 100},
        {"id": 10, "web_name": "Mbeumo", "position": "MID", "team": 4, "now_cost": 75, "predicted_points": 6.2, "chance_of_playing_this_round": 100},
        {"id": 11, "web_name": "Rogers", "position": "MID", "team": 2, "now_cost": 55, "predicted_points": 5.0, "chance_of_playing_this_round": 100},
        {"id": 12, "web_name": "Semenyo", "position": "MID", "team": 3, "now_cost": 55, "predicted_points": 4.8, "chance_of_playing_this_round": 100},
        {"id": 13, "web_name": "Haaland", "position": "FWD", "team": 13, "now_cost": 150, "predicted_points": 9.0, "chance_of_playing_this_round": 100},
        {"id": 14, "web_name": "Watkins", "position": "FWD", "team": 2, "now_cost": 90, "predicted_points": 6.8, "chance_of_playing_this_round": 100},
        {"id": 15, "web_name": "Wood", "position": "FWD", "team": 15, "now_cost": 65, "predicted_points": 5.8, "chance_of_playing_this_round": 100},
    ]
    for p in squad:
        p["player_id"] = p["id"]
        p["price"] = p["now_cost"] / 10.0
        p["selling_price"] = p["price"]
        p["effective_xp"] = p["predicted_points"]
    return squad


@pytest.fixture
def dummy_pool(dummy_squad):
    extra = [
        {"id": 16, "web_name": "Salah", "position": "MID", "team": 11, "now_cost": 128, "predicted_points": 8.5, "chance_of_playing_this_round": 100},
        {"id": 17, "web_name": "Son", "position": "MID", "team": 17, "now_cost": 98, "predicted_points": 6.5, "chance_of_playing_this_round": 100},
        {"id": 18, "web_name": "Isak", "position": "FWD", "team": 14, "now_cost": 85, "predicted_points": 7.0, "chance_of_playing_this_round": 100},
    ]
    df = pd.DataFrame(dummy_squad + extra)
    df["player_id"] = df["id"]
    return df


def test_lineup_optimization_performance(dummy_squad):
    """Lineup optimization across all formations should complete in < 200ms."""
    start = time.perf_counter()
    result = optimize_squad_lineup(dummy_squad)
    elapsed = time.perf_counter() - start

    assert result is not None
    assert "optimal_starting_xi" in result
    assert len(result["optimal_starting_xi"]) == 11
    assert elapsed < 0.2


def test_multi_gw_planner_performance(dummy_squad, dummy_pool):
    """Multi-GW planner horizon 3 should complete in under 2 seconds."""
    preds = {12: dummy_pool, 13: dummy_pool, 14: dummy_pool}
    planner = MultiGWTransferPlanner(
        current_squad=dummy_squad,
        bank=1.0,
        free_transfers=1,
        start_gw=12,
        horizon=3,
        predictions_by_gw=preds,
        fixtures_df=pd.DataFrame(),
    )
    start = time.perf_counter()
    plan = planner.generate_optimal_plan()
    elapsed = time.perf_counter() - start

    assert plan is not None
    assert len(plan.steps) == 3
    assert elapsed < 2.0
