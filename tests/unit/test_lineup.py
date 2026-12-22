"""Unit and integration tests for squad lineup optimization, formation analysis, and what-if simulation."""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

from fpl_analyst.optimization.lineup import (
    analyze_all_formations,
    evaluate_formation,
    evaluate_squad_health,
    generate_squad_insights,
    optimize_squad_lineup,
    simulate_what_if_lineup,
    VALID_FORMATIONS,
)


@pytest.fixture
def sample_squad():
    """Create a realistic 15-player FPL squad (2 GKP, 5 DEF, 5 MID, 3 FWD)."""
    return [
        # 2 GKPs
        {"player_id": 1, "web_name": "Raya", "position": "GKP", "team": "Arsenal", "price": 5.5, "predicted_points": 4.8, "status": "a", "chance_of_playing": 100, "position_order": 1, "is_captain": False, "is_vice_captain": False, "selected_by_percent": 25.0, "form": 5.0, "fixture_difficulty_next_1": 2},
        {"player_id": 2, "web_name": "Fabianski", "position": "GKP", "team": "West Ham", "price": 4.0, "predicted_points": 2.5, "status": "a", "chance_of_playing": 100, "position_order": 12, "is_captain": False, "is_vice_captain": False, "selected_by_percent": 15.0, "form": 3.0, "fixture_difficulty_next_1": 4},
        # 5 DEFs
        {"player_id": 3, "web_name": "Gabriel", "position": "DEF", "team": "Arsenal", "price": 6.2, "predicted_points": 5.2, "status": "a", "chance_of_playing": 100, "position_order": 2, "is_captain": False, "is_vice_captain": False, "selected_by_percent": 30.0, "form": 5.5, "fixture_difficulty_next_1": 2},
        {"player_id": 4, "web_name": "Gvardiol", "position": "DEF", "team": "Man City", "price": 6.0, "predicted_points": 4.5, "status": "a", "chance_of_playing": 100, "position_order": 3, "is_captain": False, "is_vice_captain": False, "selected_by_percent": 22.0, "form": 4.5, "fixture_difficulty_next_1": 3},
        {"player_id": 5, "web_name": "Robinson", "position": "DEF", "team": "Fulham", "price": 4.7, "predicted_points": 3.8, "status": "a", "chance_of_playing": 100, "position_order": 4, "is_captain": False, "is_vice_captain": False, "selected_by_percent": 18.0, "form": 4.0, "fixture_difficulty_next_1": 2},
        {"player_id": 6, "web_name": "Aina", "position": "DEF", "team": "Nott'm Forest", "price": 4.6, "predicted_points": 3.2, "status": "a", "chance_of_playing": 100, "position_order": 13, "is_captain": False, "is_vice_captain": False, "selected_by_percent": 8.0, "form": 3.5, "fixture_difficulty_next_1": 3},
        {"player_id": 7, "web_name": "Bednarek", "position": "DEF", "team": "Southampton", "price": 4.0, "predicted_points": 2.0, "status": "d", "chance_of_playing": 50, "position_order": 14, "is_captain": False, "is_vice_captain": False, "selected_by_percent": 4.0, "form": 1.5, "fixture_difficulty_next_1": 5},
        # 5 MIDs
        {"player_id": 8, "web_name": "Salah", "position": "MID", "team": "Liverpool", "price": 12.8, "predicted_points": 8.5, "status": "a", "chance_of_playing": 100, "position_order": 5, "is_captain": True, "is_vice_captain": False, "selected_by_percent": 55.0, "form": 8.2, "fixture_difficulty_next_1": 2},
        {"player_id": 9, "web_name": "Palmer", "position": "MID", "team": "Chelsea", "price": 10.9, "predicted_points": 7.8, "status": "a", "chance_of_playing": 100, "position_order": 6, "is_captain": False, "is_vice_captain": True, "selected_by_percent": 50.0, "form": 7.5, "fixture_difficulty_next_1": 3},
        {"player_id": 10, "web_name": "Saka", "position": "MID", "team": "Arsenal", "price": 10.1, "predicted_points": 6.8, "status": "a", "chance_of_playing": 100, "position_order": 7, "is_captain": False, "is_vice_captain": False, "selected_by_percent": 35.0, "form": 6.0, "fixture_difficulty_next_1": 2},
        {"player_id": 11, "web_name": "Mbeumo", "position": "MID", "team": "Brentford", "price": 7.8, "predicted_points": 5.8, "status": "a", "chance_of_playing": 100, "position_order": 8, "is_captain": False, "is_vice_captain": False, "selected_by_percent": 28.0, "form": 5.5, "fixture_difficulty_next_1": 2},
        {"player_id": 12, "web_name": "Rogers", "position": "MID", "team": "Aston Villa", "price": 5.4, "predicted_points": 4.6, "status": "a", "chance_of_playing": 100, "position_order": 15, "is_captain": False, "is_vice_captain": False, "selected_by_percent": 9.5, "form": 5.0, "fixture_difficulty_next_1": 2},
        # 3 FWDs
        {"player_id": 13, "web_name": "Haaland", "position": "FWD", "team": "Man City", "price": 15.2, "predicted_points": 8.2, "status": "a", "chance_of_playing": 100, "position_order": 9, "is_captain": False, "is_vice_captain": False, "selected_by_percent": 65.0, "form": 7.0, "fixture_difficulty_next_1": 3},
        {"player_id": 14, "web_name": "Wood", "position": "FWD", "team": "Nott'm Forest", "price": 6.5, "predicted_points": 5.0, "status": "a", "chance_of_playing": 100, "position_order": 10, "is_captain": False, "is_vice_captain": False, "selected_by_percent": 20.0, "form": 5.5, "fixture_difficulty_next_1": 3},
        {"player_id": 15, "web_name": "Delap", "position": "FWD", "team": "Ipswich", "price": 5.6, "predicted_points": 3.8, "status": "i", "chance_of_playing": 0, "position_order": 11, "is_captain": False, "is_vice_captain": False, "selected_by_percent": 6.0, "form": 3.0, "fixture_difficulty_next_1": 4, "news": "Hamstring strain - Ruled out"},
    ]


def test_evaluate_formation(sample_squad):
    """Test evaluating a valid formation returns 11 starters, 4 bench, and valid roles."""
    res_352 = evaluate_formation(sample_squad, "3-5-2")
    assert res_352["is_valid"] is True
    assert len(res_352["starting_xi"]) == 11
    assert len(res_352["bench"]) == 4

    pos_counts = {"GKP": 0, "DEF": 0, "MID": 0, "FWD": 0}
    for p in res_352["starting_xi"]:
        pos_counts[p["position"]] += 1
    assert pos_counts == {"GKP": 1, "DEF": 3, "MID": 5, "FWD": 2}

    # First bench player should be the second GKP
    assert res_352["bench"][0]["position"] == "GKP"


def test_analyze_all_formations(sample_squad):
    """Test analyzing all 7 formations generates valid metrics and deltas."""
    results = analyze_all_formations(sample_squad, current_lineup_xp=55.0)
    assert len(results) == len(VALID_FORMATIONS)
    assert {r["formation"] for r in results} == set(VALID_FORMATIONS)

    # All formations should have 11 starters
    for r in results:
        assert r["starters_count"] == 11
        assert r["total_projected_points"] > 0
        assert "captain_name" in r

    # Results should be sorted by total_projected_points descending
    scores = [r["total_projected_points"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_optimize_squad_lineup_finds_best_formation(sample_squad):
    """Test full lineup optimization finds optimal starting XI, bench order, and tactical suggestions."""
    res = optimize_squad_lineup(sample_squad)

    assert "optimal_formation" in res
    assert res["optimal_formation"] in VALID_FORMATIONS
    assert len(res["optimal_starting_xi"]) == 11
    assert len(res["optimal_bench"]) == 4

    # Delap is injured (chance 0) - should NOT be in the optimal starting XI
    opt_starter_ids = {p["player_id"] for p in res["optimal_starting_xi"]}
    assert 15 not in opt_starter_ids  # Delap should be on the bench

    # Optimal captain should be Salah (highest xP = 8.5)
    assert res["optimal_captain"]["web_name"] == "Salah"

    # Vice captain should be valid, distinct from captain, and high availability
    assert res["optimal_vice_captain"]["player_id"] != res["optimal_captain"]["player_id"]
    assert res["optimal_vice_captain"]["chance_of_playing"] >= 75

    # Bench should have exact roles
    bench = res["optimal_bench"]
    assert bench[0]["position"] == "GKP"
    assert bench[0]["bench_order"] == 0
    assert bench[1]["bench_order"] == 1
    assert "Sub 1" in bench[1]["bench_role"]


def test_evaluate_squad_health(sample_squad):
    """Test squad health flags red for Delap (0%), amber for Bednarek (50%)."""
    cur_starters = [p for p in sample_squad if p["position_order"] <= 11]
    health = evaluate_squad_health(sample_squad, current_starters=cur_starters)

    red_pids = {p["player_id"] for p in health["red_flags"]}
    amber_pids = {p["player_id"] for p in health["amber_flags"]}

    assert 15 in red_pids  # Delap is ruled out
    assert 7 in amber_pids  # Bednarek is doubtful

    # Check alert for starting injured player (Delap position_order is 11)
    delap_flag = next(p for p in health["red_flags"] if p["player_id"] == 15)
    assert delap_flag["is_current_starter"] is True


def test_generate_squad_insights(sample_squad):
    """Test generation of differentials, sell candidates, and fixture opportunities."""
    cur_starters = [p for p in sample_squad if p["position_order"] <= 11]
    insights = generate_squad_insights(sample_squad, current_starters=cur_starters)

    diff_names = [d["web_name"] for d in insights["differentials"]]
    # Rogers has 9.5% ownership and 4.6 xP -> Differential!
    assert "Rogers" in diff_names

    sell_pids = [s["web_name"] for s in insights["sell_candidates"]]
    # Delap is injured with poor xP -> Sell candidate!
    assert "Delap" in sell_pids


def test_simulate_what_if_lineup_valid(sample_squad):
    """Test what-if simulator validates and scores a valid custom lineup."""
    # 1 GKP, 3 DEF, 5 MID, 2 FWD = 3-5-2
    starters = [1, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14]
    sim = simulate_what_if_lineup(
        squad_players=sample_squad,
        starting_ids=starters,
        captain_id=8,       # Salah
        vice_captain_id=13, # Haaland
    )

    assert sim["is_valid"] is True
    assert sim["formation"] == "3-5-2"
    assert len(sim["starting_xi"]) == 11
    assert len(sim["bench"]) == 4
    assert sim["captain"]["web_name"] == "Salah"
    assert sim["total_projected_points"] > sim["starting_xi_xp"]  # Captain bonus added


def test_simulate_what_if_lineup_invalid_positions(sample_squad):
    """Test what-if simulator rejects an invalid formation (e.g. 2 GKPs, only 2 DEFs)."""
    # 2 GKPs, 2 DEFs, 5 MID, 2 FWD = 11 players, but invalid FPL structure
    invalid_starters = [1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14]
    sim = simulate_what_if_lineup(
        squad_players=sample_squad,
        starting_ids=invalid_starters,
        captain_id=8,
        vice_captain_id=9,
    )

    assert sim["is_valid"] is False
    assert len(sim["errors"]) >= 2
    # Errors should mention Goalkeeper and Defenders
    err_text = " ".join(sim["errors"])
    assert "Goalkeeper" in err_text
    assert "Defenders" in err_text


def test_api_manager_team_and_what_if_endpoints(sample_squad):
    """Integration test verifying GET /api/v1/manager/{mid}/team and POST /api/v1/manager/{mid}/what-if."""
    from fpl_analyst.api.main import app
    from fpl_analyst.services.fpl_service import fpl_service as service
    client = TestClient(app)

    mock_team_data = {
        "manager": {"id": 1, "first_name": "Test", "last_name": "Manager", "name": "Test FC", "bank": 1.5, "team_value": 102.5},
        "gameweek": 11,
        "formation": "3-5-2",
        "starting_xi": sample_squad[:11],
        "bench": sample_squad[11:],
        "captain": sample_squad[7],       # Salah
        "vice_captain": sample_squad[8],  # Palmer
        "projected_points": 65.0,
        "optimal_lineup": {
            "formation": "3-5-2",
            "starting_xi": sample_squad[:11],
            "bench": sample_squad[11:],
            "captain": sample_squad[7],
            "vice_captain": sample_squad[8],
            "projected_points": 65.0,
        },
        "formation_analysis": [
            {"formation": fmt, "total_projected_points": 65.0, "starting_xi_xp": 56.5, "bench_xp": 10.0, "delta_vs_current": 0.0, "captain_name": "Salah", "starters_count": 11}
            for fmt in VALID_FORMATIONS
        ],
        "squad_health": {"red_flags": [], "amber_flags": [], "rotation_risks": [], "healthy_count": 15},
        "player_insights": {"differentials": [], "underperformers": [], "fixture_opportunities": [], "sell_candidates": []},
        "tactical_suggestions": [],
        "squad": sample_squad,
    }

    with patch.object(service, "get_manager_team_data", return_value=mock_team_data):
        # 1. GET /api/v1/manager/1/team
        res = client.get("/api/v1/manager/1/team")
        assert res.status_code == 200
        data = res.json()
        assert "optimal_lineup" in data
        assert "formation_analysis" in data
        assert "squad_health" in data
        assert len(data["formation_analysis"]) == 7

        # 2. POST /api/v1/manager/1/what-if
        # Valid 3-5-2 lineup (1 GKP, 3 DEF, 5 MID, 2 FWD)
        valid_starters = [1, 3, 4, 5, 8, 9, 10, 11, 12, 13, 14]
        req_payload = {
            "starting_ids": valid_starters,
            "captain_id": 8,       # Salah
            "vice_captain_id": 13, # Haaland
        }
        what_if_res = client.post("/api/v1/manager/1/what-if", json=req_payload)
        assert what_if_res.status_code == 200
        sim_data = what_if_res.json()
        assert sim_data["is_valid"] is True
        assert sim_data["formation"] == "3-5-2"
        assert "total_projected_points" in sim_data
        assert "delta_vs_current" in sim_data


def test_optimize_squad_lineup_handles_nan_chance_and_fields(sample_squad):
    """Test optimizer gracefully handles NaN chance of playing, NaN news, and NaN form."""
    import numpy as np
    nan_squad = []
    for p in sample_squad:
        p_copy = dict(p)
        # Introduce NaNs typical of raw FPL data
        p_copy["chance_of_playing"] = np.nan
        p_copy["news"] = None
        p_copy["form"] = np.nan
        nan_squad.append(p_copy)

    # Delap marked as injured status
    nan_squad[14]["status"] = "i"

    res = optimize_squad_lineup(nan_squad)
    assert res["optimal_formation"] in VALID_FORMATIONS
    assert len(res["optimal_starting_xi"]) == 11
    assert len(res["optimal_bench"]) == 4
    assert res["squad_health"]["total_flagged"] >= 1
