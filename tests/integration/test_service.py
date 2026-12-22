"""Unit tests for FPLService business logic, caching, and analytics."""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch

from fpl_analyst.services.fpl_service import FPLService


@pytest.fixture
def mock_service():
    """Create an isolated FPLService instance with synthetic in-memory DataFrames."""
    service = FPLService()

    # Synthetic gameweeks
    service.gameweeks_df = pd.DataFrame([
        {"id": 10, "name": "Gameweek 10", "deadline_time": "2024-11-02T11:00:00Z", "is_current": False, "is_next": False, "finished": True},
        {"id": 11, "name": "Gameweek 11", "deadline_time": "2024-11-09T11:00:00Z", "is_current": True, "is_next": False, "finished": False},
        {"id": 12, "name": "Gameweek 12", "deadline_time": "2024-11-23T11:00:00Z", "is_current": False, "is_next": True, "finished": False},
    ])

    # Synthetic teams
    service.teams_df = pd.DataFrame([
        {"id": 1, "name": "Arsenal", "short_name": "ARS"},
        {"id": 2, "name": "Aston Villa", "short_name": "AVL"},
        {"id": 3, "name": "Chelsea", "short_name": "CHE"},
        {"id": 4, "name": "Liverpool", "short_name": "LIV"},
        {"id": 5, "name": "Man City", "short_name": "MCI"},
    ])

    # Synthetic fixtures
    service.fixtures_df = pd.DataFrame([
        {"id": 101, "event": 11, "team_h": 1, "team_a": 2, "team_h_difficulty": 3, "team_a_difficulty": 4},
        {"id": 102, "event": 11, "team_h": 3, "team_a": 4, "team_h_difficulty": 4, "team_a_difficulty": 4},
        {"id": 103, "event": 12, "team_h": 4, "team_a": 1, "team_h_difficulty": 4, "team_a_difficulty": 4},
        {"id": 104, "event": 12, "team_h": 2, "team_a": 5, "team_h_difficulty": 5, "team_a_difficulty": 2},
    ])

    # Synthetic players
    service.players_df = pd.DataFrame([
        {
            "id": 1,
            "web_name": "Saka",
            "team": 1,
            "team_name": "Arsenal",
            "position": "MID",
            "now_cost": 100,
            "status": "a",
            "chance_of_playing_next_round": 100,
            "selected_by_percent": "35.5",
            "form": "6.2",
            "total_points": 75,
            "news": "",
        },
        {
            "id": 2,
            "web_name": "Salah",
            "team": 4,
            "team_name": "Liverpool",
            "position": "MID",
            "now_cost": 128,
            "status": "a",
            "chance_of_playing_next_round": 100,
            "selected_by_percent": "52.0",
            "form": "9.0",
            "total_points": 95,
            "news": "",
        },
        {
            "id": 3,
            "web_name": "Odegaard",
            "team": 1,
            "team_name": "Arsenal",
            "position": "MID",
            "now_cost": 82,
            "status": "i",
            "chance_of_playing_next_round": 0,
            "selected_by_percent": "7.5",
            "form": "1.0",
            "total_points": 18,
            "news": "Ankle injury - Expected return late November",
        },
        {
            "id": 4,
            "web_name": "Rogers",
            "team": 2,
            "team_name": "Aston Villa",
            "position": "MID",
            "now_cost": 54,
            "status": "a",
            "chance_of_playing_next_round": 100,
            "selected_by_percent": "8.2",
            "form": "5.5",
            "total_points": 48,
            "news": "",
        },
    ])

    return service


class TestFPLService:
    """Test FPLService core logic, gameweek detection, caching, and intelligence engines."""

    def test_determine_target_gameweek_prefers_is_next(self, mock_service):
        target_gw = mock_service.determine_target_gameweek()
        assert target_gw == 12

    def test_determine_target_gameweek_falls_back_to_current_plus_one(self, mock_service):
        mock_service.gameweeks_df.loc[mock_service.gameweeks_df["is_next"] == True, "is_next"] = False
        target_gw = mock_service.determine_target_gameweek()
        assert target_gw == 12  # current is 11 + 1 = 12

    def test_get_gameweek_overview_structure_and_caching(self, mock_service):
        # Mock compute_predictions
        mock_preds = pd.DataFrame([
            {"predicted_points": 6.5},
            {"predicted_points": 4.5},
        ])
        mock_service.compute_predictions = MagicMock(return_value=mock_preds)

        overview = mock_service.get_gameweek_overview(11)
        assert overview["gameweek"] == 11
        assert overview["fixture_count"] == 2
        assert overview["avg_predicted_points"] == 5.5
        assert len(overview["alerts"]) > 0

        # Verify caching (calling second time returns from cache)
        overview_cached = mock_service.get_gameweek_overview(11)
        assert overview_cached == overview
        assert mock_service.compute_predictions.call_count == 1

    def test_get_fdr_matrix(self, mock_service):
        matrix = mock_service.get_fdr_matrix(start_gw=11, count=2)
        assert "gameweeks" in matrix
        assert matrix["gameweeks"] == [11, 12]
        assert "teams" in matrix
        assert len(matrix["teams"]) == 5
        assert "easiest_teams" in matrix
        assert "hardest_teams" in matrix
        # Check fixture run structure for Arsenal (team_id 1)
        ars_run = next(t for t in matrix["teams"] if t["team_id"] == 1)
        assert len(ars_run["fixtures"]) == 2
        assert ars_run["fixtures"][0]["gameweek"] == 11
        assert ars_run["fixtures"][0]["is_home"] is True

    def test_get_injury_alerts(self, mock_service):
        alerts = mock_service.get_injury_alerts()
        assert alerts["total_flagged"] >= 1
        assert len(alerts["injured"]) >= 1
        injured_player = alerts["injured"][0]
        assert injured_player["web_name"] == "Odegaard"
        assert injured_player["status"] == "i"
        assert injured_player["chance_of_playing_next_round"] == 0

    def test_get_captain_recommendations(self, mock_service):
        mock_preds = pd.DataFrame([
            {
                "player_id": 2,
                "web_name": "Salah",
                "team": "Liverpool",
                "position": "MID",
                "price": 12.8,
                "predicted_points": 8.5,
                "form_3gw": 9.0,
                "is_home_next": 1,
                "fixture_difficulty_next_1": 2,
                "availability": 1.0,
                "ownership_pct": 52.0,
            },
            {
                "player_id": 1,
                "web_name": "Saka",
                "team": "Arsenal",
                "position": "MID",
                "price": 10.0,
                "predicted_points": 6.8,
                "form_3gw": 6.2,
                "is_home_next": 1,
                "fixture_difficulty_next_1": 3,
                "availability": 1.0,
                "ownership_pct": 35.5,
            },
        ])
        mock_service.compute_predictions = MagicMock(return_value=mock_preds)

        recs = mock_service.get_captain_recommendations(11, n=2)
        assert recs["recommended_captain"]["web_name"] == "Salah"
        assert recs["recommended_captain"]["captain_points_2x"] == 17.0
        assert recs["best_overall"]["web_name"] == "Salah"
        assert recs["recommended_vice_captain"]["web_name"] == "Saka"
        assert recs["recommended_captain"]["ceiling_p90"] >= recs["recommended_captain"]["floor_p10"]
        assert recs["recommended_captain"]["return_probability_pct"] > 0

    def test_get_differential_picks(self, mock_service):
        mock_preds = pd.DataFrame([
            {
                "player_id": 2,
                "web_name": "Salah",
                "team": "Liverpool",
                "position": "MID",
                "price": 12.8,
                "predicted_points": 8.5,
                "form_3gw": 9.0,
                "is_home_next": 1,
                "fixture_difficulty_next_1": 2,
                "ownership_pct": 52.0,  # Highly owned, should be excluded
            },
            {
                "player_id": 4,
                "web_name": "Rogers",
                "team": "Aston Villa",
                "position": "MID",
                "price": 5.4,
                "predicted_points": 5.5,
                "form_3gw": 5.5,
                "is_home_next": 0,
                "fixture_difficulty_next_1": 4,
                "ownership_pct": 8.2,   # Under 12%, should be included
            },
        ])
        mock_service.compute_predictions = MagicMock(return_value=mock_preds)

        diffs = mock_service.get_differential_picks(11, max_ownership=12.0)
        assert len(diffs) == 1
        assert diffs[0]["web_name"] == "Rogers"
        assert diffs[0]["ownership_pct"] <= 12.0
