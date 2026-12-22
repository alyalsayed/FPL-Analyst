"""Unit tests for feature engineering and temporal anti-leakage logic."""

import pytest
import numpy as np
import pandas as pd

from fpl_analyst.ml.features import build_features, FEATURE_COLUMNS


class TestBuildFeatures:
    """Test feature construction, rolling calculations, and leakage prevention."""

    @pytest.fixture
    def sample_data(self):
        players_df = pd.DataFrame({
            "id": [1, 2],
            "web_name": ["Salah", "Haaland"],
            "team_id": [10, 11],
            "team_name": ["Liverpool", "Man City"],
            "position": ["MID", "FWD"],
            "now_cost": [130, 140],
            "selected_by_percent": [45.0, 60.0],
            "status": ["a", "a"],
            "chance_of_playing_next_round": [100, 100],
            "news": ["", ""],
            "form": [8.5, 9.0],
            "points_per_game": [7.0, 8.0],
            "total_points": [140, 160],
            "minutes": [900, 850],
            "goals_scored": [10, 12],
            "assists": [5, 3],
            "clean_sheets": [2, 0],
            "ict_index": [120.0, 130.0],
            "influence": [400.0, 420.0],
            "creativity": [350.0, 200.0],
            "threat": [500.0, 600.0],
            "ep_next": [6.5, 7.0],
            "ep_this": [6.2, 6.8],
            "transfers_in_event": [50000, 30000],
            "transfers_out_event": [10000, 5000],
        })

        history = {
            1: pd.DataFrame({
                "round": list(range(1, 11)),
                "total_points": [8, 2, 12, 5, 7, 10, 3, 6, 9, 4],
                "minutes": [90] * 10,
                "goals_scored": [1, 0, 2, 0, 1, 1, 0, 0, 1, 0],
                "assists": [0, 0, 1, 1, 0, 1, 0, 1, 0, 0],
                "clean_sheets": [0, 0, 0, 1, 0, 0, 1, 0, 0, 1],
                "goals_conceded": [1, 2, 0, 0, 1, 1, 0, 2, 1, 0],
                "bonus": [3, 0, 3, 0, 1, 2, 0, 0, 2, 0],
                "bps": [35, 15, 40, 20, 25, 30, 12, 18, 32, 16],
                "influence": [50, 20, 60, 25, 35, 45, 15, 30, 40, 20],
                "creativity": [40, 30, 50, 35, 30, 45, 20, 35, 40, 25],
                "threat": [60, 30, 70, 20, 45, 55, 10, 25, 50, 15],
                "ict_index": [15, 8, 18, 8, 11, 14, 5, 9, 13, 6],
                "value": [130] * 10,
                "selected": [1000000] * 10,
                "transfers_in": [5000] * 10,
                "transfers_out": [3000] * 10,
                "opponent_team": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                "was_home": [True, False] * 5,
            }),
            2: pd.DataFrame({
                "round": list(range(1, 11)),
                "total_points": [10, 5, 8, 12, 3, 9, 6, 7, 11, 2],
                "minutes": [90] * 10,
                "goals_scored": [1, 0, 1, 2, 0, 1, 0, 1, 2, 0],
                "assists": [1, 1, 0, 0, 0, 1, 1, 0, 0, 0],
                "clean_sheets": [0] * 10,
                "goals_conceded": [1] * 10,
                "bonus": [3, 0, 2, 3, 0, 2, 0, 1, 3, 0],
                "bps": [38, 20, 30, 42, 10, 32, 18, 25, 40, 8],
                "influence": [55, 25, 40, 60, 15, 45, 20, 35, 55, 10],
                "creativity": [20, 15, 10, 25, 5, 20, 15, 10, 20, 5],
                "threat": [70, 35, 50, 75, 15, 55, 25, 45, 65, 10],
                "ict_index": [14, 7, 10, 16, 4, 12, 6, 9, 14, 3],
                "value": [140] * 10,
                "selected": [1500000] * 10,
                "transfers_in": [8000] * 10,
                "transfers_out": [2000] * 10,
                "opponent_team": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                "was_home": [False, True] * 5,
            }),
        }

        fixtures_df = pd.DataFrame({
            "id": list(range(1, 6)),
            "event": [11, 11, 12, 12, 13],
            "team_h": [10, 12, 11, 10, 10],
            "team_a": [11, 13, 10, 14, 15],
            "team_h_difficulty": [3, 2, 4, 2, 3],
            "team_a_difficulty": [4, 3, 3, 3, 2],
            "team_h_score": [None] * 5,
            "team_a_score": [None] * 5,
            "finished": [False] * 5,
            "kickoff_time": [None] * 5,
        })

        teams_df = pd.DataFrame({
            "id": [10, 11, 12, 13, 14, 15],
            "name": ["Liverpool", "Man City", "Arsenal", "Chelsea", "Man Utd", "Spurs"],
            "short_name": ["LIV", "MCI", "ARS", "CHE", "MUN", "TOT"],
            "strength_attack_home": [1350, 1340, 1300, 1280, 1250, 1260],
            "strength_attack_away": [1320, 1310, 1280, 1260, 1230, 1240],
            "strength_defence_home": [1300, 1320, 1310, 1270, 1240, 1250],
            "strength_defence_away": [1250, 1290, 1270, 1240, 1210, 1220],
        })

        understat_df = pd.DataFrame({
            "id": [1, 2],
            "player_name": ["Salah", "Haaland"],
            "team": ["Liverpool", "Manchester City"],
            "xG": [8.5, 12.0],
            "xA": [4.2, 1.5],
            "npxG": [7.0, 10.5],
            "shots": [45, 50],
            "key_passes": [30, 15],
            "games": [10, 10],
            "time": [900, 850],
        })

        return players_df, history, fixtures_df, teams_df, understat_df

    def test_build_features_returns_dataframe(self, sample_data):
        players_df, history, fixtures_df, teams_df, understat_df = sample_data
        result = build_features(players_df, history, fixtures_df, teams_df, understat_df, target_gameweek=11)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_feature_columns_present(self, sample_data):
        players_df, history, fixtures_df, teams_df, understat_df = sample_data
        result = build_features(players_df, history, fixtures_df, teams_df, understat_df, target_gameweek=11)
        for col in FEATURE_COLUMNS:
            assert col in result.columns, f"Missing required feature column: {col}"

    def test_no_data_leakage(self, sample_data):
        """Features for GW11 must use only GW1-10 data."""
        players_df, history, fixtures_df, teams_df, understat_df = sample_data
        result = build_features(players_df, history, fixtures_df, teams_df, understat_df, target_gameweek=11)
        salah = result[result["player_id"] == 1].iloc[0]
        # Form 3gw should match mean of round 8, 9, 10 points (6, 9, 4) -> 6.33
        expected_form_3 = np.mean([6, 9, 4])
        assert abs(salah["form_3gw"] - expected_form_3) < 0.05

    def test_no_infinite_values(self, sample_data):
        players_df, history, fixtures_df, teams_df, understat_df = sample_data
        result = build_features(players_df, history, fixtures_df, teams_df, understat_df, target_gameweek=11)
        for col in FEATURE_COLUMNS:
            assert not np.any(np.isinf(result[col].values)), f"Infinite values detected in column {col}"
