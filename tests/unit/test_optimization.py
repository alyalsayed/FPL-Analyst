"""Unit tests for squad optimization and starting XI selection using PuLP."""

import pytest
import pandas as pd
from fpl_analyst.optimization.squad import optimize_squad, optimize_starting_xi


class TestOptimizeSquad:
    """Test integer programming squad selection under budget and squad composition constraints."""

    @pytest.fixture
    def realistic_predictions_df(self):
        """Generate a realistic player dataset with valid position counts."""
        teams = ["Arsenal", "Chelsea", "Liverpool", "Man City", "Aston Villa", "Newcastle", "Spurs", "Brighton"]
        positions_pool = {
            "GKP": 6,
            "DEF": 15,
            "MID": 15,
            "FWD": 10,
        }

        records = []
        pid = 1
        for pos, count in positions_pool.items():
            for i in range(count):
                team = teams[pid % len(teams)]
                price = round(4.0 + (pid * 0.4) % 8.5, 1)
                predicted = round(2.0 + (pid * 0.75) % 8.0, 2)
                records.append({
                    "player_id": pid,
                    "web_name": f"Player_{pid}",
                    "position": pos,
                    "team": team,
                    "price": price,
                    "predicted_points": predicted,
                    "availability": 1.0,
                })
                pid += 1

        return pd.DataFrame(records)

    def test_squad_size_and_composition(self, realistic_predictions_df):
        res = optimize_squad(realistic_predictions_df, budget=100.0)
        squad = res["squad"]

        assert len(squad) == 15
        positions = [p["position"] for p in squad]
        assert positions.count("GKP") == 2
        assert positions.count("DEF") == 5
        assert positions.count("MID") == 5
        assert positions.count("FWD") == 3

    def test_budget_limit(self, realistic_predictions_df):
        budget = 95.0
        res = optimize_squad(realistic_predictions_df, budget=budget)
        assert res["total_cost"] <= budget + 1e-5

    def test_club_limit(self, realistic_predictions_df):
        res = optimize_squad(realistic_predictions_df, max_per_team=3)
        from collections import Counter
        team_counts = Counter(p["team"] for p in res["squad"])
        for team, count in team_counts.items():
            assert count <= 3, f"Team {team} exceeded limit with {count} players"

    def test_starting_xi_and_captaincy(self, realistic_predictions_df):
        res = optimize_squad(realistic_predictions_df)
        assert len(res["starting_xi"]) == 11
        assert len(res["bench"]) == 4

        cap = res["captain"]
        vice = res["vice_captain"]
        assert cap is not None
        assert vice is not None
        assert cap["player_id"] != vice["player_id"]


class TestOptimizeStartingXI:
    """Test Starting XI selection rules and valid formation enforcement."""

    def test_valid_xi_and_formation(self):
        squad = [
            {"player_id": i, "web_name": f"P{i}", "position": pos, "team": f"Team_{i%5}", "price": 5.0, "predicted_points": float(i + 1)}
            for i, pos in enumerate([
                "GKP", "GKP",
                "DEF", "DEF", "DEF", "DEF", "DEF",
                "MID", "MID", "MID", "MID", "MID",
                "FWD", "FWD", "FWD",
            ])
        ]

        result = optimize_starting_xi(squad)
        xi = result["starting_xi"]
        assert len(xi) == 11

        xi_positions = [p["position"] for p in xi]
        assert xi_positions.count("GKP") == 1
        assert xi_positions.count("DEF") >= 3
        assert xi_positions.count("FWD") >= 1
        assert result["formation"] in ["3-4-3", "3-5-2", "4-3-3", "4-4-2", "4-5-1", "5-3-2", "5-4-1"]
