"""Unit tests for Captaincy Decision Engine, Monte Carlo simulation, and strategy backtesting."""

import pytest
import numpy as np
import pandas as pd

from fpl_analyst.analysis.captaincy import (
    CaptainCandidate,
    CaptaincyEngine,
    simulate_player_outcomes,
    backtest_captaincy_strategies,
)


class TestSimulation:
    """Test Monte Carlo outcome simulation and probability estimation."""

    def test_simulation_statistics_bounds(self):
        stats = simulate_player_outcomes(
            predicted_points=7.5,
            expected_minutes=90,
            position="MID",
            xG_per90=0.55,
            xA_per90=0.35,
            is_penalty_taker=True,
            fdr=2.0,
            is_home=True,
            n_simulations=2000,
            random_seed=42,
        )

        assert stats["floor_p10"] >= 0.0
        assert stats["ceiling_p90"] >= stats["floor_p10"]
        assert 0.0 <= stats["return_probability_pct"] <= 100.0
        assert 0.0 <= stats["haul_probability_pct"] <= 100.0
        assert 0.0 <= stats["blank_probability_pct"] <= 100.0
        assert stats["risk_level"] in ("Low", "Moderate", "High")

    def test_penalty_and_home_advantage_increases_ceiling(self):
        stats_premium = simulate_player_outcomes(
            predicted_points=8.0,
            expected_minutes=90,
            position="FWD",
            xG_per90=0.70,
            xA_per90=0.20,
            is_penalty_taker=True,
            fdr=2.0,
            is_home=True,
            n_simulations=2000,
            random_seed=42,
        )

        stats_modest = simulate_player_outcomes(
            predicted_points=4.0,
            expected_minutes=90,
            position="FWD",
            xG_per90=0.20,
            xA_per90=0.10,
            is_penalty_taker=False,
            fdr=4.0,
            is_home=False,
            n_simulations=2000,
            random_seed=42,
        )

        assert stats_premium["ceiling_p90"] > stats_modest["ceiling_p90"]
        assert stats_premium["haul_probability_pct"] > stats_modest["haul_probability_pct"]
        assert stats_premium["blank_probability_pct"] < stats_modest["blank_probability_pct"]

    def test_low_expected_minutes_triggers_high_risk(self):
        stats_benched = simulate_player_outcomes(
            predicted_points=3.0,
            expected_minutes=35,
            position="MID",
            xG_per90=0.30,
            xA_per90=0.20,
            is_penalty_taker=False,
            fdr=3.0,
            is_home=True,
            n_simulations=1000,
            random_seed=42,
        )
        assert stats_benched["risk_level"] == "High"


class TestCaptaincyEngine:
    """Test ranking strictly by xP, archetype assignment, and vice-captain logic."""

    @pytest.fixture
    def mock_pool(self):
        """Create a mock candidate pool with 12 players."""
        records = [
            {
                "player_id": 1,
                "web_name": "Haaland",
                "team": "Man City",
                "position": "FWD",
                "price": 15.2,
                "predicted_points": 9.2,
                "form_3gw": 8.0,
                "fixture_difficulty_next_1": 2.0,
                "is_home_next": 1,
                "availability": 1.0,
                "ownership_pct": 65.0,
                "xG_per90": 0.85,
                "xA_per90": 0.15,
            },
            {
                "player_id": 2,
                "web_name": "Salah",
                "team": "Liverpool",
                "position": "MID",
                "price": 12.8,
                "predicted_points": 8.5,
                "form_3gw": 7.5,
                "fixture_difficulty_next_1": 2.0,
                "is_home_next": 1,
                "availability": 1.0,
                "ownership_pct": 48.0,
                "xG_per90": 0.65,
                "xA_per90": 0.40,
            },
            {
                "player_id": 3,
                "web_name": "Palmer",
                "team": "Chelsea",
                "position": "MID",
                "price": 10.8,
                "predicted_points": 7.8,
                "form_3gw": 9.0,
                "fixture_difficulty_next_1": 3.0,
                "is_home_next": 0,
                "availability": 1.0,
                "ownership_pct": 55.0,
                "xG_per90": 0.50,
                "xA_per90": 0.45,
            },
            {
                "player_id": 4,
                "web_name": "Saka",
                "team": "Arsenal",
                "position": "MID",
                "price": 10.1,
                "predicted_points": 7.2,
                "form_3gw": 6.5,
                "fixture_difficulty_next_1": 2.0,
                "is_home_next": 1,
                "availability": 1.0,
                "ownership_pct": 32.0,
                "xG_per90": 0.45,
                "xA_per90": 0.40,
            },
            {
                "player_id": 5,
                "web_name": "Mbeumo",
                "team": "Brentford",
                "position": "MID",
                "price": 7.6,
                "predicted_points": 6.8,
                "form_3gw": 7.0,
                "fixture_difficulty_next_1": 2.0,
                "is_home_next": 1,
                "availability": 1.0,
                "ownership_pct": 11.5,  # Differential (<15%)
                "xG_per90": 0.50,
                "xA_per90": 0.25,
            },
            {
                "player_id": 6,
                "web_name": "Son",
                "team": "Spurs",
                "position": "MID",
                "price": 9.9,
                "predicted_points": 6.5,
                "form_3gw": 5.5,
                "fixture_difficulty_next_1": 3.0,
                "is_home_next": 0,
                "availability": 1.0,
                "ownership_pct": 14.0,
                "xG_per90": 0.40,
                "xA_per90": 0.35,
            },
            {
                "player_id": 7,
                "web_name": "Watkins",
                "team": "Aston Villa",
                "position": "FWD",
                "price": 9.0,
                "predicted_points": 6.2,
                "form_3gw": 6.0,
                "fixture_difficulty_next_1": 2.0,
                "is_home_next": 1,
                "availability": 1.0,
                "ownership_pct": 28.0,
                "xG_per90": 0.50,
                "xA_per90": 0.20,
            },
            {
                "player_id": 8,
                "web_name": "Solanke",
                "team": "Spurs",
                "position": "FWD",
                "price": 7.6,
                "predicted_points": 5.8,
                "form_3gw": 5.0,
                "fixture_difficulty_next_1": 3.0,
                "is_home_next": 0,
                "availability": 1.0,
                "ownership_pct": 18.0,
                "xG_per90": 0.45,
                "xA_per90": 0.15,
            },
            {
                "player_id": 9,
                "web_name": "Isak",
                "team": "Newcastle",
                "position": "FWD",
                "price": 8.4,
                "predicted_points": 5.5,
                "form_3gw": 4.5,
                "fixture_difficulty_next_1": 4.0,
                "is_home_next": 0,
                "availability": 1.0,
                "ownership_pct": 22.0,
                "xG_per90": 0.45,
                "xA_per90": 0.10,
            },
            {
                "player_id": 10,
                "web_name": "Bowen",
                "team": "West Ham",
                "position": "MID",
                "price": 7.5,
                "predicted_points": 5.2,
                "form_3gw": 5.0,
                "fixture_difficulty_next_1": 3.0,
                "is_home_next": 1,
                "availability": 1.0,
                "ownership_pct": 9.5,
                "xG_per90": 0.35,
                "xA_per90": 0.25,
            },
            {
                "player_id": 11,
                "web_name": "Gordon",
                "team": "Newcastle",
                "position": "MID",
                "price": 7.3,
                "predicted_points": 4.8,
                "form_3gw": 4.0,
                "fixture_difficulty_next_1": 4.0,
                "is_home_next": 0,
                "availability": 1.0,
                "ownership_pct": 12.0,
                "xG_per90": 0.30,
                "xA_per90": 0.20,
            },
            {
                "player_id": 12,
                "web_name": "Diaz",
                "team": "Liverpool",
                "position": "MID",
                "price": 7.7,
                "predicted_points": 4.5,
                "form_3gw": 3.5,
                "fixture_difficulty_next_1": 2.0,
                "is_home_next": 1,
                "availability": 0.9,
                "ownership_pct": 25.0,
                "xG_per90": 0.35,
                "xA_per90": 0.20,
            },
        ]
        return pd.DataFrame(records)

    def test_ranks_top_10_strictly_by_xp(self, mock_pool):
        res = CaptaincyEngine.rank_and_evaluate(mock_pool, top_n=10, target_gw=11)
        candidates = res["candidates"]

        assert len(candidates) == 10
        # Check strict descending order by predicted_points
        xps = [c["predicted_points"] for c in candidates]
        assert xps == sorted(xps, reverse=True)
        assert candidates[0]["web_name"] == "Haaland"
        assert candidates[0]["captain_points_2x"] == round(9.2 * 2, 2)
        assert "confidence_pct" in candidates[0]
        assert candidates[0]["confidence_pct"] >= 50.0

    def test_distinct_archetype_assignment(self, mock_pool):
        res = CaptaincyEngine.rank_and_evaluate(mock_pool, top_n=10, target_gw=11)

        # 1. Best Overall
        best_overall = res["best_overall"]
        assert best_overall["web_name"] == "Haaland"
        assert "Best Overall" in best_overall["category_badges"]

        # 2. Best Differential (ownership < 15%)
        best_diff = res["best_differential"]
        assert best_diff["ownership_pct"] < 15.0
        assert best_diff["web_name"] == "Mbeumo"
        assert "Best Differential" in best_diff["category_badges"]

        # 3. Safest Pick
        safest = res["safest_pick"]
        assert safest["expected_minutes"] >= 80
        assert "Safest Pick" in safest["category_badges"]

        # 4. Highest Upside
        upside = res["highest_upside"]
        assert upside["ceiling_p90"] >= 10.0
        assert "Highest Upside" in upside["category_badges"]

    def test_vice_captain_selection(self, mock_pool):
        res = CaptaincyEngine.rank_and_evaluate(mock_pool, top_n=10, target_gw=11)
        vc = res["recommended_vice_captain"]

        assert vc["player_id"] != res["best_overall"]["player_id"]
        assert vc["expected_minutes"] >= 80
        # Haaland is Man City; Salah is Liverpool (different team)
        assert vc["web_name"] == "Salah"
        assert "Vice-Captain" in vc["category_badges"]

    def test_penalty_taker_recognition(self, mock_pool):
        # Attach raw player data indicating Haaland and Palmer are penalty takers
        raw_df = pd.DataFrame([
            {"id": 1, "penalties_order": 1, "direct_freekicks_order": 3, "corners_and_indirect_freekicks_order": None},
            {"id": 3, "penalties_order": 1, "direct_freekicks_order": 1, "corners_and_indirect_freekicks_order": 1},
        ])
        res = CaptaincyEngine.rank_and_evaluate(mock_pool, players_df=raw_df, top_n=10, target_gw=11)
        haaland = next(c for c in res["candidates"] if c["player_id"] == 1)
        palmer = next(c for c in res["candidates"] if c["player_id"] == 3)

        assert haaland["is_penalty_taker"] is True
        assert palmer["is_penalty_taker"] is True
        assert palmer["is_set_piece_taker"] is True


class TestCaptaincyBacktest:
    """Test historical backtesting comparing Model xP, Form, and Ownership strategies."""

    def test_backtest_strategy_comparison(self):
        # 3 gameweeks backtest
        gws = [1, 2, 3]

        history_dict = {
            1: pd.DataFrame([{"round": 1, "total_points": 13}, {"round": 2, "total_points": 17}, {"round": 3, "total_points": 6}]),
            2: pd.DataFrame([{"round": 1, "total_points": 8}, {"round": 2, "total_points": 10}, {"round": 3, "total_points": 12}]),
            3: pd.DataFrame([{"round": 1, "total_points": 2}, {"round": 2, "total_points": 2}, {"round": 3, "total_points": 3}]),
        }

        features_per_gw = {
            1: pd.DataFrame([
                {"player_id": 1, "web_name": "Haaland", "predicted_points": 8.0, "form_3gw": 7.0, "ownership_pct": 60.0},
                {"player_id": 2, "web_name": "Salah", "predicted_points": 7.5, "form_3gw": 8.0, "ownership_pct": 40.0},
            ]),
            2: pd.DataFrame([
                {"player_id": 1, "web_name": "Haaland", "predicted_points": 9.0, "form_3gw": 13.0, "ownership_pct": 65.0},
                {"player_id": 2, "web_name": "Salah", "predicted_points": 8.0, "form_3gw": 8.0, "ownership_pct": 42.0},
            ]),
            3: pd.DataFrame([
                {"player_id": 1, "web_name": "Haaland", "predicted_points": 8.5, "form_3gw": 15.0, "ownership_pct": 70.0},
                {"player_id": 2, "web_name": "Salah", "predicted_points": 9.0, "form_3gw": 9.0, "ownership_pct": 45.0},
            ]),
        }

        players_df = pd.DataFrame([
            {"id": 1, "web_name": "Haaland"},
            {"id": 2, "web_name": "Salah"},
        ])

        backtest_res = backtest_captaincy_strategies(
            historical_gws=gws,
            history_dict=history_dict,
            players_df=players_df,
            features_per_gw=features_per_gw,
        )

        assert backtest_res["gameweeks_evaluated"] == 3
        assert len(backtest_res["history"]) == 3
        summary = backtest_res["summary"]
        assert "model_xp_strategy" in summary
        assert "form_strategy" in summary
        assert "ownership_strategy" in summary
        assert "theoretical_max" in summary

        # In GW1: Model pick Haaland (13 pts * 2 = 26 pts)
        # In GW2: Model pick Haaland (17 pts * 2 = 34 pts)
        # In GW3: Model pick Salah (12 pts * 2 = 24 pts)
        # Total Model: 26 + 34 + 24 = 84 pts
        assert summary["model_xp_strategy"]["total_points"] == 84.0
        assert summary["model_xp_strategy"]["avg_points_per_gw"] == 28.0
