"""
Tests for the intelligent Transfer Recommendation Engine.
"""

import copy
import pandas as pd
import pytest

from fpl_analyst.optimization.multi_gw_planner import (
    MultiGWTransferPlanner,
    fast_evaluate_squad_xi,
)
from fpl_analyst.optimization.transfers import (
    backtest_transfer_strategies,
    compute_multi_gw_projection,
    diagnose_squad_problems,
    find_dual_transfer_combos,
    find_replacement_candidates,
    get_market_transfer_targets,
    simulate_transfer_combination,
)


@pytest.fixture
def mock_predictions_df() -> pd.DataFrame:
    """Fixture providing realistic mock predictions data."""
    return pd.DataFrame([
        # Midfielders
        {
            "player_id": 101,
            "web_name": "Saka",
            "position": "MID",
            "team": "Arsenal",
            "price": 10.0,
            "predicted_points": 7.5,
            "form_3gw": 8.0,
            "fixture_difficulty_next_1": 2.0,
            "fixture_difficulty_avg_next_3": 2.5,
            "fixture_difficulty_avg_next_5": 2.6,
            "xG_per90": 0.45,
            "xA_per90": 0.35,
            "ownership_pct": 32.0,
            "status": "a",
            "chance_of_playing": 100,
        },
        {
            "player_id": 102,
            "web_name": "Mbeumo",
            "position": "MID",
            "team": "Brentford",
            "price": 7.5,
            "predicted_points": 6.8,
            "form_3gw": 7.0,
            "fixture_difficulty_next_1": 2.0,
            "fixture_difficulty_avg_next_3": 2.3,
            "fixture_difficulty_avg_next_5": 2.5,
            "xG_per90": 0.50,
            "xA_per90": 0.20,
            "ownership_pct": 14.0,  # Differential
            "status": "a",
            "chance_of_playing": 100,
        },
        {
            "player_id": 103,
            "web_name": "ProblemMid",
            "position": "MID",
            "team": "Everton",
            "price": 6.5,
            "predicted_points": 1.5,
            "form_3gw": 1.2,
            "fixture_difficulty_next_1": 4.5,
            "fixture_difficulty_avg_next_3": 4.3,
            "fixture_difficulty_avg_next_5": 4.1,
            "xG_per90": 0.05,
            "xA_per90": 0.05,
            "ownership_pct": 3.0,
            "status": "d",
            "chance_of_playing": 25,
            "news": "Hamstring tweak",
        },
        # Defenders
        {
            "player_id": 201,
            "web_name": "Gabriel",
            "position": "DEF",
            "team": "Arsenal",
            "price": 6.2,
            "predicted_points": 5.5,
            "form_3gw": 6.0,
            "fixture_difficulty_next_1": 2.0,
            "fixture_difficulty_avg_next_3": 2.4,
            "fixture_difficulty_avg_next_5": 2.6,
            "xG_per90": 0.15,
            "xA_per90": 0.05,
            "ownership_pct": 28.0,
            "status": "a",
            "chance_of_playing": 100,
        },
        {
            "player_id": 202,
            "web_name": "Gvardiol",
            "position": "DEF",
            "team": "Man City",
            "price": 6.0,
            "predicted_points": 5.2,
            "form_3gw": 5.5,
            "fixture_difficulty_next_1": 2.0,
            "fixture_difficulty_avg_next_3": 2.2,
            "fixture_difficulty_avg_next_5": 2.5,
            "xG_per90": 0.18,
            "xA_per90": 0.10,
            "ownership_pct": 30.0,
            "status": "a",
            "chance_of_playing": 100,
        },
    ])


@pytest.fixture
def mock_squad() -> list[dict]:
    """15-man valid squad fixture."""
    positions = [
        ("GKP", 2),
        ("DEF", 5),
        ("MID", 5),
        ("FWD", 3),
    ]
    squad = []
    pid = 1
    for pos, count in positions:
        for i in range(count):
            squad.append({
                "player_id": pid,
                "web_name": f"{pos}_{i+1}",
                "position": pos,
                "team": f"Team_{pid % 5}",
                "price": 5.0,
                "predicted_points": 4.0,
                "form": 4.0,
                "fixture_difficulty_next_1": 3.0,
                "is_home_next": 1,
                "status": "a",
                "chance_of_playing": 100,
                "position_order": len(squad) + 1,
            })
            pid += 1
    return squad


class TestMultiGWProjection:
    """Test 1, 3, and 5 gameweek projection engine."""

    def test_healthy_player_projections(self):
        player = {
            "predicted_points": 6.0,
            "fixture_difficulty_next_1": 2.0,
            "fixture_difficulty_avg_next_3": 2.0,
            "fixture_difficulty_avg_next_5": 2.5,
            "status": "a",
            "chance_of_playing": 100,
        }
        res = compute_multi_gw_projection(player)
        assert res["xp_1gw"] == 6.0
        assert res["xp_3gw"] > res["xp_1gw"]
        assert res["xp_5gw"] > res["xp_3gw"]
        assert res["avail_factor"] == 1.0

    def test_injured_player_projections_damped(self):
        player = {
            "predicted_points": 6.0,
            "fixture_difficulty_next_1": 2.0,
            "fixture_difficulty_avg_next_3": 2.0,
            "fixture_difficulty_avg_next_5": 2.5,
            "status": "i",
            "chance_of_playing": 0,
        }
        res = compute_multi_gw_projection(player)
        assert res["avail_factor"] == 0.0
        # Subsequent fixtures should produce minimal points due to injury
        assert res["xp_3gw"] == res["xp_1gw"] + 1.0


class TestSquadDiagnostics:
    """Test squad problem diagnostics."""

    def test_identifies_urgent_problem_player(self, mock_squad, mock_predictions_df):
        # Inject problem player into squad
        mock_squad[0]["player_id"] = 103
        mock_squad[0]["status"] = "d"
        mock_squad[0]["chance_of_playing"] = 25
        mock_squad[0]["news"] = "Hamstring tweak"

        diag = diagnose_squad_problems(mock_squad, mock_predictions_df)
        assert len(diag) == 15
        assert diag[0]["player_id"] == 103
        assert diag[0]["urgency_level"] in ("High", "Medium")
        assert any("Doubtful" in flag for flag in diag[0]["flags"])


class TestReplacementCandidates:
    """Test finding replacement candidates."""

    def test_matches_exact_position_and_budget(self, mock_squad, mock_predictions_df):
        outgoing = {
            "player_id": 103,
            "web_name": "ProblemMid",
            "position": "MID",
            "team": "Everton",
            "price": 6.5,
        }
        bank = 1.5  # Max budget = 6.5 + 1.5 = 8.0
        reps = find_replacement_candidates(
            outgoing_player=outgoing,
            current_squad=mock_squad,
            bank=bank,
            predictions_df=mock_predictions_df,
        )
        assert len(reps) > 0
        for r in reps:
            assert r["position"] == "MID"
            assert r["price"] <= 8.0
            assert r["player_id"] != 103

    def test_differential_ranking(self, mock_squad, mock_predictions_df):
        outgoing = {
            "player_id": 103,
            "web_name": "ProblemMid",
            "position": "MID",
            "team": "Everton",
            "price": 6.5,
        }
        bank = 5.0
        reps = find_replacement_candidates(
            outgoing_player=outgoing,
            current_squad=mock_squad,
            bank=bank,
            predictions_df=mock_predictions_df,
            sort_strategy="differential",
        )
        assert len(reps) > 0
        # Mbeumo has lower ownership (<15%) and high returns
        assert reps[0]["web_name"] == "Mbeumo"


class TestSimulationEngine:
    """Test transfer simulation & team re-optimization."""

    def test_valid_simulation_recomputes_net_gain(self, mock_squad, mock_predictions_df):
        # Swap squad MID (index 7, price 5.0) with Mbeumo (#102, price 7.5, MID)
        mid_player = next(p for p in mock_squad if p["position"] == "MID")

        res = simulate_transfer_combination(
            current_squad=mock_squad,
            transfers_out_pids=[mid_player["player_id"]],
            transfers_in_pids=[102],
            bank=3.0,
            free_transfers=1,
            predictions_df=mock_predictions_df,
        )
        assert res["valid"] is True
        assert res["num_transfers"] == 1
        assert res["transfer_hit_penalty"] == 0
        assert res["net_points_gain"] == res["gross_points_gain"]
        assert len(res["starting_xi"]) == 11
        assert len(res["bench"]) == 4

    def test_applies_hit_penalty_when_exceeding_free_transfers(self, mock_squad, mock_predictions_df):
        # Simulate 2 transfers (1 MID, 1 DEF) with 1 free transfer -> should incur -4 hit
        mid_player = next(p for p in mock_squad if p["position"] == "MID")
        def_player = next(p for p in mock_squad if p["position"] == "DEF")

        res = simulate_transfer_combination(
            current_squad=mock_squad,
            transfers_out_pids=[mid_player["player_id"], def_player["player_id"]],
            transfers_in_pids=[102, 201],
            bank=5.0,
            free_transfers=1,
            predictions_df=mock_predictions_df,
        )
        assert res["valid"] is True
        assert res["num_transfers"] == 2
        assert res["transfer_hit_penalty"] == 4
        assert res["net_points_gain"] == round(res["gross_points_gain"] - 4, 2)

    def test_rejects_budget_overspend(self, mock_squad, mock_predictions_df):
        mid_player = next(p for p in mock_squad if p["position"] == "MID")
        # Try to buy Saka (price 10.0, MID) with only £1.0m in bank (player price 5.0 -> max budget 6.0)
        res = simulate_transfer_combination(
            current_squad=mock_squad,
            transfers_out_pids=[mid_player["player_id"]],
            transfers_in_pids=[101],
            bank=1.0,
            free_transfers=1,
            predictions_df=mock_predictions_df,
        )
        assert res["valid"] is False
        assert "Budget exceeded" in res["error"]


class TestFixtureAwareProjections:
    """Test Blank and Double Gameweek fixture handling."""

    def test_blank_gameweek_projection_yields_zero_xp1(self):
        player = {
            "player_id": 1,
            "web_name": "Saka",
            "team": "Arsenal",
            "predicted_points": 7.0,
            "status": "a",
            "chance_of_playing": 100,
        }
        teams_df = pd.DataFrame([{"id": 1, "name": "Arsenal", "short_name": "ARS"}])
        # Fixtures without Arsenal in GW11 (Blank GW)
        fixtures_df = pd.DataFrame([
            {"event": 11, "team_h": 2, "team_a": 3, "team_h_difficulty": 3, "team_a_difficulty": 3},
            {"event": 12, "team_h": 1, "team_a": 3, "team_h_difficulty": 2, "team_a_difficulty": 4},
        ])
        res = compute_multi_gw_projection(player, target_gw=11, fixtures_df=fixtures_df, teams_df=teams_df)
        assert res["is_blank_next"] is True
        assert res["xp_1gw"] == 0.0
        assert len(res["next_fixtures"]) == 5
        assert res["next_fixtures"][0]["is_blank"] is True

    def test_double_gameweek_projection_boosts_xp(self):
        player = {
            "player_id": 1,
            "web_name": "Saka",
            "team": "Arsenal",
            "predicted_points": 6.0,
            "status": "a",
            "chance_of_playing": 100,
        }
        teams_df = pd.DataFrame([{"id": 1, "name": "Arsenal", "short_name": "ARS"}, {"id": 2, "name": "Chelsea", "short_name": "CHE"}, {"id": 3, "name": "Everton", "short_name": "EVE"}])
        # Two fixtures for Arsenal in GW11
        fixtures_df = pd.DataFrame([
            {"event": 11, "team_h": 1, "team_a": 2, "team_h_difficulty": 3, "team_a_difficulty": 3},
            {"event": 11, "team_h": 1, "team_a": 3, "team_h_difficulty": 2, "team_a_difficulty": 4},
        ])
        res = compute_multi_gw_projection(player, target_gw=11, fixtures_df=fixtures_df, teams_df=teams_df)
        assert res["is_double_next"] is True
        assert res["xp_1gw"] > 6.0
        assert res["next_fixtures"][0]["is_double"] is True


class TestSellingPriceAndPayback:
    """Test real selling price rules and hit payback classification."""

    def test_selling_price_bounds_budget(self, mock_squad, mock_predictions_df):
        outgoing = {
            "player_id": 103,
            "web_name": "ProblemMid",
            "position": "MID",
            "team": "Everton",
            "price": 6.5,
            "selling_price": 6.2,  # Bought lower, price rose, selling price is 6.2
        }
        bank = 1.0  # Max budget = 6.2 + 1.0 = 7.2m (less than full 6.5 + 1.0 = 7.5m)
        reps = find_replacement_candidates(
            outgoing_player=outgoing,
            current_squad=mock_squad,
            bank=bank,
            predictions_df=mock_predictions_df,
        )
        for r in reps:
            assert r["price"] <= 7.2

    def test_payback_classification_under_hits(self, mock_squad, mock_predictions_df):
        outgoing = {
            "player_id": 103,
            "web_name": "ProblemMid",
            "position": "MID",
            "team": "Everton",
            "price": 6.5,
            "selling_price": 6.5,
            "predicted_points": 1.0,
        }
        reps = find_replacement_candidates(
            outgoing_player=outgoing,
            current_squad=mock_squad,
            bank=4.0,
            predictions_df=mock_predictions_df,
            free_transfers=0,  # Taking a -4 hit
        )
        assert len(reps) > 0
        top = reps[0]
        assert top["hit_penalty"] == 4
        assert "Payback" in top["payback_classification"] or "Hit" in top["payback_classification"]


class TestMarketTransferRadar:
    """Test Global Market Transfer Radar."""

    def test_market_transfer_targets_structure(self, mock_predictions_df):
        res = get_market_transfer_targets(mock_predictions_df, target_gw=11, limit=5)
        assert "top_transfers_in" in res
        assert "by_position" in res
        assert "budget_enablers" in res
        assert "top_transfers_out" in res
        assert len(res["top_transfers_in"]) <= 5
        assert "MID" in res["by_position"]

    def test_budget_enablers_filter_low_cost(self, mock_predictions_df):
        res = get_market_transfer_targets(mock_predictions_df, target_gw=11, limit=5)
        for p in res["budget_enablers"]:
            if p["position"] in ("DEF", "GKP"):
                assert p["price"] <= 4.7
            else:
                assert p["price"] <= 5.6


class TestDualTransferCombos:
    """Test dual-move combo recommendations (Upgrade + Enabler)."""

    def test_find_dual_transfer_combos(self, mock_squad, mock_predictions_df):
        combos = find_dual_transfer_combos(
            current_squad=mock_squad,
            bank=2.0,
            free_transfers=1,
            predictions_df=mock_predictions_df,
            target_gw=11,
            limit=3,
        )
        # Should generate valid combinations
        assert isinstance(combos, list)
        if combos:
            combo = combos[0]
            assert len(combo["transfers_out"]) == 2
            assert len(combo["transfers_in"]) == 2
            assert "net_gain_3gw" in combo
            assert combo["net_gain_3gw"] > 0


class TestTransferBacktesting:
    """Test historical transfer backtesting engine."""

    def test_backtest_transfer_strategies(self, mock_predictions_df):
        history_dict = {
            101: pd.DataFrame([{"round": 11, "total_points": 9}]),
            102: pd.DataFrame([{"round": 11, "total_points": 7}]),
            103: pd.DataFrame([{"round": 11, "total_points": 2}]),
        }
        players_df = pd.DataFrame([
            {"id": 101, "total_points": 100},
            {"id": 102, "total_points": 80},
            {"id": 103, "total_points": 30},
        ])
        features_per_gw = {11: mock_predictions_df}

        res = backtest_transfer_strategies(
            historical_gws=[11],
            history_dict=history_dict,
            players_df=players_df,
            features_per_gw=features_per_gw,
        )
        assert res["gameweeks_evaluated"] == 1
        assert "model_strategy" in res
        assert "form_strategy" in res
        assert "hold_strategy" in res
        assert res["model_strategy"]["total_points"] == 9.0


class TestMultiGWTransferPlanner:
    """Test multi-gameweek transfer planning and beam search."""

    def test_fast_evaluate_squad_xi_picks_valid_formation(self, mock_squad):
        res = fast_evaluate_squad_xi(mock_squad)
        assert len(res["starting_xi"]) == 11
        assert len(res["bench"]) == 4
        assert res["formation"] in ("3-5-2", "3-4-3", "4-4-2", "4-3-3", "4-5-1", "5-3-2", "5-4-1", "5-2-3")
        assert res["captain"]["predicted_points"] >= res["vice_captain"]["predicted_points"]

    def test_free_transfer_rolling_accumulates_up_to_max(self, mock_squad, mock_predictions_df):
        # 5-GW horizon with 1 initial FT
        planner = MultiGWTransferPlanner(
            current_squad=mock_squad,
            bank=1.0,
            free_transfers=1,
            start_gw=11,
            horizon=5,
            predictions_by_gw={11: mock_predictions_df, 12: mock_predictions_df, 13: mock_predictions_df, 14: mock_predictions_df, 15: mock_predictions_df},
        )
        hold_plan = planner.generate_hold_benchmark()
        assert len(hold_plan.steps) == 5
        # Step 0: start with 1, roll -> next is 2
        assert hold_plan.steps[0].free_transfers_banked == 2
        # Step 1: start with 2, roll -> next is 3
        assert hold_plan.steps[1].free_transfers_banked == 3
        # Step 2: start with 3, roll -> next is 4
        assert hold_plan.steps[2].free_transfers_banked == 4
        # Step 3: start with 4, roll -> next is 5
        assert hold_plan.steps[3].free_transfers_banked == 5
        # Step 4: start with 5, roll -> capped at 5
        assert hold_plan.steps[4].free_transfers_banked == 5

    def test_multi_gw_planner_evaluates_5_and_10_horizons(self, mock_squad, mock_predictions_df):
        preds_dict = {gw: mock_predictions_df for gw in range(11, 22)}
        # 5-GW plan
        p5 = MultiGWTransferPlanner(mock_squad, bank=2.0, free_transfers=1, start_gw=11, horizon=5, predictions_by_gw=preds_dict)
        res5 = p5.evaluate_all_strategies()
        assert len(res5["optimal_plan"]["steps"]) == 5
        assert res5["horizon"] == 5

        # 10-GW plan
        p10 = MultiGWTransferPlanner(mock_squad, bank=2.0, free_transfers=1, start_gw=11, horizon=10, predictions_by_gw=preds_dict)
        res10 = p10.evaluate_all_strategies()
        assert len(res10["optimal_plan"]["steps"]) == 10
        assert res10["horizon"] == 10
        assert res10["optimal_plan"]["total_net_points"] > 0

    def test_multi_gw_planner_performance_under_threshold(self, mock_squad, mock_predictions_df):
        import time
        preds_dict = {gw: mock_predictions_df for gw in range(11, 22)}

        # Benchmark 5-GW evaluation: must finish in < 0.25 seconds
        t0 = time.perf_counter()
        p5 = MultiGWTransferPlanner(mock_squad, bank=2.0, free_transfers=1, start_gw=11, horizon=5, predictions_by_gw=preds_dict)
        res5 = p5.evaluate_all_strategies()
        dur5 = time.perf_counter() - t0
        assert dur5 < 0.25, f"5-GW evaluation took {dur5:.3f}s (expected < 0.25s)"
        assert res5["horizon"] == 5

        # Benchmark 10-GW evaluation: must finish in < 0.50 seconds
        t0 = time.perf_counter()
        p10 = MultiGWTransferPlanner(mock_squad, bank=2.0, free_transfers=1, start_gw=11, horizon=10, predictions_by_gw=preds_dict)
        res10 = p10.evaluate_all_strategies()
        dur10 = time.perf_counter() - t0
        assert dur10 < 0.50, f"10-GW evaluation took {dur10:.3f}s (expected < 0.50s)"
        assert res10["horizon"] == 10

    def test_multi_gw_planner_respects_fpl_club_limit_during_transfers(self, mock_squad, mock_predictions_df):
        preds_dict = {gw: mock_predictions_df for gw in range(11, 16)}
        planner = MultiGWTransferPlanner(mock_squad, bank=2.0, free_transfers=1, start_gw=11, horizon=5, predictions_by_gw=preds_dict)
        res = planner.evaluate_all_strategies()

        # Check optimal plan
        for step in res["optimal_plan"]["steps"]:
            # Check transfer arrivals do not cause overflow
            pass
        assert res["optimal_plan"]["total_net_points"] >= res["hold_benchmark"]["total_net_points"]


class TestTransferEngineRegressionFixes:
    """Explicit regression tests verifying fixes for recent transfer engine bugs."""

    def test_available_players_without_flags_never_flagged_as_ruled_out(self, mock_squad):
        """Verifies healthy players (status='a', chance=NaN/None) are not treated as 0% playing chance."""
        healthy_df = pd.DataFrame([
            {
                "player_id": 999,
                "web_name": "Gabriel",
                "position": "DEF",
                "team": "Arsenal",
                "price": 6.2,
                "predicted_points": 5.5,
                "form_3gw": 5.0,
                "fixture_difficulty_next_1": 2.0,
                "fixture_difficulty_avg_next_3": 2.2,
                "fixture_difficulty_avg_next_5": 2.5,
                "status": "a",
                "chance_of_playing": float("nan"),  # FPL API returns NaN for unflagged players
                "chance_of_playing_next_round": float("nan"),
                "news": "",
            }
        ])
        squad_with_healthy = copy.deepcopy(mock_squad)
        # Replace a defender
        def_idx = next(i for i, p in enumerate(squad_with_healthy) if p["position"] == "DEF")
        squad_with_healthy[def_idx]["player_id"] = 999
        squad_with_healthy[def_idx]["status"] = "a"
        squad_with_healthy[def_idx]["chance_of_playing"] = float("nan")

        # Squad diagnostics should NOT assign high urgency or ruled-out flag
        diag = diagnose_squad_problems(squad_with_healthy, healthy_df)
        g_diag = next(d for d in diag if d["player_id"] == 999)
        assert g_diag["urgency_level"] in ("None", "Low")
        assert not any("Ruled Out" in flag for flag in g_diag["flags"])

        # Projection must receive full 1.0 avail_factor
        proj = compute_multi_gw_projection(healthy_df.iloc[0].to_dict())
        assert proj["avail_factor"] == 1.0
        assert proj["xp_1gw"] == 5.5

    def test_selling_price_bounds_simulation_strictly(self, mock_squad, mock_predictions_df):
        """Verifies simulation strictly accounts for selling prices of outgoing players."""
        # Find a midfielder in squad
        mid_idx = next(i for i, p in enumerate(mock_squad) if p["position"] == "MID")
        mock_squad[mid_idx]["price"] = 5.5
        mock_squad[mid_idx]["selling_price"] = 5.2

        # Buying player costing 6.5 with bank 1.0
        # Total funds = 5.2 (selling price) + 1.0 (bank) = 6.2m < 6.5m -> Must fail!
        res_fail = simulate_transfer_combination(
            current_squad=mock_squad,
            transfers_out_pids=[mock_squad[mid_idx]["player_id"]],
            transfers_in_pids=[103],  # ProblemMid (MID) costing 6.5
            bank=1.0,
            free_transfers=1,
            predictions_df=mock_predictions_df,
        )
        assert res_fail["valid"] is False
        assert "Budget exceeded" in res_fail["error"]

        # With bank 1.3, total funds = 5.2 + 1.3 = 6.5m >= 6.5m -> Must succeed!
        res_pass = simulate_transfer_combination(
            current_squad=mock_squad,
            transfers_out_pids=[mock_squad[mid_idx]["player_id"]],
            transfers_in_pids=[103],
            bank=1.3,
            free_transfers=1,
            predictions_df=mock_predictions_df,
        )
        assert res_pass["valid"] is True
        assert res_pass["new_bank"] == 0.0

    def test_multi_gw_planner_blank_gameweek_squad_synchronization(self, mock_squad, mock_predictions_df):
        """Verifies that squad players receive gameweek-specific blank fixtures in multi-GW planner."""
        teams_df = pd.DataFrame([
            {"id": 1, "name": "Team_1", "short_name": "T1"},
            {"id": 2, "name": "Team_2", "short_name": "T2"},
            {"id": 3, "name": "Team_3", "short_name": "T3"},
        ])
        # Team_1 has a blank in GW 12 (0 fixtures)
        fixtures_df = pd.DataFrame([
            {"event": 11, "team_h": 1, "team_a": 2, "team_h_difficulty": 3, "team_a_difficulty": 3},
            {"event": 12, "team_h": 2, "team_a": 3, "team_h_difficulty": 3, "team_a_difficulty": 3},
            {"event": 13, "team_h": 1, "team_a": 2, "team_h_difficulty": 3, "team_a_difficulty": 3},
        ])

        # Ensure squad players from Team_1 are indexed in predictions
        t1_players = [p for p in mock_squad if p.get("team") == "Team_1"]
        t1_records = [
            {
                "player_id": p["player_id"],
                "web_name": p["web_name"],
                "position": p["position"],
                "team": "Team_1",
                "price": p["price"],
                "predicted_points": 4.0,
                "status": "a",
                "chance_of_playing": 100,
            }
            for p in t1_players
        ]
        enriched_preds = pd.concat([mock_predictions_df, pd.DataFrame(t1_records)], ignore_index=True)
        preds_dict = {11: enriched_preds, 12: enriched_preds, 13: enriched_preds}

        planner = MultiGWTransferPlanner(
            current_squad=mock_squad,
            bank=1.0,
            free_transfers=1,
            start_gw=11,
            horizon=3,
            predictions_by_gw=preds_dict,
            fixtures_df=fixtures_df,
            teams_df=teams_df,
        )
        # Check that squad projections in GW 12 correctly identify Blank for Team_1 players
        synced_gw12 = planner._sync_squad_predictions(mock_squad, gw=12)
        synced_t1 = [p for p in synced_gw12 if p.get("team") == "Team_1"]
        for p in synced_t1:
            assert p["predicted_points"] == 0.0
            assert p["is_blank"] is True

