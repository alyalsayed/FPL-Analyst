"""Integration tests for FastAPI REST routes."""

import pytest
from unittest.mock import MagicMock, patch
import pandas as pd
from fastapi.testclient import TestClient

from fpl_analyst.api.main import app
from fpl_analyst.services.fpl_service import fpl_service


@pytest.fixture
def client():
    """Create FastAPI TestClient."""
    return TestClient(app)


class TestAPIRoutes:
    """Test API endpoints, input validation, and HTTP responses."""

    def test_root_redirect_to_docs(self, client):
        response = client.get("/", follow_redirects=False)
        assert response.status_code in (307, 302, 301)
        assert response.headers["location"] == "/docs"

    def test_get_teams_endpoint(self, client):
        with patch.object(fpl_service, "load_data"):
            fpl_service.teams_df = pd.DataFrame([
                {"id": 1, "name": "Arsenal", "short_name": "ARS"},
                {"id": 2, "name": "Chelsea", "short_name": "CHE"},
            ])
            response = client.get("/api/v1/teams")
            assert response.status_code == 200
            data = response.json()
            assert "teams" in data
            assert len(data["teams"]) == 2

    def test_get_gameweeks_endpoint(self, client):
        with patch.object(fpl_service, "load_data"):
            fpl_service.gameweeks_df = pd.DataFrame([
                {"id": 1, "name": "Gameweek 1", "is_current": False, "is_next": False},
                {"id": 2, "name": "Gameweek 2", "is_current": True, "is_next": False},
            ])
            response = client.get("/api/v1/gameweeks")
            assert response.status_code == 200
            data = response.json()
            assert "gameweeks" in data
            assert len(data["gameweeks"]) == 2

    def test_get_players_with_filtering(self, client):
        with patch.object(fpl_service, "load_data"):
            fpl_service.players_df = pd.DataFrame([
                {"id": 1, "web_name": "Haaland", "position": "FWD", "now_cost": 150, "team_name": "Man City", "total_points": 100},
                {"id": 2, "web_name": "Saka", "position": "MID", "now_cost": 100, "team_name": "Arsenal", "total_points": 80},
                {"id": 3, "web_name": "Gabriel", "position": "DEF", "now_cost": 60, "team_name": "Arsenal", "total_points": 50},
            ])
            # Filter by position
            response = client.get("/api/v1/players?position=MID")
            assert response.status_code == 200
            data = response.json()
            assert data["total"] == 1
            assert data["players"][0]["web_name"] == "Saka"

            # Filter by max_price
            response = client.get("/api/v1/players?max_price=8.0")
            assert response.status_code == 200
            data = response.json()
            assert data["total"] == 1
            assert data["players"][0]["web_name"] == "Gabriel"

    def test_fdr_matrix_endpoint(self, client):
        with patch.object(fpl_service, "get_fdr_matrix") as mock_matrix:
            mock_matrix.return_value = {
                "gameweeks": [11, 12],
                "teams": [],
                "easiest_teams": [],
                "hardest_teams": [],
            }
            response = client.get("/api/v1/fixtures/fdr-matrix?gameweek=11&count=2")
            assert response.status_code == 200
            data = response.json()
            assert "gameweeks" in data
            assert data["gameweeks"] == [11, 12]

    def test_injuries_alerts_endpoint(self, client):
        with patch.object(fpl_service, "get_injury_alerts") as mock_inj:
            mock_inj.return_value = {
                "total_flagged": 5,
                "injured": [{"web_name": "Player A", "status": "i"}],
                "doubtful": [],
                "suspended": [],
                "unavailable": [],
                "all_flagged": [],
            }
            response = client.get("/api/v1/injuries-alerts")
            assert response.status_code == 200
            data = response.json()
            assert data["total_flagged"] == 5
            assert len(data["injured"]) == 1

    def test_captains_endpoint(self, client):
        with patch.object(fpl_service, "get_captain_recommendations") as mock_caps:
            mock_caps.return_value = {
                "gameweek": 11,
                "candidates": [{"web_name": "Salah", "predicted_points": 8.0}],
                "recommended_captain": {"web_name": "Salah", "predicted_points": 8.0},
                "recommended_vice_captain": None,
            }
            response = client.get("/api/v1/captains/11?n=3")
            assert response.status_code == 200
            data = response.json()
            assert data["gameweek"] == 11
            assert data["recommended_captain"]["web_name"] == "Salah"

    def test_captain_backtest_endpoint(self, client):
        with patch.object(fpl_service, "backtest_captain_strategies") as mock_bt:
            mock_bt.return_value = {
                "gameweeks_evaluated": 2,
                "history": [],
                "summary": {"model_xp_strategy": {"total_points": 36.0}},
            }
            response = client.get("/api/v1/captains/backtest/history?min_gw=1&max_gw=2")
            assert response.status_code == 200
            data = response.json()
            assert data["gameweeks_evaluated"] == 2
            assert data["summary"]["model_xp_strategy"]["total_points"] == 36.0

    def test_differentials_endpoint(self, client):
        with patch.object(fpl_service, "get_differential_picks") as mock_diff:
            mock_diff.return_value = [
                {"player_id": 10, "web_name": "Rogers", "ownership_pct": 8.0, "predicted_points": 5.5}
            ]
            response = client.get("/api/v1/differentials/11?max_ownership=10.0")
            assert response.status_code == 200
            data = response.json()
            assert data["gameweek"] == 11
            assert len(data["differentials"]) == 1

    def test_simulate_transfers_endpoint(self, client):
        # 15 player valid squad
        positions = ["GKP"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
        squad_records = []
        for i in range(1, 16):
            squad_records.append({
                "player_id": i,
                "web_name": f"P{i}",
                "position": positions[i - 1],
                "price": 5.0,
                "team": f"Team_{i % 5}",
                "predicted_points": 4.0,
                "availability": 1.0,
                "form": 4.0,
            })
        # Replacement candidate
        squad_records.append({
            "player_id": 100,
            "web_name": "Star Mid",
            "position": "MID",
            "price": 5.5,
            "team": "Team_Top",
            "predicted_points": 8.0,
            "availability": 1.0,
            "form": 8.0,
        })

        with patch.object(fpl_service, "compute_predictions") as mock_preds:
            mock_preds.return_value = pd.DataFrame(squad_records)

            payload = {
                "gameweek": 11,
                "current_squad": list(range(1, 16)),
                "transfers_out": [8],  # A MID
                "transfers_in": [100],  # A higher-scoring MID
                "bank": 2.0,
                "free_transfers": 1,
            }
            response = client.post("/api/v1/transfers/simulate", json=payload)
            assert response.status_code == 200
            data = response.json()
            assert data["valid"] is True
            assert data["net_points_gain"] > 0

    def test_market_transfer_targets_endpoint(self, client):
        with patch.object(fpl_service, "get_transfer_market_targets") as mock_mkt:
            mock_mkt.return_value = {
                "gameweek": 11,
                "top_transfers_in": [{"web_name": "Saka", "xp_3gw": 20.0}],
                "by_position": {"MID": [{"web_name": "Saka"}]},
                "budget_enablers": [],
                "top_transfers_out": [],
            }
            response = client.get("/api/v1/transfers/targets?gameweek=11&limit=5")
            assert response.status_code == 200
            data = response.json()
            assert data["gameweek"] == 11
            assert len(data["top_transfers_in"]) == 1

    def test_transfer_dual_combos_endpoint(self, client):
        with patch.object(fpl_service, "find_dual_transfer_combos") as mock_combos:
            mock_combos.return_value = [
                {
                    "transfers_out": [{"web_name": "Out1"}, {"web_name": "Out2"}],
                    "transfers_in": [{"web_name": "In1"}, {"web_name": "In2"}],
                    "net_gain_3gw": 4.5,
                }
            ]
            payload = {
                "gameweek": 11,
                "current_squad": list(range(1, 16)),
                "bank": 1.0,
                "free_transfers": 1,
                "limit": 3,
            }
            response = client.post("/api/v1/transfers/dual-combos", json=payload)
            assert response.status_code == 200
            data = response.json()
            assert "combos" in data
            assert len(data["combos"]) == 1

    def test_transfer_backtest_endpoint(self, client):
        with patch.object(fpl_service, "backtest_transfer_strategies") as mock_bt:
            mock_bt.return_value = {
                "gameweeks_evaluated": 3,
                "history": [],
                "model_strategy": {"total_points": 25.0},
                "hold_strategy": {"total_points": 18.0},
            }
            response = client.get("/api/v1/transfers/backtest/history?min_gw=1&max_gw=3")
            assert response.status_code == 200
            data = response.json()
            assert data["gameweeks_evaluated"] == 3
            assert data["model_strategy"]["total_points"] == 25.0

    def test_multi_gw_plan_endpoint(self, client):
        with patch.object(fpl_service, "plan_multi_gameweek_transfers") as mock_plan:
            mock_plan.return_value = {
                "start_gw": 11,
                "end_gw": 15,
                "horizon": 5,
                "optimal_plan": {
                    "total_net_points": 280.5,
                    "steps": [],
                },
                "points_gained_over_hold": 14.5,
            }
            payload = {
                "current_squad": list(range(1, 16)),
                "bank": 1.5,
                "free_transfers": 1,
                "start_gw": 11,
                "horizon": 5,
            }
            response = client.post("/api/v1/transfers/multi-gw-plan", json=payload)
            assert response.status_code == 200
            data = response.json()
            assert data["horizon"] == 5
            assert data["optimal_plan"]["total_net_points"] == 280.5

    def test_overview_endpoint_returns_active_model(self, client):
        mock_overview = {
            "gameweek": 11,
            "deadline_time": "2026-11-15T11:00:00Z",
            "fixture_count": 10,
            "avg_predicted_points": 4.2,
            "model_architecture": "XGBoost",
            "model_name": "XGBoostPredictor",
            "model_version": "v1.1.0",
            "is_model_loaded": True,
            "alerts": ["Standard slate"],
            "sample_fixtures": ["Arsenal vs Chelsea"],
        }
        with patch.object(fpl_service, "get_gameweek_overview", return_value=mock_overview):
            resp = client.get("/api/v1/overview/11")
            assert resp.status_code == 200
            data = resp.json()
            assert data["model_architecture"] == "XGBoost"
            assert data["model_name"] == "XGBoostPredictor"
            assert data["model_version"] == "v1.1.0"

    def test_model_status_endpoint_returns_architecture(self, client):
        mock_info = {
            "model_name": "XGBoostPredictor",
            "model_architecture": "XGBoost",
            "version": "v1.1.0",
            "experiment_id": "exp_xgb_1",
            "is_loaded": True,
            "error": None,
        }
        with patch.object(fpl_service, "get_active_model_info", return_value=mock_info):
            with patch.object(fpl_service, "active_model_name", "XGBoostPredictor"):
                with patch.object(fpl_service, "active_model", MagicMock()):
                    resp = client.get("/api/v1/model/status")
                    assert resp.status_code == 200
                    data = resp.json()
                    assert data["active_model_architecture"] == "XGBoost"
                    assert data["active_model_version"] == "v1.1.0"
                    assert data["is_model_loaded"] is True

    def test_select_production_model_endpoint(self, client):
        mock_info = {
            "model_name": "XGBoostPredictor",
            "model_architecture": "XGBoost",
            "version": "v1.1.0",
            "experiment_id": "exp_xgb_1",
            "is_loaded": True,
            "error": None,
        }
        with patch.object(fpl_service, "set_active_production_model", return_value=mock_info):
            resp = client.post("/api/v1/model/production/select", json={"model_type": "xgboost"})
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "success"
            assert data["active_model_info"]["model_architecture"] == "XGBoost"

    def test_get_completed_gameweeks_endpoint(self, client):
        with patch.object(fpl_service, "get_completed_gameweek_ids", return_value=[1, 2, 3, 4, 5]):
            response = client.get("/api/v1/model/gameweeks/completed")
            assert response.status_code == 200
            data = response.json()
            assert data["completed_gameweeks"] == [1, 2, 3, 4, 5]
            assert data["min_completed_gw"] == 1
            assert data["max_completed_gw"] == 5

    def test_get_model_features_endpoint(self, client):
        response = client.get("/api/v1/model/features")
        assert response.status_code == 200
        data = response.json()
        assert "all_features" in data
        assert "feature_groups" in data
        assert len(data["all_features"]) > 20

    def test_train_model_endpoint_success_and_cache(self, client):
        mock_meta = {
            "experiment_id": "exp_mock_1",
            "model_type": "LightGBMPredictor",
            "version": "v1.1.0",
            "metrics": {"mae": 1.45, "rmse": 2.1, "rank_correlation": 0.45},
            "feature_importance": {"form_3gw": 0.5},
            "predictions_sample": [{"web_name": "Salah", "actual": 12, "predicted": 10.5}],
        }
        with patch.object(fpl_service, "get_completed_gameweek_ids", return_value=[1, 2, 3, 4, 5]):
            with patch.object(fpl_service, "train_experiment", return_value=(MagicMock(), mock_meta, False)):
                payload = {"model_type": "lightgbm", "min_gw": 1, "max_gw": 5}
                response = client.post("/api/v1/model/train", json=payload)
                assert response.status_code == 200
                data = response.json()
                assert data["status"] == "success"
                assert data["cached"] is False
                assert data["experiment"]["experiment_id"] == "exp_mock_1"
                assert "metrics" in data

    def test_api_rejects_future_gameweeks(self, client):
        with patch.object(fpl_service, "get_completed_gameweek_ids", return_value=[1, 2, 3]):
            response = client.post("/api/v1/model/train", json={"model_type": "baseline", "min_gw": 1, "max_gw": 5})
            assert response.status_code == 400
            assert "future" in response.json()["detail"].lower() or "uncompleted" in response.json()["detail"].lower()

    def test_list_and_compare_experiments_endpoints(self, client):
        mock_exps = [
            {"experiment_id": "e1", "version": "v1.1.0", "metrics": {"mae": 1.5}},
            {"experiment_id": "e2", "version": "v1.2.0", "metrics": {"mae": 1.4}},
        ]
        with patch.object(fpl_service, "list_experiments", return_value=mock_exps):
            res = client.get("/api/v1/model/experiments")
            assert res.status_code == 200
            assert res.json()["total"] == 2

        with patch.object(fpl_service, "compare_experiments", return_value={"experiments": mock_exps, "comparison_table": []}):
            res_comp = client.get("/api/v1/model/experiments/compare?ids=e1,e2")
            assert res_comp.status_code == 200
            assert len(res_comp.json()["experiments"]) == 2

