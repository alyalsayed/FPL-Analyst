"""Unit tests for ML evaluation metrics, architecture normalization, config hashing, and historical gameweek restrictions (CPU-only)."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from fpl_analyst.ml import (
    ExperimentRegistry,
    TrainingDataCache,
    evaluate_comprehensive,
    evaluate_predictions,
    evaluate_ranking_quality,
    normalize_model_architecture,
)
from fpl_analyst.services.fpl_service import fpl_service


class TestModelArchitectureNormalization:
    """Test model architecture naming consistency."""

    def test_normalize_model_architecture(self):
        assert normalize_model_architecture("XGBoostPredictor") == "XGBoost"
        assert normalize_model_architecture("xgboost") == "XGBoost"
        assert normalize_model_architecture("xgb") == "XGBoost"
        assert normalize_model_architecture("LightGBMPredictor") == "LightGBM"
        assert normalize_model_architecture("lightgbm") == "LightGBM"
        assert normalize_model_architecture("lgb") == "LightGBM"
        assert normalize_model_architecture("RandomForestPredictor") == "Random Forest"
        assert normalize_model_architecture("random_forest") == "Random Forest"
        assert normalize_model_architecture("rf") == "Random Forest"
        assert normalize_model_architecture("BaselinePredictor") == "Baseline"
        assert normalize_model_architecture("baseline") == "Baseline"


class TestEvaluationMetrics:
    """Test evaluation and ranking metrics calculation."""

    def test_evaluate_predictions_basic(self):
        y_true = np.array([2.0, 4.0, 6.0, 8.0, 10.0])
        y_pred = np.array([2.1, 3.9, 6.2, 7.8, 9.9])
        metrics = evaluate_predictions(y_true, y_pred)
        assert "mae" in metrics
        assert "rmse" in metrics
        assert "r2" in metrics
        assert "rank_correlation" in metrics
        assert "pearson_correlation" in metrics
        assert metrics["mae"] < 0.3
        assert metrics["r2"] > 0.95
        assert metrics["rank_correlation"] > 0.99
        assert metrics["pearson_correlation"] > 0.99

    def test_ranking_and_top_player_accuracy(self):
        y_true = np.array([12, 10, 8, 7, 5, 4, 3, 2, 1, 0])
        y_pred = np.array([11, 9, 8.5, 6, 4, 3, 2, 1, 0.5, 0])

        ranking = evaluate_ranking_quality(y_true, y_pred, top_k=3)
        assert ranking["precision_at_k"] == 1.0
        assert ranking["top_player_accuracy"] == 1.0
        assert ranking["top_k_capture_rate"] == 1.0
        assert ranking["top_player_mae"] < 1.0

    def test_comprehensive_evaluation(self):
        y_true = np.array([5, 2, 8, 1, 9, 3, 7, 4])
        y_pred = np.array([4.8, 2.2, 7.5, 1.1, 8.8, 3.2, 6.9, 4.1])
        comp = evaluate_comprehensive(y_true, y_pred, top_k=3)
        for key in ["mae", "rmse", "r2", "rank_correlation", "top_player_accuracy", "top_player_mae"]:
            assert key in comp
            assert isinstance(comp[key], float)


class TestConfigHashingAndCaching:
    """Verify deterministic hashing and in-memory dataset cache."""

    def test_config_hash_consistency_and_invariance_to_dict_ordering(self):
        params1 = {"max_depth": 6, "n_estimators": 100, "learning_rate": 0.08}
        params2 = {"learning_rate": 0.08, "n_estimators": 100, "max_depth": 6}

        h1 = ExperimentRegistry.compute_config_hash("LightGBMPredictor", params1, ["b", "a"], 1, 10, "v1")
        h2 = ExperimentRegistry.compute_config_hash("LightGBMPredictor", params2, ["a", "b"], 1, 10, "v1")
        assert h1 == h2

    def test_config_hash_invalidation_when_params_change(self):
        base_h = ExperimentRegistry.compute_config_hash("LightGBMPredictor", {"max_depth": 6}, ["f1", "f2"], 1, 10, "v1")

        h_hp = ExperimentRegistry.compute_config_hash("LightGBMPredictor", {"max_depth": 7}, ["f1", "f2"], 1, 10, "v1")
        h_feats = ExperimentRegistry.compute_config_hash("LightGBMPredictor", {"max_depth": 6}, ["f1"], 1, 10, "v1")
        h_gw = ExperimentRegistry.compute_config_hash("LightGBMPredictor", {"max_depth": 6}, ["f1", "f2"], 1, 8, "v1")
        h_ver = ExperimentRegistry.compute_config_hash("LightGBMPredictor", {"max_depth": 6}, ["f1", "f2"], 1, 10, "v2")

        assert base_h != h_hp
        assert base_h != h_feats
        assert base_h != h_gw
        assert base_h != h_ver

    def test_training_data_cache(self):
        TrainingDataCache.clear()
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        TrainingDataCache.put(1, 5, "v1", df)

        cached = TrainingDataCache.get(1, 5, "v1")
        assert cached is not None
        assert len(cached) == 2

        assert TrainingDataCache.get(1, 6, "v1") is None
        assert TrainingDataCache.get(1, 5, "v2") is None

        TrainingDataCache.clear()
        assert TrainingDataCache.get(1, 5, "v1") is None


class TestHistoricalGameweekRestrictions:
    """Ensure strict validation of historical completed gameweek ranges."""

    def test_get_completed_gameweek_ids(self):
        mock_gws = pd.DataFrame([
            {"id": 1, "finished": True, "is_current": False, "is_next": False},
            {"id": 2, "finished": True, "is_current": False, "is_next": False},
            {"id": 3, "finished": True, "is_current": True, "is_next": False},
            {"id": 4, "finished": False, "is_current": False, "is_next": True},
            {"id": 5, "finished": False, "is_current": False, "is_next": False},
        ])
        with patch.object(fpl_service, "load_data"):
            fpl_service.gameweeks_df = mock_gws
            completed = fpl_service.get_completed_gameweek_ids()
            assert completed == [1, 2, 3]
            assert 4 not in completed
            assert 5 not in completed

    def test_train_rejects_future_gameweeks(self):
        with patch.object(fpl_service, "get_completed_gameweek_ids", return_value=[1, 2, 3]):
            with pytest.raises(ValueError, match="future"):
                fpl_service.train_experiment(model_type="lightgbm", min_gw=1, max_gw=4)

    def test_train_rejects_inverted_gameweek_range(self):
        with patch.object(fpl_service, "get_completed_gameweek_ids", return_value=[1, 2, 3, 4, 5]):
            with pytest.raises(ValueError, match="cannot be greater than"):
                fpl_service.train_experiment(model_type="lightgbm", min_gw=4, max_gw=2)
