"""Model trainer supporting chronological time-series cross-validation, experiment tracking, and caching."""

from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple, Type

import numpy as np
import pandas as pd

from fpl_analyst.config import get_settings
from fpl_analyst.ml.base import BasePredictor
from fpl_analyst.ml.baseline import BaselinePredictor
from fpl_analyst.ml.evaluator import (
    evaluate_comprehensive,
    evaluate_predictions,
    evaluate_ranking_quality,
)
from fpl_analyst.ml.experiment import (
    ExperimentMetadata,
    ExperimentRegistry,
    experiment_registry,
)
from fpl_analyst.ml.tree_models import (
    LightGBMPredictor,
    RandomForestPredictor,
    XGBoostPredictor,
)

logger = logging.getLogger(__name__)


def resolve_model_class(model_type: str) -> Tuple[Type[BasePredictor], Dict[str, Any]]:
    """Map model type string to its corresponding Predictor class and default hyperparameters."""
    mt = model_type.lower().strip()
    if "random" in mt or "forest" in mt or mt == "rf":
        return RandomForestPredictor, {
            "n_estimators": 100,
            "max_depth": 8,
            "min_samples_leaf": 5,
        }
    elif "xgb" in mt:
        return XGBoostPredictor, {
            "n_estimators": 100,
            "max_depth": 5,
            "learning_rate": 0.08,
        }
    elif "base" in mt:
        return BaselinePredictor, {}
    else:
        return LightGBMPredictor, {
            "n_estimators": 150,
            "max_depth": 6,
            "learning_rate": 0.08,
            "num_leaves": 31,
        }


class ModelTrainer:
    """Handles model training with chronological cross-validation, model comparison, and experiment caching."""

    def __init__(
        self,
        model_dir: Optional[str] = None,
        registry: Optional[ExperimentRegistry] = None,
    ) -> None:
        self.model_dir = model_dir or get_settings().MODEL_DIR
        os.makedirs(self.model_dir, exist_ok=True)
        self.registry = registry or experiment_registry

    def chronological_cv(
        self,
        features_df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "target_points",
        model_class: Type[BasePredictor] = LightGBMPredictor,
        model_kwargs: Optional[dict] = None,
        n_splits: int = 5,
        min_train_gws: int = 10,
    ) -> Dict[str, Any]:
        """Chronological (time-series expanding window) cross-validation.

        Splits data by gameweek so that past gameweeks are strictly used to train
        and future gameweeks are used to evaluate, avoiding temporal leakage.

        Args:
            features_df: DataFrame with features, target_col, and 'target_gameweek' (or 'gameweek').
            feature_cols: List of column names to use as features.
            target_col: Target column name.
            model_class: Subclass of BasePredictor to instantiate.
            model_kwargs: Constructor parameters for model_class.
            n_splits: Number of chronological evaluation folds.
            min_train_gws: Minimum number of historical gameweeks before first validation fold.

        Returns:
            Dict containing fold_metrics, avg_metrics, all_predictions, and prediction_records.
        """
        model_kwargs = model_kwargs or {}
        gw_col = "target_gameweek" if "target_gameweek" in features_df.columns else "gameweek"

        # Filter rows where target is not null
        valid_df = features_df.dropna(subset=[target_col]).copy()
        if gw_col not in valid_df.columns:
            raise ValueError(f"Gameweek column '{gw_col}' not found in features_df.")

        gameweeks = sorted(valid_df[gw_col].unique())
        if len(gameweeks) < min_train_gws + 1:
            logger.warning(
                "Not enough gameweeks for %d-split CV with min_train_gws=%d. Available: %d",
                n_splits,
                min_train_gws,
                len(gameweeks),
            )
            # Adjust min_train_gws to allow at least 1 split
            min_train_gws = max(1, len(gameweeks) // 2)

        test_gws_available = [gw for gw in gameweeks if gw > gameweeks[min_train_gws - 1]]
        if not test_gws_available:
            test_gws_available = gameweeks[len(gameweeks) // 2 :]

        # Split test gameweeks into n_splits buckets
        fold_gws = np.array_split(test_gws_available, min(n_splits, len(test_gws_available)))

        fold_metrics: List[Dict[str, Any]] = []
        all_preds: List[float] = []
        all_trues: List[float] = []
        prediction_records: List[Dict[str, Any]] = []

        for fold_idx, current_test_gws in enumerate(fold_gws):
            if len(current_test_gws) == 0:
                continue

            first_test_gw = current_test_gws[0]
            # Strict chronological split: train on strictly prior gameweeks
            train_mask = valid_df[gw_col] < first_test_gw
            test_mask = valid_df[gw_col].isin(current_test_gws)

            train_df = valid_df[train_mask]
            test_df = valid_df[test_mask]

            if train_df.empty or test_df.empty:
                continue

            X_train = train_df[feature_cols].copy()
            y_train = train_df[target_col].copy()
            X_test = test_df[feature_cols].copy()
            y_test = test_df[target_col].copy()

            model = model_class(**model_kwargs)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            metrics = evaluate_predictions(y_test.values, preds)
            ranking = evaluate_ranking_quality(y_test.values, preds, top_k=min(30, len(y_test)))
            combined = {
                **metrics,
                **ranking,
                "fold": fold_idx + 1,
                "train_gws": f"< GW{first_test_gw}",
                "test_gws": [int(g) for g in current_test_gws],
                "n_train_samples": len(train_df),
                "n_test_samples": len(test_df),
            }
            fold_metrics.append(combined)

            all_preds.extend(preds.tolist())
            all_trues.extend(y_test.values.tolist())

            # Collect detailed prediction records for visualization
            for i, (_, row) in enumerate(test_df.iterrows()):
                pred_val = float(preds[i])
                actual_val = float(y_test.iloc[i])
                prediction_records.append({
                    "player_id": int(row.get("player_id", 0)),
                    "web_name": str(row.get("web_name", f"Player {row.get('player_id', '')}")),
                    "team": str(row.get("team", "")),
                    "position": str(row.get("position", "")),
                    "gameweek": int(row.get(gw_col, 0)),
                    "actual": round(actual_val, 2),
                    "predicted": round(pred_val, 2),
                    "residual": round(pred_val - actual_val, 2),
                })

        overall_metrics = evaluate_predictions(all_trues, all_preds)
        overall_ranking = evaluate_ranking_quality(all_trues, all_preds, top_k=50)
        avg_metrics = {**overall_metrics, **overall_ranking}

        logger.info(
            "Chronological CV completed for %s: MAE=%.3f, RMSE=%.3f, RankCorr=%.3f",
            model_class.__name__,
            avg_metrics.get("mae", 0.0),
            avg_metrics.get("rmse", 0.0),
            avg_metrics.get("rank_correlation", 0.0),
        )

        return {
            "model_name": model_class.__name__,
            "fold_metrics": fold_metrics,
            "avg_metrics": avg_metrics,
            "all_predictions": all_preds,
            "all_actuals": all_trues,
            "prediction_records": prediction_records,
        }

    def train_final_model(
        self,
        features_df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "target_points",
        model_class: Type[BasePredictor] = LightGBMPredictor,
        model_kwargs: Optional[dict] = None,
        model_name: str = "best_model",
    ) -> Tuple[BasePredictor, Dict[str, Any]]:
        """Train model on all valid samples and persist to disk."""
        model_kwargs = model_kwargs or {}
        valid_df = features_df.dropna(subset=[target_col]).copy()

        if valid_df.empty:
            raise ValueError("No valid training samples found with non-null target.")

        X = valid_df[feature_cols].copy()
        y = valid_df[target_col].copy()

        model = model_class(**model_kwargs)
        model.fit(X, y)

        preds = model.predict(X)
        metrics = evaluate_predictions(y.values, preds)
        ranking = evaluate_ranking_quality(y.values, preds, top_k=50)

        save_path = os.path.join(self.model_dir, f"{model_name}.joblib")
        model.save(save_path)
        logger.info("Saved final %s to %s", model_class.__name__, save_path)

        result_metrics = {
            "model_type": model_class.__name__,
            "metrics": metrics,
            "ranking": ranking,
            "saved_path": save_path,
            "n_samples": len(valid_df),
            "feature_importance": model.get_feature_importance(),
        }
        return model, result_metrics

    def train_and_evaluate_experiment(
        self,
        features_df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "target_points",
        model_type: str = "lightgbm",
        hyperparameters: Optional[Dict[str, Any]] = None,
        gameweek_range: Tuple[int, int] = (1, 10),
        data_version: str = "v1",
        n_splits: int = 5,
        force_retrain: bool = False,
        run_name: Optional[str] = None,
    ) -> Tuple[BasePredictor, ExperimentMetadata, bool]:
        """Train and evaluate model with intelligent caching, versioning, and experiment tracking.

        If an experiment with the same configuration, gameweek range, and data version
        already exists in the registry, it returns the cached experiment results
        without re-training, unless force_retrain is True.

        Returns:
            Tuple of (fitted_model, experiment_metadata, is_cached).
        """
        model_cls, default_params = resolve_model_class(model_type)
        merged_params = {**default_params, **(hyperparameters or {})}

        min_gw, max_gw = gameweek_range
        config_hash = self.registry.compute_config_hash(
            model_type=model_cls.__name__,
            hyperparameters=merged_params,
            features=feature_cols,
            min_gw=min_gw,
            max_gw=max_gw,
            data_version=data_version,
        )

        # Intelligent Cache Check
        if not force_retrain:
            cached_meta = self.registry.find_cached_experiment(config_hash)
            if cached_meta:
                try:
                    loaded_model = self.registry.load_model(cached_meta.experiment_id)
                    logger.info(
                        "⚡ Cache HIT for experiment %s (%s). Reusing cached results.",
                        cached_meta.experiment_id,
                        cached_meta.run_name,
                    )
                    return loaded_model, cached_meta, True
                except Exception as e:
                    logger.warning("Failed loading cached model %s, will retrain: %s", cached_meta.experiment_id, e)

        # Cache MISS or force_retrain: Run full chronological CV and final fit
        logger.info("🚀 Cache MISS for %s (GW%d-GW%d). Training new experiment...", model_cls.__name__, min_gw, max_gw)

        # Exclude GW1 when >=3 GWs are present because GW1 has zero prior match history,
        # which otherwise teaches models that 0-minute players score high points.
        gw_col = "target_gameweek" if "target_gameweek" in features_df.columns else "gameweek"
        model_df = features_df
        if gw_col in features_df.columns and max_gw >= 3 and (features_df[gw_col] > 1).any():
            model_df = features_df[features_df[gw_col] > 1].copy()

        cv_results = self.chronological_cv(
            features_df=model_df,
            feature_cols=feature_cols,
            target_col=target_col,
            model_class=model_cls,
            model_kwargs=merged_params,
            n_splits=n_splits,
            min_train_gws=max(2, (max_gw - min_gw + 1) // 3),
        )

        # Train final model on all historical samples in range
        valid_df = model_df.dropna(subset=[target_col]).copy()
        X_full = valid_df[feature_cols].copy()
        y_full = valid_df[target_col].copy()

        final_model = model_cls(**merged_params)
        final_model.fit(X_full, y_full)

        # Raw feature importances
        raw_importance = final_model.get_feature_importance()
        # Ensure only active feature_cols are returned
        feat_importance = {k: float(v) for k, v in raw_importance.items() if k in feature_cols}

        # Overall metrics from CV
        overall_metrics = cv_results.get("avg_metrics", {})
        # If no CV predictions were possible, compute fit metrics
        if not overall_metrics or overall_metrics.get("mae", 0.0) == 0.0:
            train_preds = final_model.predict(X_full)
            overall_metrics = evaluate_comprehensive(y_full.values, train_preds, top_k=25)

        # Predictions sample for dashboard visualization (up to top 150 points or sorted by points)
        pred_records = cv_results.get("prediction_records", [])
        if not pred_records:
            full_preds = final_model.predict(X_full)
            gw_col = "target_gameweek" if "target_gameweek" in valid_df.columns else "gameweek"
            for i, (_, row) in enumerate(valid_df.iterrows()):
                pred_v = float(full_preds[i])
                act_v = float(y_full.iloc[i])
                pred_records.append({
                    "player_id": int(row.get("player_id", 0)),
                    "web_name": str(row.get("web_name", f"Player {row.get('player_id', '')}")),
                    "team": str(row.get("team", "")),
                    "position": str(row.get("position", "")),
                    "gameweek": int(row.get(gw_col, 0)),
                    "actual": round(act_v, 2),
                    "predicted": round(pred_v, 2),
                    "residual": round(pred_v - act_v, 2),
                })

        # Sample representative records (top scorers + sample)
        sorted_records = sorted(pred_records, key=lambda x: x["actual"], reverse=True)
        top_records = sorted_records[:60]
        other_records = sorted_records[60:150]
        predictions_sample = top_records + other_records

        # Create experiment metadata
        now_str = datetime.now(timezone.utc).isoformat()
        exp_id = f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        auto_name = run_name or f"{model_cls.__name__}_GW{min_gw}-{max_gw}"
        version_num = self.registry.next_version_number(model_cls.__name__)

        metadata = ExperimentMetadata(
            experiment_id=exp_id,
            run_name=auto_name,
            version=version_num,
            model_type=model_cls.__name__,
            created_at=now_str,
            min_gw=min_gw,
            max_gw=max_gw,
            features=feature_cols,
            hyperparameters=merged_params,
            data_version=data_version,
            config_hash=config_hash,
            metrics=overall_metrics,
            fold_metrics=cv_results.get("fold_metrics", []),
            feature_importance=feat_importance,
            predictions_sample=predictions_sample,
            cached=False,
        )

        # Save model and metadata into experiment registry
        self.registry.save_experiment(metadata, final_model)

        return final_model, metadata, False

    def compare_models(
        self,
        features_df: pd.DataFrame,
        feature_cols: List[str],
        target_col: str = "target_points",
    ) -> pd.DataFrame:
        """Compare all predictor types using chronological CV.

        Returns:
            DataFrame containing model_name, mae, rmse, r2, rank_correlation, prec@50.
        """
        models_to_test = [
            ("Baseline", BaselinePredictor, {}),
            ("Random Forest", RandomForestPredictor, {"n_estimators": 100, "max_depth": 8}),
            ("LightGBM", LightGBMPredictor, {"n_estimators": 150, "max_depth": 6, "learning_rate": 0.08}),
        ]

        # Include XGBoost if available
        try:
            import xgboost  # noqa: F401
            models_to_test.append(("XGBoost", XGBoostPredictor, {"n_estimators": 100, "max_depth": 5}))
        except ImportError:
            logger.info("xgboost not installed; skipping in comparison")

        records = []
        for name, cls_, kwargs_ in models_to_test:
            try:
                cv_res = self.chronological_cv(
                    features_df=features_df,
                    feature_cols=feature_cols,
                    target_col=target_col,
                    model_class=cls_,
                    model_kwargs=kwargs_,
                )
                m = cv_res["avg_metrics"]
                records.append({
                    "model_name": name,
                    "mae": m.get("mae", 0.0),
                    "rmse": m.get("rmse", 0.0),
                    "r2": m.get("r2", 0.0),
                    "rank_correlation": m.get("rank_correlation", 0.0),
                    "precision_at_50": m.get("precision_at_k", 0.0),
                    "capture_rate": m.get("top_k_capture_rate", 0.0),
                })
            except Exception as e:
                logger.error("Failed evaluating model %s: %s", name, e)

        comparison_df = pd.DataFrame(records).sort_values("mae", ascending=True).reset_index(drop=True)
        return comparison_df
