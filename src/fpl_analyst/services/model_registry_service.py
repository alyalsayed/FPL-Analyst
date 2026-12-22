"""Service for ML model experiment tracking, training, and production registry."""

from __future__ import annotations

import os
import hashlib
import logging
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from fpl_analyst.config import get_settings
from fpl_analyst.ml.base import BasePredictor
from fpl_analyst.ml.experiment import ExperimentRegistry, TrainingDataCache, normalize_model_architecture, experiment_registry
from fpl_analyst.ml.trainer import ModelTrainer
from fpl_analyst.ml.features import FEATURE_COLUMNS, TARGET_COLUMN, build_training_dataset

logger = logging.getLogger(__name__)


class ModelRegistryService:
    """Manages model experiments, training datasets, and active production model promotion."""

    def __init__(self, settings: Optional[Any] = None) -> None:
        self.settings = settings or get_settings()

    def get_registry(self, custom_base_dir: Optional[str] = None) -> ExperimentRegistry:
        """Return ExperimentRegistry instance for the configured experiments directory."""
        base_dir = custom_base_dir or os.path.join(self.settings.MODEL_DIR, "experiments")
        return ExperimentRegistry(base_dir=base_dir)

    def get_active_model_display_name(self, service: Any) -> str:
        """Return standardized human-readable name of active model (e.g. 'XGBoost')."""
        if service.active_model is not None:
            return normalize_model_architecture(type(service.active_model).__name__)
        elif service.active_model_name and service.active_model_name != "None":
            return normalize_model_architecture(service.active_model_name)
        return "None (No Model Loaded)"

    def get_active_model_info(self, service: Any) -> Dict[str, Any]:
        """Return detailed info about the currently active production model."""
        reg = self.get_registry()
        prod_meta = reg.get_active_production_metadata()
        display_name = self.get_active_model_display_name(service)
        version = prod_meta.get("version", "v1.0.0") if prod_meta else "v1.0.0"
        exp_id = prod_meta.get("experiment_id", "") if prod_meta else ""
        return {
            "model_name": service.active_model_name,
            "model_architecture": display_name,
            "version": version,
            "experiment_id": exp_id,
            "is_loaded": service.active_model is not None,
            "error": service.active_model_error,
            "activated_at": prod_meta.get("activated_at", "") if prod_meta else "",
            "features_count": len(prod_meta.get("features", [])) if prod_meta else 0,
        }

    def get_completed_gameweek_ids(self, service: Any) -> List[int]:
        """Return list of finished historical gameweek numbers in ascending order."""
        service.load_data()
        if service.gameweeks_df is None or service.gameweeks_df.empty:
            return [1]
        finished_gws = service.gameweeks_df[service.gameweeks_df["finished"] == True]
        if not finished_gws.empty:
            return sorted(finished_gws["id"].astype(int).tolist())
        current_gws = service.gameweeks_df[service.gameweeks_df["is_current"] == True]
        if not current_gws.empty:
            curr = int(current_gws.iloc[0]["id"])
            return list(range(1, curr))
        return [1]

    def get_data_version(self, service: Any) -> str:
        """Compute deterministic fingerprint of current FPL data state."""
        service.load_data()
        completed = self.get_completed_gameweek_ids(service)
        max_gw = max(completed) if completed else 1
        num_players = len(service.players_df) if service.players_df is not None else 0
        total_pts = int(service.players_df["total_points"].sum()) if (service.players_df is not None and "total_points" in service.players_df.columns) else 0
        hist_count = len(service.history_dict)
        max_hist_round = max(
            (int(df["round"].max()) for df in service.history_dict.values() if df is not None and not df.empty and "round" in df.columns and df["round"].notna().any()),
            default=0,
        )
        raw_key = f"v2_gws_{len(completed)}_max{max_gw}_p{num_players}_pts{total_pts}_h{hist_count}_hr{max_hist_round}"
        return hashlib.md5(raw_key.encode("utf-8")).hexdigest()[:10]

    def get_training_dataset(
        self,
        service: Any,
        min_gw: int,
        max_gw: int,
        top_players_count: int = 200,
    ) -> pd.DataFrame:
        """Fetch or build training dataset across completed gameweeks using intelligent data caching."""
        service.load_data()
        completed = self.get_completed_gameweek_ids(service)
        max_completed = max(completed) if completed else 1

        if min_gw < 1:
            raise ValueError(f"min_gw ({min_gw}) cannot be less than 1.")
        if max_gw > max_completed:
            raise ValueError(
                f"Selected Gameweek range ({min_gw}, {max_gw}) contains uncompleted gameweeks. "
                f"Maximum completed historical Gameweek is GW{max_completed}."
            )
        if min_gw > max_gw:
            raise ValueError(f"min_gw ({min_gw}) cannot exceed max_gw ({max_gw}).")

        top_pids = service.players_df.sort_values("total_points", ascending=False)["id"].head(top_players_count).tolist()
        service.get_histories_for_players(top_pids)

        data_ver = self.get_data_version(service)
        cached_df = TrainingDataCache.get(min_gw, max_gw, data_ver)
        if cached_df is not None and not cached_df.empty:
            return cached_df

        training_df = build_training_dataset(
            players_df=service.players_df,
            history_dict=service.history_dict,
            fixtures_df=service.fixtures_df,
            teams_df=service.teams_df,
            understat_df=service.understat_df,
            gameweek_range=(min_gw, max_gw),
        )

        TrainingDataCache.put(min_gw, max_gw, data_ver, training_df)
        return training_df

    def train_experiment(
        self,
        service: Any,
        model_type: str = "lightgbm",
        min_gw: int = 1,
        max_gw: Optional[int] = None,
        hyperparameters: Optional[Dict[str, Any]] = None,
        features: Optional[List[str]] = None,
        force_retrain: bool = False,
        run_name: Optional[str] = None,
    ) -> Tuple[Any, Dict[str, Any], bool]:
        """Train or load cached experiment model with validation on completed historical gameweeks."""
        completed_gws = self.get_completed_gameweek_ids(service)
        max_completed = max(completed_gws) if completed_gws else 1

        target_max_gw = max_gw if max_gw is not None else max_completed
        if target_max_gw > max_completed:
            raise ValueError(
                f"Gameweek {target_max_gw} is in the future. "
                f"Only completed gameweeks 1 to {max_completed} can be selected."
            )
        if min_gw < 1:
            raise ValueError("min_gw must be >= 1.")
        if min_gw > target_max_gw:
            raise ValueError(f"min_gw ({min_gw}) cannot be greater than max_gw ({target_max_gw}).")

        selected_features = features if (features and len(features) > 0) else FEATURE_COLUMNS
        valid_features = [f for f in selected_features if f in FEATURE_COLUMNS]
        if not valid_features:
            valid_features = FEATURE_COLUMNS

        training_df = self.get_training_dataset(service, min_gw, target_max_gw)
        if training_df.empty or TARGET_COLUMN not in training_df.columns:
            raise ValueError("Insufficient training data available for the selected Gameweek range.")

        trainer = ModelTrainer(model_dir=service.settings.MODEL_DIR)
        model, metadata, is_cached = trainer.train_and_evaluate_experiment(
            features_df=training_df,
            feature_cols=valid_features,
            target_col=TARGET_COLUMN,
            model_type=model_type,
            hyperparameters=hyperparameters,
            gameweek_range=(min_gw, target_max_gw),
            data_version=self.get_data_version(service),
            force_retrain=force_retrain,
            run_name=run_name,
        )

        return model, metadata.to_dict(), is_cached

    def list_experiments(self, limit: int = 100) -> List[Dict[str, Any]]:
        """List registered experiments."""
        return experiment_registry.list_experiments(limit=limit)

    def get_experiment_detail(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Get complete experiment details."""
        return experiment_registry.get_experiment(experiment_id)

    def compare_experiments(self, experiment_ids: List[str]) -> Dict[str, Any]:
        """Compare multiple experiments."""
        return experiment_registry.compare_experiments(experiment_ids)

    def activate_experiment_model(self, service: Any, experiment_id: str, registry: Optional[Any] = None) -> bool:
        """Promote an experiment to the active production model and clear all dependent caches."""
        reg = registry or self.get_registry()
        success = reg.set_active_model(experiment_id)
        if success:
            service._load_saved_model()
            service.clear_all_prediction_caches()
            logger.info("Successfully activated experiment %s as %s", experiment_id, self.get_active_model_display_name(service))
        return success

    def set_active_production_model(
        self,
        service: Any,
        experiment_id: Optional[str] = None,
        model_type: Optional[str] = None,
        registry: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Promote an experiment or architecture type to active production and clear all caches."""
        reg = registry or self.get_registry()

        success = False
        if experiment_id:
            success = reg.set_active_model(experiment_id)
        elif model_type:
            success = reg.set_active_model_by_type(model_type)

        if not success:
            target_desc = f"experiment_id='{experiment_id}'" if experiment_id else f"model_type='{model_type}'"
            raise ValueError(f"Could not activate production model for {target_desc}. No matching checkpoint found.")

        service._load_saved_model()
        service.clear_all_prediction_caches()
        return self.get_active_model_info(service)

    def delete_experiment(self, experiment_id: str) -> bool:
        """Delete an experiment."""
        return experiment_registry.delete_experiment(experiment_id)
