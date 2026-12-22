"""ML Experiment Registry, Versioning, and Intelligent Caching for FPL models."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from fpl_analyst.config import get_settings

logger = logging.getLogger(__name__)


def normalize_model_architecture(model_name: Optional[str]) -> str:
    """Normalize predictor class or identifier names to clean standard architecture labels."""
    if not model_name:
        return "Unknown"
    name = str(model_name).replace("Predictor", "").strip()
    name_lower = name.lower()
    if name_lower in ("xgboost", "xgb"):
        return "XGBoost"
    elif name_lower in ("lightgbm", "lgb", "lgbm"):
        return "LightGBM"
    elif name_lower in ("randomforest", "random_forest", "rf"):
        return "Random Forest"
    elif name_lower in ("baseline", "base"):
        return "Baseline"
    return name


@dataclass
class ExperimentMetadata:
    """Metadata representing a single trained model experiment."""

    experiment_id: str
    run_name: str
    version: str
    model_type: str
    created_at: str
    min_gw: int
    max_gw: int
    features: List[str]
    hyperparameters: Dict[str, Any]
    data_version: str
    config_hash: str
    metrics: Dict[str, float]
    fold_metrics: List[Dict[str, Any]] = field(default_factory=list)
    feature_importance: Dict[str, float] = field(default_factory=dict)
    predictions_sample: List[Dict[str, Any]] = field(default_factory=list)
    model_path: str = ""
    is_active: bool = False
    cached: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to json-serializable dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExperimentMetadata":
        """Instantiate metadata from dict, ignoring extraneous fields."""
        fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in data.items() if k in fields}
        return cls(**filtered)


class TrainingDataCache:
    """In-memory and file-backed cache for engineered training datasets.

    Avoids re-computing expensive feature transformations across historical
    gameweeks when training multiple models on the same historical slice.
    """

    _memory_cache: Dict[str, pd.DataFrame] = {}

    @classmethod
    def make_key(cls, min_gw: int, max_gw: int, data_version: str) -> str:
        """Create cache key for dataset slice."""
        return f"train_data_gw{min_gw}_{max_gw}_{data_version}"

    @classmethod
    def get(cls, min_gw: int, max_gw: int, data_version: str) -> Optional[pd.DataFrame]:
        """Retrieve cached dataset if available."""
        key = cls.make_key(min_gw, max_gw, data_version)
        if key in cls._memory_cache:
            logger.info("Found training dataset in memory cache: %s", key)
            return cls._memory_cache[key].copy()
        return None

    @classmethod
    def put(cls, min_gw: int, max_gw: int, data_version: str, df: pd.DataFrame) -> None:
        """Cache training dataset."""
        if df is None or df.empty:
            return
        key = cls.make_key(min_gw, max_gw, data_version)
        cls._memory_cache[key] = df.copy()
        logger.info("Cached training dataset in memory: %s (%d rows)", key, len(df))

    @classmethod
    def clear(cls) -> None:
        """Clear memory cache."""
        cls._memory_cache.clear()


class ExperimentRegistry:
    """Manages model experiment persistence, versioning, and intelligent caching."""

    def __init__(self, base_dir: Optional[str] = None) -> None:
        settings = get_settings()
        self.base_dir = base_dir or os.path.join(settings.MODEL_DIR, "experiments")
        os.makedirs(self.base_dir, exist_ok=True)
        self.registry_file = os.path.join(self.base_dir, "experiments_index.json")
        self._ensure_index()

    def _ensure_index(self) -> None:
        """Ensure experiment index file exists."""
        if not os.path.exists(self.registry_file):
            with open(self.registry_file, "w", encoding="utf-8") as f:
                json.dump([], f, indent=2)

    def _load_index(self) -> List[Dict[str, Any]]:
        """Load index of all registered experiments."""
        try:
            if os.path.exists(self.registry_file):
                with open(self.registry_file, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception as e:
            logger.warning("Error reading experiment index, resetting: %s", e)
        return []

    def _save_index(self, index: List[Dict[str, Any]]) -> None:
        """Save index to disk."""
        tmp_file = self.registry_file + ".tmp"
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(index, f, indent=2)
        shutil.move(tmp_file, self.registry_file)

    @staticmethod
    def compute_config_hash(
        model_type: str,
        hyperparameters: Dict[str, Any],
        features: List[str],
        min_gw: int,
        max_gw: int,
        data_version: str,
    ) -> str:
        """Generate a deterministic SHA-256 hash representing model configuration and data."""
        # Canonicalize hyperparameters: sort keys, float rounding
        canonical_params = {}
        for k in sorted(hyperparameters.keys()):
            val = hyperparameters[k]
            if isinstance(val, float):
                canonical_params[k] = round(val, 6)
            else:
                canonical_params[k] = val

        canonical_features = sorted(list(set(features)))

        payload = {
            "model_type": model_type.lower().strip(),
            "hyperparameters": canonical_params,
            "features": canonical_features,
            "min_gw": int(min_gw),
            "max_gw": int(max_gw),
            "data_version": str(data_version).strip(),
        }
        raw_json = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(raw_json.encode("utf-8")).hexdigest()

    def find_cached_experiment(
        self,
        config_hash: str,
    ) -> Optional[ExperimentMetadata]:
        """Find an existing experiment that exactly matches the config hash and has a valid saved model."""
        index = self._load_index()
        for item in reversed(index):
            if item.get("config_hash") == config_hash:
                exp_id = item.get("experiment_id")
                exp_detail = self.get_experiment(exp_id)
                if exp_detail:
                    model_path = exp_detail.get("model_path", "")
                    if model_path and os.path.exists(model_path):
                        meta = ExperimentMetadata.from_dict(exp_detail)
                        meta.cached = True
                        return meta
        return None

    def save_experiment(
        self,
        metadata: ExperimentMetadata,
        model: Any,
    ) -> ExperimentMetadata:
        """Persist a trained model and its experiment metadata."""
        exp_id = metadata.experiment_id
        model_filename = f"{exp_id}.joblib"
        model_path = os.path.join(self.base_dir, model_filename)

        # Save model weights / predictor
        joblib.dump(model, model_path)
        metadata.model_path = model_path

        # Save individual experiment metadata JSON
        meta_filename = f"{exp_id}.json"
        meta_path = os.path.join(self.base_dir, meta_filename)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata.to_dict(), f, indent=2)

        # Update index with summary entry (exclude large prediction samples from index)
        index = self._load_index()
        summary = {
            "experiment_id": metadata.experiment_id,
            "run_name": metadata.run_name,
            "version": metadata.version,
            "model_type": metadata.model_type,
            "created_at": metadata.created_at,
            "min_gw": metadata.min_gw,
            "max_gw": metadata.max_gw,
            "config_hash": metadata.config_hash,
            "data_version": metadata.data_version,
            "metrics": metadata.metrics,
            "model_path": model_path,
            "is_active": metadata.is_active,
            "n_features": len(metadata.features),
        }

        # Remove existing if overwriting
        index = [item for item in index if item.get("experiment_id") != exp_id]
        index.append(summary)
        self._save_index(index)

        logger.info("Saved experiment %s (version: %s) to %s", exp_id, metadata.version, meta_path)
        return metadata

    def list_experiments(self, limit: int = 100) -> List[Dict[str, Any]]:
        """List summary metadata for registered experiments in reverse chronological order."""
        index = self._load_index()
        # Sort newest first
        sorted_index = sorted(index, key=lambda x: x.get("created_at", ""), reverse=True)
        return sorted_index[:limit]

    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Load full experiment metadata including prediction samples."""
        meta_path = os.path.join(self.base_dir, f"{experiment_id}.json")
        if not os.path.exists(meta_path):
            return None
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error("Failed to load experiment %s: %s", experiment_id, e)
            return None

    def load_model(self, experiment_id: str) -> Any:
        """Load the persisted model instance for an experiment."""
        exp = self.get_experiment(experiment_id)
        if not exp:
            raise FileNotFoundError(f"Experiment {experiment_id} not found.")
        model_path = exp.get("model_path")
        if not model_path or not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file for {experiment_id} not found at {model_path}")
        return joblib.load(model_path)

    def set_active_model(self, experiment_id: str, active_model_dest: Optional[str] = None) -> bool:
        """Set the model of an experiment as the production active model."""
        exp = self.get_experiment(experiment_id)
        if not exp:
            return False
        src_path = exp.get("model_path")
        if not src_path or not os.path.exists(src_path):
            return False

        settings = get_settings()
        model_dir = os.path.dirname(self.base_dir) if self.base_dir else settings.MODEL_DIR
        dest_path = active_model_dest or os.path.join(model_dir, "best_model.joblib")
        shutil.copy2(src_path, dest_path)

        # Update index active flags
        index = self._load_index()
        for item in index:
            item["is_active"] = (item.get("experiment_id") == experiment_id)
        self._save_index(index)

        # Update detail JSON
        meta_path = os.path.join(self.base_dir, f"{experiment_id}.json")
        if os.path.exists(meta_path):
            exp["is_active"] = True
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(exp, f, indent=2)

        # Write production metadata alongside best_model.joblib
        prod_meta_path = os.path.join(model_dir, "production_metadata.json")
        prod_meta = {
            "experiment_id": exp.get("experiment_id"),
            "model_type": exp.get("model_type"),
            "model_architecture": normalize_model_architecture(exp.get("model_type")),
            "version": exp.get("version", "v1.0.0"),
            "run_name": exp.get("run_name"),
            "activated_at": datetime.now(timezone.utc).isoformat(),
            "min_gw": exp.get("min_gw"),
            "max_gw": exp.get("max_gw"),
            "features": exp.get("features", []),
            "hyperparameters": exp.get("hyperparameters", {}),
            "metrics": exp.get("metrics", {}),
            "model_path": dest_path,
        }
        try:
            with open(prod_meta_path, "w", encoding="utf-8") as f:
                json.dump(prod_meta, f, indent=2)
        except Exception as e:
            logger.warning("Could not write production_metadata.json: %s", e)

        logger.info("Experiment %s promoted to active production model: %s (%s)", experiment_id, dest_path, prod_meta["model_architecture"])
        return True

    def get_active_production_metadata(self) -> Dict[str, Any]:
        """Retrieve production metadata for the currently active production model."""
        settings = get_settings()
        model_dir = os.path.dirname(self.base_dir) if self.base_dir else settings.MODEL_DIR
        prod_meta_path = os.path.join(model_dir, "production_metadata.json")
        if os.path.exists(prod_meta_path):
            try:
                with open(prod_meta_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning("Could not read production_metadata.json: %s", e)

        # Fallback to index
        index = self._load_index()
        for item in index:
            if item.get("is_active"):
                detail = self.get_experiment(item.get("experiment_id"))
                if detail:
                    return {
                        "experiment_id": detail.get("experiment_id"),
                        "model_type": detail.get("model_type"),
                        "model_architecture": normalize_model_architecture(detail.get("model_type")),
                        "version": detail.get("version", "v1.0.0"),
                        "run_name": detail.get("run_name"),
                        "activated_at": detail.get("created_at"),
                        "min_gw": detail.get("min_gw"),
                        "max_gw": detail.get("max_gw"),
                        "features": detail.get("features", []),
                        "hyperparameters": detail.get("hyperparameters", {}),
                        "metrics": detail.get("metrics", {}),
                        "model_path": os.path.join(model_dir, "best_model.joblib"),
                    }

        # Fallback to inspect best_model.joblib directly
        best_model_path = os.path.join(model_dir, "best_model.joblib")
        if os.path.exists(best_model_path):
            try:
                m = joblib.load(best_model_path)
                m_type = type(m).__name__
                return {
                    "experiment_id": "persisted_checkpoint",
                    "model_type": m_type,
                    "model_architecture": normalize_model_architecture(m_type),
                    "version": "production",
                    "run_name": f"{m_type}_checkpoint",
                    "activated_at": datetime.fromtimestamp(os.path.getmtime(best_model_path), timezone.utc).isoformat(),
                    "features": getattr(m, "feature_names_", []),
                    "hyperparameters": {},
                    "metrics": {},
                    "model_path": best_model_path,
                }
            except Exception as e:
                logger.warning("Could not inspect best_model.joblib: %s", e)

        return {
            "experiment_id": "",
            "model_type": "None",
            "model_architecture": "None",
            "version": "none",
            "run_name": "",
            "activated_at": "",
            "features": [],
            "hyperparameters": {},
            "metrics": {},
            "model_path": "",
        }

    def set_active_model_by_type(self, model_type: str) -> bool:
        """Find the newest experiment matching model_type and promote it to production."""
        clean_target = normalize_model_architecture(model_type).lower()
        index = self._load_index()
        # Find newest experiment for this type
        for item in reversed(index):
            arch = normalize_model_architecture(item.get("model_type", "")).lower()
            if arch == clean_target:
                return self.set_active_model(item["experiment_id"])
        return False

    def delete_experiment(self, experiment_id: str) -> bool:
        """Delete an experiment and its saved artifacts."""
        index = self._load_index()
        initial_len = len(index)
        index = [item for item in index if item.get("experiment_id") != experiment_id]
        if len(index) == initial_len:
            return False
        self._save_index(index)

        # Delete files
        for ext in (".json", ".joblib"):
            path = os.path.join(self.base_dir, f"{experiment_id}{ext}")
            if os.path.exists(path):
                try:
                    os.remove(path)
                except Exception as e:
                    logger.warning("Could not delete %s: %s", path, e)
        return True

    def next_version_number(self, model_type: str) -> str:
        """Generate next version identifier for model type."""
        index = self._load_index()
        type_prefix = model_type.lower().replace("predictor", "").replace(" ", "")
        matching = [item for item in index if type_prefix in item.get("model_type", "").lower()]
        count = len(matching) + 1
        return f"v1.{count}.0"

    def compare_experiments(self, experiment_ids: List[str]) -> Dict[str, Any]:
        """Compare multiple experiments side-by-side."""
        results = []
        for exp_id in experiment_ids:
            exp = self.get_experiment(exp_id)
            if exp:
                results.append(exp)

        if not results:
            return {"experiments": [], "comparison_table": []}

        # Build comparison records
        records = []
        for exp in results:
            m = exp.get("metrics", {})
            records.append({
                "experiment_id": exp.get("experiment_id"),
                "run_name": exp.get("run_name"),
                "version": exp.get("version"),
                "model_type": exp.get("model_type"),
                "created_at": exp.get("created_at"),
                "gameweeks": f"GW{exp.get('min_gw')}-{exp.get('max_gw')}",
                "num_features": len(exp.get("features", [])),
                "mae": m.get("mae"),
                "rmse": m.get("rmse"),
                "r2": m.get("r2"),
                "rank_correlation": m.get("rank_correlation"),
                "top_player_accuracy": m.get("top_player_accuracy", m.get("precision_at_k")),
                "top_player_mae": m.get("top_player_mae"),
                "capture_rate": m.get("top_k_capture_rate"),
                "is_active": exp.get("is_active", False),
            })

        return {
            "experiments": results,
            "comparison_table": records,
        }


# Singleton registry instance
experiment_registry = ExperimentRegistry()
