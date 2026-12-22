"""ML package: feature engineering, validation, model architectures, training, evaluation, and experiments."""

from fpl_analyst.ml.base import BasePredictor
from fpl_analyst.ml.baseline import BaselinePredictor
from fpl_analyst.ml.tree_models import (
    LightGBMPredictor,
    RandomForestPredictor,
    XGBoostPredictor,
)
from fpl_analyst.ml.evaluator import (
    create_evaluation_report,
    evaluate_comprehensive,
    evaluate_predictions,
    evaluate_ranking_quality,
)
from fpl_analyst.ml.experiment import (
    ExperimentMetadata,
    ExperimentRegistry,
    TrainingDataCache,
    experiment_registry,
    normalize_model_architecture,
)
from fpl_analyst.ml.trainer import ModelTrainer, resolve_model_class
from fpl_analyst.ml.features import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_features,
    build_training_dataset,
)
from fpl_analyst.ml.validators import (
    validate_features_df,
    validate_history_df,
    validate_players_df,
)

__all__ = [
    "BasePredictor",
    "BaselinePredictor",
    "RandomForestPredictor",
    "XGBoostPredictor",
    "LightGBMPredictor",
    "ModelTrainer",
    "resolve_model_class",
    "evaluate_predictions",
    "evaluate_ranking_quality",
    "evaluate_comprehensive",
    "create_evaluation_report",
    "ExperimentMetadata",
    "ExperimentRegistry",
    "TrainingDataCache",
    "experiment_registry",
    "normalize_model_architecture",
    "FEATURE_COLUMNS",
    "TARGET_COLUMN",
    "build_features",
    "build_training_dataset",
    "validate_players_df",
    "validate_history_df",
    "validate_features_df",
]

# Backward-compatibility alias for unpickling legacy model artifacts
import sys as _sys
from fpl_analyst.ml import (
    base as _base,
    baseline as _baseline,
    tree_models as _tree_models,
    evaluator as _evaluator,
    experiment as _experiment,
    trainer as _trainer,
)
_sys.modules.setdefault("models", _sys.modules[__name__])
_sys.modules.setdefault("models.base", _base)
_sys.modules.setdefault("models.baseline", _baseline)
_sys.modules.setdefault("models.tree_models", _tree_models)
_sys.modules.setdefault("models.evaluator", _evaluator)
_sys.modules.setdefault("models.experiment", _experiment)
_sys.modules.setdefault("models.trainer", _trainer)
