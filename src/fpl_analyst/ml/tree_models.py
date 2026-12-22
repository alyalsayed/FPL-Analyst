"""Tree-based ensemble predictors for FPL points.

Provides Random Forest, XGBoost, and LightGBM regressors, all conforming
to the :class:`models.base.BasePredictor` interface.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from fpl_analyst.ml.base import BasePredictor

logger = logging.getLogger(__name__)


# ====================================================================== #
# Random Forest
# ====================================================================== #


class RandomForestPredictor(BasePredictor):
    """Random Forest regressor for FPL points prediction.

    Wraps :class:`sklearn.ensemble.RandomForestRegressor` and clips
    predictions to the realistic FPL points range [0, 25].
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 10,
        min_samples_leaf: int = 5,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
        )
        self.feature_names_: Optional[List[str]] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestPredictor":
        """Train the Random Forest on *X* and *y*.

        Args:
            X: Feature DataFrame.
            y: Target series.

        Returns:
            self
        """
        self.feature_names_ = list(X.columns)
        X_clean = X.fillna(0).values
        self.model.fit(X_clean, y.values)
        logger.info("RandomForestPredictor fitted on %d samples", len(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict and clip to [0, 25].

        Args:
            X: Feature DataFrame.

        Returns:
            Clipped prediction array.
        """
        X_clean = X.fillna(0).values
        preds = self.model.predict(X_clean)
        return np.clip(preds, 0, 25)

    def get_feature_importance(self) -> Dict[str, float]:
        """Return Gini-importance for each feature.

        Returns:
            Feature-name → importance mapping.
        """
        names = self.feature_names_ or [f"f{i}" for i in range(len(self.model.feature_importances_))]
        return dict(zip(names, self.model.feature_importances_.tolist()))


# ====================================================================== #
# XGBoost
# ====================================================================== #


class XGBoostPredictor(BasePredictor):
    """XGBoost regressor for FPL points prediction.

    Wraps :class:`xgboost.XGBRegressor` and clips predictions to [0, 25].
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.feature_names_: Optional[List[str]] = None

        # Lazy import to make the module loadable without xgboost installed
        import xgboost as xgb  # noqa: F811

        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            n_jobs=-1,
            verbosity=0,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostPredictor":
        """Train the XGBoost model.

        Args:
            X: Feature DataFrame.
            y: Target series.

        Returns:
            self
        """
        self.feature_names_ = list(X.columns)
        X_clean = X.fillna(0).values
        self.model.fit(X_clean, y.values)
        logger.info("XGBoostPredictor fitted on %d samples", len(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict and clip to [0, 25].

        Args:
            X: Feature DataFrame.

        Returns:
            Clipped prediction array.
        """
        X_clean = X.fillna(0).values
        preds = self.model.predict(X_clean)
        return np.clip(preds, 0, 25)

    def get_feature_importance(self) -> Dict[str, float]:
        """Return XGBoost feature importance (weight-based).

        Returns:
            Feature-name → importance mapping.
        """
        names = self.feature_names_ or [f"f{i}" for i in range(len(self.model.feature_importances_))]
        return dict(zip(names, self.model.feature_importances_.tolist()))


# ====================================================================== #
# LightGBM
# ====================================================================== #


class LightGBMPredictor(BasePredictor):
    """LightGBM regressor for FPL points prediction.

    Wraps :class:`lightgbm.LGBMRegressor` and clips predictions to [0, 25].
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        num_leaves: int = 31,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.random_state = random_state
        self.feature_names_: Optional[List[str]] = None

        # Lazy import
        import lightgbm as lgb  # noqa: F811

        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LightGBMPredictor":
        """Train the LightGBM model.

        Args:
            X: Feature DataFrame.
            y: Target series.

        Returns:
            self
        """
        self.feature_names_ = list(X.columns)
        X_clean = X.fillna(0).values
        self.model.fit(X_clean, y.values)
        logger.info("LightGBMPredictor fitted on %d samples", len(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict and clip to [0, 25].

        Args:
            X: Feature DataFrame.

        Returns:
            Clipped prediction array.
        """
        X_clean = X.fillna(0).values
        preds = self.model.predict(X_clean)
        return np.clip(preds, 0, 25)

    def get_feature_importance(self) -> Dict[str, float]:
        """Return LightGBM split-based feature importance.

        Returns:
            Feature-name → importance mapping.
        """
        names = self.feature_names_ or [f"f{i}" for i in range(len(self.model.feature_importances_))]
        raw = self.model.feature_importances_.tolist()
        # Normalise so they sum to 1
        total = sum(raw)
        if total > 0:
            raw = [v / total for v in raw]
        return dict(zip(names, raw))
