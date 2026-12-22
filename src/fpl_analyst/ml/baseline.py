"""Baseline statistical predictor for FPL points.

Uses a simple weighted-average of recent form, adjusted by fixture
difficulty and home-advantage factors estimated from training data.
"""

import logging
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd

from fpl_analyst.ml.base import BasePredictor

logger = logging.getLogger(__name__)


class BaselinePredictor(BasePredictor):
    """Simple statistical baseline using weighted recent form.

    Prediction formula::

        raw = 0.5 * form_3gw + 0.3 * form_5gw + 0.2 * form_10gw
        adjusted = raw * home_factor * difficulty_factor

    where ``home_factor`` and ``difficulty_factor`` are learned from
    training data in :meth:`fit`.
    """

    def __init__(self) -> None:
        self.home_advantage: float = 0.0
        self.difficulty_adjustments: Dict[float, float] = {}
        self.mean_difficulty_adj: float = 1.0
        self.feature_names_: Optional[list] = None
        self._is_fitted: bool = False

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaselinePredictor":
        """Compute home-advantage factor and per-difficulty adjustments.

        Args:
            X: Feature DataFrame.
            y: Target points.

        Returns:
            self
        """
        self.feature_names_ = list(X.columns)

        df = X.copy()
        df["_target"] = y.values

        # Fill NaN for safety
        df = df.fillna(0)

        # --- home advantage ------------------------------------------------
        if "is_home_next" in df.columns:
            home_mean = df.loc[df["is_home_next"] == 1, "_target"].mean()
            away_mean = df.loc[df["is_home_next"] == 0, "_target"].mean()
            if pd.notna(home_mean) and pd.notna(away_mean) and away_mean > 0:
                self.home_advantage = (home_mean - away_mean) / away_mean
            else:
                self.home_advantage = 0.0
        else:
            self.home_advantage = 0.0

        # --- difficulty adjustments ----------------------------------------
        if "fixture_difficulty_next_1" in df.columns:
            overall_mean = df["_target"].mean()
            overall_mean = overall_mean if overall_mean > 0 else 1.0
            for diff_val, grp in df.groupby("fixture_difficulty_next_1"):
                grp_mean = grp["_target"].mean()
                self.difficulty_adjustments[float(diff_val)] = grp_mean / overall_mean
            self.mean_difficulty_adj = float(
                np.mean(list(self.difficulty_adjustments.values()))
            )
        else:
            self.mean_difficulty_adj = 1.0

        self._is_fitted = True
        logger.info(
            "BaselinePredictor fitted — home advantage %.3f, %d difficulty buckets",
            self.home_advantage,
            len(self.difficulty_adjustments),
        )
        return self

    # ------------------------------------------------------------------ #
    # Prediction
    # ------------------------------------------------------------------ #

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Apply weighted-average form with adjustments.

        Args:
            X: Feature DataFrame.

        Returns:
            Predicted points clipped to [0, 25].
        """
        df = X.fillna(0)

        form_3 = df.get("form_3gw", pd.Series(0, index=df.index)).astype(float)
        form_5 = df.get("form_5gw", pd.Series(0, index=df.index)).astype(float)
        form_10 = df.get("form_10gw", pd.Series(0, index=df.index)).astype(float)

        raw = 0.5 * form_3 + 0.3 * form_5 + 0.2 * form_10

        # Home adjustment
        is_home = df.get("is_home_next", pd.Series(0, index=df.index)).astype(float)
        home_factor = 1.0 + is_home * self.home_advantage

        # Difficulty adjustment
        if "fixture_difficulty_next_1" in df.columns:
            diff_factor = df["fixture_difficulty_next_1"].map(
                self.difficulty_adjustments
            ).fillna(self.mean_difficulty_adj)
        else:
            diff_factor = self.mean_difficulty_adj

        preds = raw * home_factor * diff_factor
        return np.clip(preds.values, 0, 25)

    # ------------------------------------------------------------------ #
    # Feature importance
    # ------------------------------------------------------------------ #

    def get_feature_importance(self) -> Dict[str, float]:
        """Return the static weight-based feature importance.

        Returns:
            Dictionary mapping feature names to importance values.
        """
        importance: Dict[str, float] = {}
        if self.feature_names_:
            for name in self.feature_names_:
                importance[name] = 0.0
        importance["form_3gw"] = 0.50
        importance["form_5gw"] = 0.30
        importance["form_10gw"] = 0.20
        importance["is_home_next"] = 0.05
        importance["fixture_difficulty_next_1"] = 0.05
        return importance
