"""Abstract base class for all FPL prediction models."""

import os
import logging
from abc import ABC, abstractmethod
from typing import Dict

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BasePredictor(ABC):
    """Abstract base class for all prediction models.

    All predictors must implement fit, predict, and get_feature_importance.
    Provides default save/load functionality via joblib serialization.
    """

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BasePredictor":
        """Train the model on feature matrix X and target y.

        Args:
            X: Feature DataFrame with shape (n_samples, n_features).
            y: Target Series with shape (n_samples,).

        Returns:
            self for method chaining.
        """
        ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate predictions for the given feature matrix.

        Args:
            X: Feature DataFrame with shape (n_samples, n_features).

        Returns:
            Array of predicted values with shape (n_samples,).
        """
        ...

    @abstractmethod
    def get_feature_importance(self) -> Dict[str, float]:
        """Return a mapping of feature names to their importance scores.

        Returns:
            Dictionary mapping feature name to importance value.
        """
        ...

    def save(self, path: str) -> None:
        """Save the model to disk using joblib.

        Args:
            path: File path to save the model to.
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        joblib.dump(self, path)
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str) -> "BasePredictor":
        """Load a model from disk.

        Args:
            path: File path to load the model from.

        Returns:
            The deserialized BasePredictor instance.

        Raises:
            FileNotFoundError: If the model file does not exist.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        model = joblib.load(path)
        logger.info("Model loaded from %s", path)
        return model
