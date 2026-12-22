"""Evaluation metrics and reporting for FPL prediction models."""

import os
import logging
from typing import Dict, List, Optional, Union
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)


def evaluate_predictions(
    y_true: Union[np.ndarray, pd.Series, List[float]],
    y_pred: Union[np.ndarray, pd.Series, List[float]],
) -> Dict[str, float]:
    """Calculate standard regression metrics: MAE, RMSE, R², Spearman rank correlation, and Pearson r.

    Args:
        y_true: Ground truth target values.
        y_pred: Predicted target values.

    Returns:
        Dict with keys: 'mae', 'rmse', 'r2', 'rank_correlation', 'pearson_correlation'.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    # Filter out NaNs if any
    mask = ~np.isnan(y_true_arr) & ~np.isnan(y_pred_arr)
    y_t = y_true_arr[mask]
    y_p = y_pred_arr[mask]

    if len(y_t) == 0:
        logger.warning("Empty arrays provided for evaluation.")
        return {
            "mae": 0.0,
            "rmse": 0.0,
            "r2": 0.0,
            "rank_correlation": 0.0,
            "pearson_correlation": 0.0,
        }

    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    
    # R2 can be volatile if variance is 0
    if np.var(y_t) > 1e-9:
        r2 = float(r2_score(y_t, y_p))
    else:
        r2 = 0.0

    # Spearman rank correlation
    if len(y_t) > 1 and np.std(y_t) > 1e-9 and np.std(y_p) > 1e-9:
        s_corr, _ = spearmanr(y_t, y_p)
        rank_corr = float(s_corr) if not np.isnan(s_corr) else 0.0
        p_corr, _ = pearsonr(y_t, y_p)
        pearson_corr = float(p_corr) if not np.isnan(p_corr) else 0.0
    else:
        rank_corr = 0.0
        pearson_corr = 0.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "rank_correlation": round(rank_corr, 4),
        "pearson_correlation": round(pearson_corr, 4),
    }


def evaluate_ranking_quality(
    y_true: Union[np.ndarray, pd.Series, List[float]],
    y_pred: Union[np.ndarray, pd.Series, List[float]],
    top_k: int = 50,
) -> Dict[str, float]:
    """Evaluate how well the model ranks the top-performing players.

    Metrics:
    - precision_at_k: Overlap between top-k predicted and top-k actual.
    - top_k_capture_rate: Sum of actual points of top-k predicted vs top-k actual points.
    - ndcg_at_k: Normalized Discounted Cumulative Gain at rank k.
    - top_player_accuracy: Alias for precision_at_k (accuracy of identifying top scorers).
    - top_player_mae: Mean absolute error specifically for the true top-k scoring players.

    Args:
        y_true: Ground truth target values.
        y_pred: Predicted target values.
        top_k: Number of top players to evaluate.

    Returns:
        Dict with keys: 'precision_at_k', 'top_k_capture_rate', 'ndcg_at_k',
        'top_player_accuracy', 'top_player_mae'.
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    mask = ~np.isnan(y_true_arr) & ~np.isnan(y_pred_arr)
    y_t = y_true_arr[mask]
    y_p = y_pred_arr[mask]

    n = len(y_t)
    if n == 0:
        return {
            "precision_at_k": 0.0,
            "top_k_capture_rate": 0.0,
            "ndcg_at_k": 0.0,
            "top_player_accuracy": 0.0,
            "top_player_mae": 0.0,
        }

    k = min(top_k, n)

    # Actual top-k indices
    actual_top_indices_list = list(np.argsort(y_t)[::-1][:k])
    actual_top_indices = set(actual_top_indices_list)
    # Predicted top-k indices
    pred_top_indices = list(np.argsort(y_p)[::-1][:k])

    # 1. Precision@k (Top player accuracy)
    overlap = len(actual_top_indices.intersection(pred_top_indices))
    precision_at_k = overlap / k

    # 2. Capture rate (points gained by picking predicted top-k vs optimal top-k)
    max_possible_pts = np.sum(y_t[list(actual_top_indices)])
    predicted_picked_pts = np.sum(y_t[pred_top_indices])
    capture_rate = (predicted_picked_pts / max_possible_pts) if max_possible_pts > 0 else 0.0

    # 3. NDCG@k
    relevance_pred = y_t[pred_top_indices]
    relevance_ideal = y_t[actual_top_indices_list]

    discounts = np.log2(np.arange(2, k + 2))
    dcg = np.sum((2 ** np.maximum(0, relevance_pred) - 1) / discounts)
    idcg = np.sum((2 ** np.maximum(0, relevance_ideal) - 1) / discounts)
    ndcg = (dcg / idcg) if idcg > 0 else 0.0

    # 4. Top player MAE (MAE specifically evaluated on the actual top-k scorers)
    top_actual_trues = y_t[actual_top_indices_list]
    top_actual_preds = y_p[actual_top_indices_list]
    top_mae = float(np.mean(np.abs(top_actual_trues - top_actual_preds))) if len(top_actual_trues) > 0 else 0.0

    return {
        "precision_at_k": round(float(precision_at_k), 4),
        "top_k_capture_rate": round(float(capture_rate), 4),
        "ndcg_at_k": round(float(ndcg), 4),
        "top_player_accuracy": round(float(precision_at_k), 4),
        "top_player_mae": round(float(top_mae), 4),
    }


def evaluate_comprehensive(
    y_true: Union[np.ndarray, pd.Series, List[float]],
    y_pred: Union[np.ndarray, pd.Series, List[float]],
    top_k: int = 25,
) -> Dict[str, float]:
    """Calculate combined comprehensive evaluation metrics across regression and top player ranking.

    Args:
        y_true: Ground truth target values.
        y_pred: Predicted target values.
        top_k: Top-k cutoff for top player evaluation.

    Returns:
        Unified dictionary with MAE, RMSE, R², Spearman rank corr, Pearson corr,
        precision@k, capture rate, ndcg, and top player accuracy/MAE.
    """
    reg = evaluate_predictions(y_true, y_pred)
    rank = evaluate_ranking_quality(y_true, y_pred, top_k=top_k)
    return {**reg, **rank}


def create_evaluation_report(
    model_results: Dict[str, Dict],
    output_path: Optional[str] = None,
) -> str:
    """Create a formatted comparison report string across multiple models.

    Args:
        model_results: Mapping of model_name -> dict containing 'metrics' (and optionally 'ranking').
        output_path: Optional file path to persist the report.

    Returns:
        Formatted markdown table string.
    """
    lines = [
        "# Model Evaluation and Comparison Report",
        "",
        "| Model | MAE | RMSE | R² | Rank Corr (Spearman) | Prec@50 | Capture Rate |",
        "|---|---|---|---|---|---|---|",
    ]

    for model_name, res in model_results.items():
        metrics = res.get("metrics", res)
        ranking = res.get("ranking", {})
        mae = metrics.get("mae", 0.0)
        rmse = metrics.get("rmse", 0.0)
        r2 = metrics.get("r2", 0.0)
        corr = metrics.get("rank_correlation", 0.0)
        prec = ranking.get("precision_at_k", ranking.get("top_player_accuracy", "-"))
        cap = ranking.get("top_k_capture_rate", "-")

        lines.append(
            f"| {model_name} | {mae:.3f} | {rmse:.3f} | {r2:.3f} | {corr:.3f} | {prec} | {cap} |"
        )

    lines.append("")
    report_text = "\n".join(lines)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report_text)
        logger.info("Evaluation report saved to %s", output_path)

    return report_text
