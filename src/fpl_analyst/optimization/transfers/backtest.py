"""Historical backtest evaluation for transfer strategies."""

from __future__ import annotations

import logging
from typing import Any, Dict, List
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def backtest_transfer_strategies(
    historical_gws: List[int],
    history_dict: Dict[int, pd.DataFrame],
    players_df: pd.DataFrame,
    features_per_gw: Dict[int, pd.DataFrame],
) -> Dict[str, Any]:
    """Evaluate performance of Model xP transfer recommendations vs Form vs Hold over past gameweeks.

    Strategies compared:
    - Model xP Transfer: Selects transfer with highest 1-GW expected points gain
    - Form Transfer: Selects transfer based purely on 3-GW rolling form
    - Hold Strategy: Rolls transfer / makes no changes
    """
    results: List[Dict[str, Any]] = []

    model_points = []
    form_points = []
    hold_points = []

    for gw in historical_gws:
        feat_df = features_per_gw.get(gw)
        if feat_df is None or feat_df.empty:
            continue

        actual_pts_map: Dict[int, float] = {}
        for pid, hist in history_dict.items():
            if hist is not None and not hist.empty:
                col = "round" if "round" in hist.columns else "gameweek"
                if col in hist.columns:
                    gw_row = hist[hist[col] == gw]
                    if not gw_row.empty:
                        actual_pts_map[int(pid)] = float(gw_row["total_points"].iloc[0])

        if not actual_pts_map:
            continue

        top_model_in = feat_df.sort_values("predicted_points", ascending=False).iloc[0]
        model_in_pid = int(top_model_in["player_id"])
        model_in_pts = actual_pts_map.get(model_in_pid, 0.0)

        top_form_in = feat_df.sort_values("form_3gw", ascending=False).iloc[0]
        form_in_pid = int(top_form_in["player_id"])
        form_in_pts = actual_pts_map.get(form_in_pid, 0.0)

        avail_pids = [int(p) for p in feat_df["player_id"].tolist() if int(p) in actual_pts_map]
        avg_baseline = float(np.mean([actual_pts_map[p] for p in avail_pids])) if avail_pids else 4.0

        model_points.append(model_in_pts)
        form_points.append(form_in_pts)
        hold_points.append(avg_baseline)

        results.append({
            "gameweek": gw,
            "model_transfer_in": str(top_model_in.get("web_name", f"P{model_in_pid}")),
            "model_points": model_in_pts,
            "form_transfer_in": str(top_form_in.get("web_name", f"P{form_in_pid}")),
            "form_points": form_in_pts,
            "baseline_hold_points": round(avg_baseline, 1),
            "model_net_gain": round(model_in_pts - avg_baseline, 1),
        })

    def _stats(pts: List[float]) -> Dict[str, float]:
        if not pts:
            return {"total_points": 0.0, "avg_points": 0.0}
        arr = np.array(pts)
        return {
            "total_points": round(float(np.sum(arr)), 1),
            "avg_points": round(float(np.mean(arr)), 2),
        }

    model_st = _stats(model_points)
    form_st = _stats(form_points)
    hold_st = _stats(hold_points)

    win_count = sum(1 for m, h in zip(model_points, hold_points) if m > h)
    win_rate = round((win_count / max(1, len(results))) * 100.0, 1)

    return {
        "gameweeks_evaluated": len(results),
        "history": results,
        "model_strategy": model_st,
        "form_strategy": form_st,
        "hold_strategy": hold_st,
        "model_net_advantage_pts": round(model_st["total_points"] - hold_st["total_points"], 1),
        "model_win_rate_pct": win_rate,
    }
