"""Prediction endpoints and active model status/selection."""

from __future__ import annotations

import os
import logging
from typing import Optional
import numpy as np
from fastapi import APIRouter, HTTPException

from fpl_analyst.services.fpl_service import fpl_service as service
from fpl_analyst.ml.features import FEATURE_COLUMNS
from fpl_analyst.api.schemas import SelectProductionModelRequest

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/predictions/{gameweek}")
async def get_predictions(
    gameweek: int,
    position: Optional[str] = None,
    min_points: float = 0.0,
    limit: int = 50,
):
    """Get predicted points for each player in a specific gameweek."""
    try:
        preds_df = service.compute_predictions(gameweek)
        if position:
            preds_df = preds_df[preds_df["position"].str.upper() == position.upper()]

        preds_df = preds_df[preds_df["predicted_points"] >= min_points]
        preds_df = preds_df.sort_values("predicted_points", ascending=False).head(limit)

        cols_to_return = [
            "player_id", "web_name", "position", "team", "price",
            "predicted_points", "form_3gw", "fixture_difficulty_next_1",
            "availability", "ownership_pct", "value_score", "is_home_next"
        ]
        present_cols = [c for c in cols_to_return if c in preds_df.columns]
        data = preds_df[present_cols].replace({np.nan: None}).to_dict(orient="records")
        model_info = service.get_active_model_info()
        actual_arch = preds_df.attrs.get("model_used") if hasattr(preds_df, "attrs") else model_info["model_architecture"]
        actual_name = preds_df.attrs.get("model_name") if hasattr(preds_df, "attrs") else model_info["model_name"]
        return {
            "gameweek": gameweek,
            "count": len(data),
            "model_architecture": actual_arch or model_info["model_architecture"],
            "model_name": actual_name or model_info["model_name"],
            "model_version": model_info.get("version", "production"),
            "predictions": data,
        }
    except Exception as e:
        logger.error("Prediction error for GW%d: %s", gameweek, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/predictions/{gameweek}/top")
async def get_top_predictions(gameweek: int, n: int = 10):
    """Get top N predicted players overall."""
    try:
        preds_df = service.compute_predictions(gameweek)
        top_df = preds_df.sort_values("predicted_points", ascending=False).head(n)
        cols = ["player_id", "web_name", "position", "team", "price", "predicted_points", "form_3gw"]
        present_cols = [c for c in cols if c in top_df.columns]
        model_info = service.get_active_model_info()
        actual_arch = preds_df.attrs.get("model_used") if hasattr(preds_df, "attrs") else model_info["model_architecture"]
        return {
            "gameweek": gameweek,
            "model_architecture": actual_arch or model_info["model_architecture"],
            "model_name": model_info["model_name"],
            "top_players": top_df[present_cols].to_dict(orient="records"),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/features")
async def get_model_features():
    """Return all available feature columns organized by category and default selected features."""
    feature_groups = {
        "Recent Form & Points": [
            "form_3gw", "form_5gw", "form_10gw", "avg_points_3", "avg_points_5", "avg_points_10",
            "home_avg_points", "away_avg_points"
        ],
        "Playing Time & Minutes": [
            "avg_minutes_3", "avg_minutes_5", "minutes_pct", "availability"
        ],
        "Attacking & Underlying Stats": [
            "avg_goals_3", "avg_assists_3", "xG_per90", "xA_per90", "npxG_per90",
            "avg_ict_3", "avg_threat_3", "avg_creativity_3"
        ],
        "Defensive & Bonus Stats": [
            "avg_cs_3", "avg_bonus_3", "avg_bps_3", "avg_influence_3"
        ],
        "Fixture & Team Strengths": [
            "is_home_next", "fixture_difficulty_next_1", "fixture_difficulty_avg_next_3",
            "fixture_difficulty_avg_next_5", "team_strength_attack", "team_strength_defence",
            "opp_strength_defence", "opp_strength_attack"
        ],
        "Market & Player Profile": [
            "ownership_pct", "transfers_balance_pct", "value_score", "position_encoded", "price"
        ],
    }
    return {
        "all_features": FEATURE_COLUMNS,
        "feature_groups": feature_groups,
        "default_features": FEATURE_COLUMNS,
    }


@router.get("/model/status")
async def model_status():
    """Inspect active model, architecture, version, and available trained checkpoints."""
    model_dir = service.settings.MODEL_DIR
    checkpoints = [f for f in os.listdir(model_dir) if f.endswith(".joblib")] if os.path.exists(model_dir) else []
    experiments = service.list_experiments(limit=5)
    model_info = service.get_active_model_info()
    return {
        "active_model_name": service.active_model_name,
        "active_model_architecture": model_info["model_architecture"],
        "active_model_version": model_info["version"],
        "is_model_loaded": service.active_model is not None,
        "model_error": service.active_model_error,
        "model_dir": model_dir,
        "saved_checkpoints": checkpoints,
        "recent_experiments": experiments,
        "production_metadata": model_info,
    }


@router.post("/model/production/select")
async def select_production_model_endpoint(req: SelectProductionModelRequest):
    """Switch active production model by experiment ID or model architecture type."""
    try:
        res = service.set_active_production_model(
            experiment_id=req.experiment_id,
            model_type=req.model_type,
        )
        return {
            "status": "success",
            "message": f"Production model successfully set to {res['model_architecture']} ({res['version']})",
            "active_model_info": res,
        }
    except Exception as e:
        logger.error("Error selecting production model: %s", e)
        raise HTTPException(status_code=400, detail=str(e))
