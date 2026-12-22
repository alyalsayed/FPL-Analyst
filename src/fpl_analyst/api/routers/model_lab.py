"""Model Lab experimentation, training, backtesting, and registry endpoints."""

from __future__ import annotations

import logging
from fastapi import APIRouter, HTTPException, Query

from fpl_analyst.services.fpl_service import fpl_service as service
from fpl_analyst.ml.features import FEATURE_COLUMNS
from fpl_analyst.api.schemas import TrainModelRequest, MatchExperimentRequest

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/model/gameweeks/completed")
async def get_completed_gameweeks():
    """Return all finished historical gameweeks available for model training and backtesting."""
    try:
        completed = service.get_completed_gameweek_ids()
        return {
            "completed_gameweeks": completed,
            "min_completed_gw": min(completed) if completed else 1,
            "max_completed_gw": max(completed) if completed else 1,
            "total_completed": len(completed),
        }
    except Exception as e:
        logger.error("Error retrieving completed gameweeks: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/model/experiments/match")
async def match_experiment_endpoint(req: MatchExperimentRequest):
    """Check if an experiment with identical configuration has already been trained and cached."""
    try:
        from fpl_analyst.ml.experiment import experiment_registry
        from fpl_analyst.ml.trainer import resolve_model_class

        completed = service.get_completed_gameweek_ids()
        max_completed = max(completed) if completed else 1
        target_max_gw = req.max_gw if req.max_gw is not None else max_completed

        model_cls, default_params = resolve_model_class(req.model_type)
        merged_params = {**default_params, **(req.hyperparameters or {})}
        feats = req.features or FEATURE_COLUMNS

        config_hash = experiment_registry.compute_config_hash(
            model_type=model_cls.__name__,
            hyperparameters=merged_params,
            features=feats,
            min_gw=req.min_gw,
            max_gw=target_max_gw,
            data_version=service.get_data_version(),
        )

        cached_meta = experiment_registry.find_cached_experiment(config_hash)
        if cached_meta:
            return {
                "is_cached": True,
                "config_hash": config_hash,
                "cached_experiment": cached_meta.to_dict(),
            }
        return {
            "is_cached": False,
            "config_hash": config_hash,
            "cached_experiment": None,
        }
    except Exception as e:
        logger.error("Error matching experiment: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/model/train")
async def train_model_endpoint(req: TrainModelRequest):
    """Train or load cached machine learning model on historical gameweek data with intelligent caching."""
    try:
        completed = service.get_completed_gameweek_ids()
        max_completed = max(completed) if completed else 1

        target_max_gw = req.max_gw if req.max_gw is not None else max_completed
        if target_max_gw > max_completed:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Selected Gameweek {target_max_gw} includes uncompleted/future gameweeks. "
                    f"Backtesting and training can only be performed on completed historical gameweeks "
                    f"(GW1 to GW{max_completed})."
                ),
            )
        if req.min_gw < 1:
            raise HTTPException(status_code=400, detail="min_gw must be at least 1.")
        if req.min_gw > target_max_gw:
            raise HTTPException(
                status_code=400,
                detail=f"min_gw ({req.min_gw}) cannot be greater than max_gw ({target_max_gw}).",
            )

        model, metadata, is_cached = service.train_experiment(
            model_type=req.model_type,
            min_gw=req.min_gw,
            max_gw=target_max_gw,
            hyperparameters=req.hyperparameters,
            features=req.features,
            force_retrain=req.force_retrain,
            run_name=req.run_name,
        )

        msg = (
            f"⚡ Loaded existing experiment from intelligent cache ({metadata.get('version')})"
            if is_cached
            else f"🚀 Successfully trained and saved {metadata.get('model_type')} ({metadata.get('version')})"
        )

        return {
            "status": "success",
            "cached": is_cached,
            "message": msg,
            "experiment": metadata,
            "metrics": metadata.get("metrics", {}),
            "feature_importance": metadata.get("feature_importance", {}),
            "predictions_sample": metadata.get("predictions_sample", []),
        }
    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error("Training failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Training error: {str(e)}")


@router.get("/model/experiments")
async def list_experiments_endpoint(limit: int = 50):
    """List all registered experiments with high-level evaluation metrics."""
    try:
        exps = service.list_experiments(limit=limit)
        return {"total": len(exps), "experiments": exps}
    except Exception as e:
        logger.error("Error listing experiments: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/experiments/compare")
async def compare_experiments_endpoint(ids: str = Query(..., description="Comma-separated experiment IDs")):
    """Compare multiple experiments side-by-side."""
    try:
        exp_ids = [i.strip() for i in ids.split(",") if i.strip()]
        if not exp_ids:
            raise HTTPException(status_code=400, detail="No experiment IDs provided.")
        comparison = service.compare_experiments(exp_ids)
        return comparison
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error comparing experiments: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/model/experiments/{experiment_id}")
async def get_experiment_detail_endpoint(experiment_id: str):
    """Retrieve full metadata, fold metrics, and prediction samples for an experiment."""
    try:
        detail = service.get_experiment_detail(experiment_id)
        if not detail:
            raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
        return detail
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error fetching experiment %s: %s", experiment_id, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/model/experiments/{experiment_id}/activate")
async def activate_experiment_endpoint(experiment_id: str):
    """Promote an experiment's model checkpoint to the active production model."""
    try:
        success = service.activate_experiment_model(experiment_id)
        if not success:
            raise HTTPException(status_code=404, detail=f"Could not activate experiment '{experiment_id}'.")
        return {
            "status": "success",
            "message": f"Experiment '{experiment_id}' promoted to active production model.",
            "active_model_name": service.active_model_name,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error activating experiment %s: %s", experiment_id, e)
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/model/experiments/{experiment_id}")
async def delete_experiment_endpoint(experiment_id: str):
    """Delete an experiment and its artifacts."""
    try:
        success = service.delete_experiment(experiment_id)
        if not success:
            raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")
        return {"status": "success", "message": f"Experiment '{experiment_id}' deleted."}
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Error deleting experiment %s: %s", experiment_id, e)
        raise HTTPException(status_code=500, detail=str(e))
