"""FPL Service — Core business logic facade, data synchronization, ML prediction, and caching."""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from fpl_analyst.config import get_settings
from fpl_analyst.utils.helpers import _parse_gw_deadline, resolve_current_gameweek
from fpl_analyst.infrastructure.database import init_db, load_dataframe, save_dataframe
from fpl_analyst.storage.caching import FileCache
from fpl_analyst.ingestion.fpl_client import FPLClient
from fpl_analyst.ingestion.understat_client import UnderstatClient
from fpl_analyst.ml.base import BasePredictor
from fpl_analyst.ml.baseline import BaselinePredictor
from fpl_analyst.ml.tree_models import LightGBMPredictor, RandomForestPredictor, XGBoostPredictor
from fpl_analyst.ml.trainer import ModelTrainer
from fpl_analyst.ml.features import FEATURE_COLUMNS, TARGET_COLUMN, build_features, build_training_dataset
from fpl_analyst.optimization.multi_gw_planner import MultiGWTransferPlanner
from fpl_analyst.optimization.squad import optimize_squad, recommend_transfers
from fpl_analyst.optimization.lineup import optimize_squad_lineup
from fpl_analyst.optimization.transfers import (
    backtest_transfer_strategies,
    compute_multi_gw_projection,
    diagnose_squad_problems,
    find_dual_transfer_combos,
    find_replacement_candidates,
    get_market_transfer_targets,
    simulate_transfer_combination,
)
from fpl_analyst.analysis.recommendations import format_recommendation_report, generate_recommendations
from fpl_analyst.analysis.captaincy import CaptaincyEngine, backtest_captaincy_strategies

# Specialized Domain Sub-Services
from fpl_analyst.services.model_registry_service import ModelRegistryService
from fpl_analyst.services.squad_service import SquadService
from fpl_analyst.services.captaincy_service import CaptaincyService
from fpl_analyst.services.transfer_service import TransferService
from fpl_analyst.services.goal_distribution_service import GoalDistributionService
from fpl_analyst.services.overview_service import OverviewService

logger = logging.getLogger(__name__)


class FPLService:
    """Unified Facade encapsulating API data access, database caching, ML inference, and analytical services."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.cache = FileCache(cache_dir=self.settings.CACHE_DIR, ttl_seconds=self.settings.CACHE_TTL_SECONDS)
        self.fpl_client = FPLClient(base_url=self.settings.FPL_BASE_URL, cache=self.cache)
        self.understat_client = UnderstatClient(cache=self.cache)

        # In-memory datasets
        self.players_df: Optional[pd.DataFrame] = None
        self.teams_df: Optional[pd.DataFrame] = None
        self.gameweeks_df: Optional[pd.DataFrame] = None
        self.fixtures_df: Optional[pd.DataFrame] = None
        self.history_dict: Dict[int, pd.DataFrame] = {}
        self._checked_history_gw: Dict[int, int] = {}
        self.understat_df: Optional[pd.DataFrame] = None
        self.active_model: Optional[BasePredictor] = None
        self.active_model_name: str = "None"
        self.active_model_error: Optional[str] = None

        # Performance, feature & analytical calculation caches
        self._predictions_cache: Dict[str, pd.DataFrame] = {}
        self._features_cache: Dict[int, pd.DataFrame] = {}
        self._manager_team_cache: Dict[Any, dict] = {}
        self._fdr_cache: Dict[Tuple[int, int], dict] = {}
        self._overview_cache: Dict[str, dict] = {}
        self._captain_cache: Dict[Tuple[int, int, str], dict] = {}
        self._differential_cache: Dict[Tuple[int, float, int, str], List[dict]] = {}
        self._injuries_cache: Optional[Dict[int, dict]] = None
        self._goal_dist_cache: Dict[Tuple[Optional[str], str, str], dict] = {}
        self._goal_radar_cache: Dict[str, dict] = {}
        self._cache_stats = {"hits": 0, "misses": 0}

        # Sub-service delegates
        self._model_registry_service = ModelRegistryService(settings=self.settings)
        self._squad_service = SquadService()
        self._captaincy_service = CaptaincyService()
        self._transfer_service = TransferService()
        self._goal_distribution_service = GoalDistributionService()
        self._overview_service = OverviewService()

        # Ensure database tables exist
        try:
            init_db()
        except Exception as e:
            logger.debug("Database init check: %s", e)

        # Try to load existing model from disk
        self._load_saved_model()

    # ----------------------------------------------------------------------- #
    # Cache Telemetry & Invalidation
    # ----------------------------------------------------------------------- #

    def _record_cache_hit(self, cache_name: str, key: Any) -> None:
        """Record and log an internal service-level cache hit."""
        self._cache_stats["hits"] += 1
        logger.info("[CACHE HIT - Service] %s: %s", cache_name, key)

    def _record_cache_miss(self, cache_name: str, key: Any) -> None:
        """Record and log an internal service-level cache miss."""
        self._cache_stats["misses"] += 1
        logger.info("[CACHE MISS - Service] %s: %s", cache_name, key)

    def get_cache_stats(self) -> Dict[str, Any]:
        """Return operational cache hit/miss statistics and cache size metrics."""
        hits = self._cache_stats["hits"]
        misses = self._cache_stats["misses"]
        total = hits + misses
        ratio = round((hits / total) * 100, 1) if total > 0 else 0.0
        return {
            "hits": hits,
            "misses": misses,
            "total_requests": total,
            "hit_ratio_pct": ratio,
            "sizes": {
                "predictions": len(self._predictions_cache),
                "features": len(self._features_cache),
                "overview": len(self._overview_cache),
                "manager_team": len(self._manager_team_cache),
                "captain": len(self._captain_cache),
                "differentials": len(self._differential_cache),
                "fdr": len(self._fdr_cache),
                "goal_distribution": len(self._goal_dist_cache),
                "goal_radar": len(self._goal_radar_cache),
                "injuries_cached": bool(self._injuries_cache),
            },
        }

    def clear_all_prediction_caches(self) -> None:
        """Invalidate all prediction, gameweek overview, and manager team caches."""
        self._predictions_cache.clear()
        self._features_cache.clear()
        self._overview_cache.clear()
        self._manager_team_cache.clear()
        self._captain_cache.clear()
        self._differential_cache.clear()
        self._injuries_cache = None
        self._goal_dist_cache.clear()
        self._goal_radar_cache.clear()
        logger.info("Flushed all predictions, overview, and analytical caches.")

    # ----------------------------------------------------------------------- #
    # Production Model Lifecycle & Persistence
    # ----------------------------------------------------------------------- #

    def _load_saved_model(self) -> None:
        """Attempt to restore the persisted best model and production metadata from disk."""
        model_path = os.path.join(self.settings.MODEL_DIR, "best_model.joblib")
        self.active_model_error = None
        if os.path.exists(model_path):
            try:
                self.active_model = BasePredictor.load(model_path)
                self.active_model_name = type(self.active_model).__name__
                logger.info("Loaded persisted model from %s (%s)", model_path, self.active_model_name)
            except Exception as e:
                self.active_model = None
                self.active_model_name = "None"
                self.active_model_error = f"Failed to load production model from {model_path}: {e}"
                logger.error(self.active_model_error)
        else:
            self.active_model = None
            self.active_model_name = "None"
            self.active_model_error = f"No production model found at {model_path}"

    def get_active_model_display_name(self) -> str:
        """Return standardized human-readable name of active model (e.g. 'XGBoost')."""
        return self._model_registry_service.get_active_model_display_name(self)

    def get_active_model_info(self) -> Dict[str, Any]:
        """Return detailed info about the currently active production model."""
        return self._model_registry_service.get_active_model_info(self)

    def activate_experiment_model(self, experiment_id: str, registry: Optional[Any] = None) -> bool:
        """Promote an experiment to the active production model and clear all dependent caches."""
        return self._model_registry_service.activate_experiment_model(self, experiment_id, registry=registry)

    def set_active_production_model(
        self,
        experiment_id: Optional[str] = None,
        model_type: Optional[str] = None,
        registry: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Promote an experiment or architecture type to active production and clear all caches."""
        return self._model_registry_service.set_active_production_model(self, experiment_id, model_type, registry=registry)

    # ----------------------------------------------------------------------- #
    # Data Ingestion & Persistence
    # ----------------------------------------------------------------------- #

    def load_data(self, force_refresh: bool = False) -> None:
        """Ensure all primary tables are populated, checking database first to avoid rate limits."""
        if force_refresh:
            self.clear_all_prediction_caches()

        if not force_refresh and self.players_df is not None:
            return

        if not force_refresh:
            db_players = load_dataframe("players")
            db_teams = load_dataframe("teams")
            db_fixtures = load_dataframe("fixtures")
            db_gameweeks = load_dataframe("gameweeks")

            if db_players is not None and db_teams is not None and db_fixtures is not None:
                logger.info("Loaded FPL tables from local database cache (no API call needed).")
                self.players_df = db_players
                self.teams_df = db_teams
                self.fixtures_df = db_fixtures
                self.gameweeks_df = db_gameweeks if db_gameweeks is not None else self.fpl_client.get_gameweeks()
                if self.gameweeks_df is not None and not self.gameweeks_df.empty and "is_next" in self.gameweeks_df.columns:
                    next_rows = self.gameweeks_df[self.gameweeks_df["is_next"] == True]
                    if not next_rows.empty:
                        next_dl = _parse_gw_deadline(next_rows.iloc[0].get("deadline_time"))
                        if next_dl is not None and next_dl <= datetime.now(timezone.utc):
                            try:
                                fresh_gws = self.fpl_client.get_gameweeks()
                                if fresh_gws is not None and not fresh_gws.empty:
                                    self.gameweeks_df = fresh_gws
                                    save_dataframe(self.gameweeks_df, "gameweeks")
                            except Exception as e:
                                logger.debug("Could not refresh stale gameweeks from API: %s", e)
                self.understat_df = pd.DataFrame(columns=["id", "xG", "xA", "npxG", "shots", "key_passes", "time"])

                if not self.history_dict:
                    db_hist = load_dataframe("player_history")
                    if db_hist is not None and not db_hist.empty:
                        for pid, pgroup in db_hist.groupby("player_id"):
                            self.history_dict[int(pid)] = pgroup.copy()
                        logger.info("Loaded history for %d players from DB cache.", len(self.history_dict))
                return

        logger.info("Loading / refreshing FPL datasets from FPL API...")
        self.players_df = self.fpl_client.get_players()
        self.teams_df = self.fpl_client.get_teams()
        self.gameweeks_df = self.fpl_client.get_gameweeks()
        self.fixtures_df = self.fpl_client.get_fixtures()

        try:
            understat_raw = self.understat_client.get_league_players(league="EPL")
            self.understat_df = self.understat_client.match_understat_to_fpl(understat_raw, self.players_df)
        except Exception as e:
            logger.warning("Understat loading failed (will proceed with defaults): %s", e)
            self.understat_df = pd.DataFrame(columns=["id", "xG", "xA", "npxG", "shots", "key_passes", "time"])

        try:
            save_dataframe(self.players_df, "players")
            save_dataframe(self.teams_df, "teams")
            save_dataframe(self.fixtures_df, "fixtures")
            save_dataframe(self.gameweeks_df, "gameweeks")
        except Exception as exc:
            logger.warning("Could not persist DataFrames to database: %s", exc)

    def get_player_history(self, player_id: int) -> pd.DataFrame:
        """Get match history for a single player, caching in-memory and in DB."""
        if player_id in self.history_dict:
            return self.history_dict[player_id]

        hist_df = self.fpl_client.get_player_history(player_id)
        if not hist_df.empty:
            hist_df["player_id"] = player_id
            self.history_dict[player_id] = hist_df
            self.save_player_histories_to_db([hist_df])
        return hist_df

    def save_player_histories_to_db(self, history_dfs: List[pd.DataFrame]) -> None:
        """Batch append player match histories into SQLite table."""
        if not history_dfs:
            return
        try:
            combined = pd.concat(history_dfs, ignore_index=True)
            existing_db = load_dataframe("player_history")
            if existing_db is not None and not existing_db.empty:
                subset_cols = ["player_id", "fixture", "round"] if "fixture" in combined.columns and "fixture" in existing_db.columns else (
                    ["player_id", "round"] if "round" in combined.columns and "round" in existing_db.columns else None
                )
                full_hist = pd.concat([existing_db, combined], ignore_index=True).drop_duplicates(
                    subset=subset_cols,
                    keep="last",
                )
            else:
                full_hist = combined
            save_dataframe(full_hist, "player_history")
        except Exception as e:
            logger.debug("History DB save skipped: %s", e)

    def get_histories_for_players(self, player_ids: List[int]) -> None:
        """Fetch match histories for multiple players concurrently, refreshing stale histories."""
        max_completed_gw = 0
        if self.gameweeks_df is not None and not self.gameweeks_df.empty and "finished" in self.gameweeks_df.columns:
            finished_gws = self.gameweeks_df[self.gameweeks_df["finished"] == True]
            if not finished_gws.empty:
                max_completed_gw = int(finished_gws["id"].max())

        to_fetch = []
        for pid in player_ids:
            hist = self.history_dict.get(pid)
            if hist is None or hist.empty:
                to_fetch.append(pid)
            elif max_completed_gw > 0 and "round" in hist.columns:
                hist_max = int(hist["round"].max()) if hist["round"].notna().any() else 0
                if hist_max < max_completed_gw and self._checked_history_gw.get(pid, 0) < max_completed_gw:
                    to_fetch.append(pid)

        if not to_fetch:
            return

        logger.info("Fetching/refreshing histories for %d players (target max GW%d)...", len(to_fetch), max_completed_gw)
        fetched = self.fpl_client.get_all_player_histories(to_fetch)
        valid_dfs = []
        for pid in to_fetch:
            self._checked_history_gw[pid] = max_completed_gw
            df = fetched.get(pid)
            if df is not None and not df.empty:
                df["player_id"] = pid
                self.history_dict[pid] = df
                valid_dfs.append(df)

        if valid_dfs:
            self.save_player_histories_to_db(valid_dfs)

    # ----------------------------------------------------------------------- #
    # Gameweek Detection & Prediction Computation
    # ----------------------------------------------------------------------- #

    def determine_target_gameweek(self) -> int:
        """Automatically resolve the current/upcoming gameweek from FPL events and deadlines."""
        self.load_data()
        return resolve_current_gameweek(self.gameweeks_df)

    def compute_predictions(self, gameweek: int) -> pd.DataFrame:
        """Generate predicted points for every player for the specified gameweek with model-aware caching."""
        cache_key = f"{gameweek}_{self.active_model_name}"
        if cache_key in self._predictions_cache:
            self._record_cache_hit("predictions", cache_key)
            cached_df = self._predictions_cache[cache_key].copy()
            cached_df.attrs["is_cached"] = True
            return cached_df

        self._record_cache_miss("predictions", cache_key)
        self.load_data()

        if gameweek in self._features_cache:
            self._record_cache_hit("features", gameweek)
            features_df = self._features_cache[gameweek]
        else:
            self._record_cache_miss("features", gameweek)
            top_pids = self.players_df.sort_values("total_points", ascending=False)["id"].head(200).tolist()
            self.get_histories_for_players(top_pids)

            features_df = build_features(
                players_df=self.players_df,
                history_dict=self.history_dict,
                fixtures_df=self.fixtures_df,
                teams_df=self.teams_df,
                understat_df=self.understat_df,
                target_gameweek=gameweek,
            )
            self._features_cache[gameweek] = features_df

        actual_model_name = self.active_model_name
        actual_model_arch = self.get_active_model_display_name()
        fallback_warning = None

        if self.active_model is not None:
            try:
                preds = self.active_model.predict(features_df[FEATURE_COLUMNS])
            except Exception as e:
                fallback_warning = f"Selected production model '{self.active_model_name}' failed during prediction: {e}"
                logger.error(fallback_warning)
                base = BaselinePredictor()
                base.fit(features_df[FEATURE_COLUMNS], features_df["form_3gw"])
                preds = base.predict(features_df[FEATURE_COLUMNS])
                actual_model_name = "BaselinePredictor"
                actual_model_arch = "Baseline (Emergency Fallback)"
        else:
            fallback_warning = f"No active production model loaded ({self.active_model_error or 'checkpoint missing'}). Using Baseline heuristic."
            logger.warning(fallback_warning)
            base = BaselinePredictor()
            base.fit(features_df[FEATURE_COLUMNS], features_df["form_3gw"])
            preds = base.predict(features_df[FEATURE_COLUMNS])
            actual_model_name = "BaselinePredictor"
            actual_model_arch = "Baseline (Default)"

        # Scale expected points by pre-deadline availability probability: E[Pts] = P(play) * E[Pts | play]
        if "availability" in features_df.columns:
            avail_probs = np.clip(features_df["availability"].fillna(1.0).values, 0.0, 1.0)
            preds = np.asarray(preds, dtype=float) * avail_probs

        predictions_df = features_df.copy()
        predictions_df["predicted_points"] = np.round(preds, 2)
        predictions_df["model_used"] = actual_model_arch
        predictions_df.attrs["model_used"] = actual_model_arch
        predictions_df.attrs["model_name"] = actual_model_name
        predictions_df.attrs["fallback_warning"] = fallback_warning
        predictions_df.attrs["is_cached"] = False

        self._predictions_cache[cache_key] = predictions_df
        return predictions_df

    # ----------------------------------------------------------------------- #
    # Overview & FDR Delegations
    # ----------------------------------------------------------------------- #

    def get_gameweek_overview(self, gameweek: int) -> dict:
        """Top-level gameweek summary with countdown, fixture details, and active model info."""
        return self._overview_service.get_gameweek_overview(self, gameweek)

    def get_fdr_matrix(self, start_gw: Optional[int] = None, count: int = 5) -> dict:
        """Fixture Difficulty Rating (FDR) run across the next N gameweeks for all 20 clubs."""
        return self._overview_service.get_fdr_matrix(self, start_gw=start_gw, count=count)

    # ----------------------------------------------------------------------- #
    # Squad & Manager Analytics Delegations
    # ----------------------------------------------------------------------- #

    def get_manager_team_data(self, manager_id: int, gameweek: Optional[int] = None) -> dict:
        """Fetch and evaluate a real FPL manager squad for the upcoming gameweek."""
        return self._squad_service.get_manager_team_data(self, manager_id, gameweek=gameweek)

    # ----------------------------------------------------------------------- #
    # Captaincy, Differentials & Injuries Delegations
    # ----------------------------------------------------------------------- #

    def get_injury_alerts(self, gameweek: Optional[int] = None) -> dict:
        """Identify players with physical injury, suspension, or playing-time doubt."""
        return self._captaincy_service.get_injury_alerts(self, gameweek=gameweek)

    def get_captain_recommendations(self, gameweek: int, n: int = 10) -> dict:
        """Top captain picks with Monte Carlo simulation outcomes, distinct recommendations, and tactical rationale."""
        return self._captaincy_service.get_captain_recommendations(self, gameweek, n=n)

    def backtest_captain_strategies(self, min_gw: int = 1, max_gw: Optional[int] = None) -> dict:
        """Evaluate historical performance of Model xP captain selection vs Form and Ownership baselines."""
        return self._captaincy_service.backtest_captain_strategies(self, min_gw=min_gw, max_gw=max_gw)

    def get_differential_picks(self, gameweek: int, max_ownership: float = 12.0, limit: int = 10) -> List[dict]:
        """High-upside differential targets with low ownership."""
        return self._captaincy_service.get_differential_picks(self, gameweek, max_ownership=max_ownership, limit=limit)

    # ----------------------------------------------------------------------- #
    # Transfer Intelligence & Planning Delegations
    # ----------------------------------------------------------------------- #

    def get_transfer_market_targets(self, gameweek: int, limit: int = 10) -> dict:
        """Global Market Transfer Radar: Top Transfer-In targets, position leaders, enablers, and sell-offs."""
        return self._transfer_service.get_transfer_market_targets(self, gameweek, limit=limit)

    def find_dual_transfer_combos(
        self,
        current_squad: List[Dict[str, Any]],
        bank: float = 0.0,
        free_transfers: int = 1,
        gameweek: Optional[int] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Identify optimal 2-player transfer moves (Upgrade + Enabler pairs)."""
        return self._transfer_service.find_dual_transfer_combos(
            self, current_squad=current_squad, bank=bank, free_transfers=free_transfers, gameweek=gameweek, limit=limit
        )

    def backtest_transfer_strategies(self, min_gw: int = 1, max_gw: Optional[int] = None) -> dict:
        """Evaluate historical performance of Model xP transfer recommendations vs Form and Hold strategies."""
        return self._transfer_service.backtest_transfer_strategies(self, min_gw=min_gw, max_gw=max_gw)

    def plan_multi_gameweek_transfers(
        self,
        current_squad: List[Dict[str, Any]],
        bank: float = 0.0,
        free_transfers: int = 1,
        start_gw: Optional[int] = None,
        horizon: int = 5,
        beam_width: int = 6,
    ) -> Dict[str, Any]:
        """Generate multi-period transfer plans across 5 or 10 gameweeks."""
        return self._transfer_service.plan_multi_gameweek_transfers(
            self,
            current_squad=current_squad,
            bank=bank,
            free_transfers=free_transfers,
            start_gw=start_gw,
            horizon=horizon,
            beam_width=beam_width,
        )

    # ----------------------------------------------------------------------- #
    # Goal Distribution Delegations
    # ----------------------------------------------------------------------- #

    def get_goal_distribution(
        self,
        team_name: Optional[str] = None,
        venue: str = "all",
        season: str = "2024",
    ) -> Dict[str, Any]:
        """Analyze pitch zone goal distribution (scored & conceded) for a team or league-wide."""
        return self._goal_distribution_service.get_goal_distribution(self, team_name=team_name, venue=venue, season=season)

    def get_goal_distribution_radar(self, season: str = "2024") -> Dict[str, Any]:
        """Return league-wide team targeting radar based on pitch zone vulnerabilities."""
        return self._goal_distribution_service.get_goal_distribution_radar(self, season=season)

    # ----------------------------------------------------------------------- #
    # Model Lab Experiment Delegations
    # ----------------------------------------------------------------------- #

    def get_completed_gameweek_ids(self) -> List[int]:
        """Return list of finished historical gameweek numbers in ascending order."""
        return self._model_registry_service.get_completed_gameweek_ids(self)

    def get_data_version(self) -> str:
        """Compute deterministic fingerprint of current FPL data state."""
        return self._model_registry_service.get_data_version(self)

    def get_training_dataset(
        self,
        min_gw: int,
        max_gw: int,
        top_players_count: int = 120,
    ) -> pd.DataFrame:
        """Fetch or build training dataset across completed gameweeks using intelligent data caching."""
        return self._model_registry_service.get_training_dataset(
            self, min_gw=min_gw, max_gw=max_gw, top_players_count=top_players_count
        )

    def train_experiment(
        self,
        model_type: str = "lightgbm",
        min_gw: int = 1,
        max_gw: Optional[int] = None,
        hyperparameters: Optional[Dict[str, Any]] = None,
        features: Optional[List[str]] = None,
        force_retrain: bool = False,
        run_name: Optional[str] = None,
    ) -> Tuple[Any, Dict[str, Any], bool]:
        """Train or load cached experiment model with validation on completed historical gameweeks."""
        return self._model_registry_service.train_experiment(
            self,
            model_type=model_type,
            min_gw=min_gw,
            max_gw=max_gw,
            hyperparameters=hyperparameters,
            features=features,
            force_retrain=force_retrain,
            run_name=run_name,
        )

    def list_experiments(self, limit: int = 100) -> List[Dict[str, Any]]:
        """List registered experiments."""
        return self._model_registry_service.list_experiments(limit=limit)

    def get_experiment_detail(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        """Get complete experiment details."""
        return self._model_registry_service.get_experiment_detail(experiment_id)

    def compare_experiments(self, experiment_ids: List[str]) -> Dict[str, Any]:
        """Compare multiple experiments."""
        return self._model_registry_service.compare_experiments(experiment_ids)

    def delete_experiment(self, experiment_id: str) -> bool:
        """Delete an experiment."""
        return self._model_registry_service.delete_experiment(experiment_id)


# Default singleton instance
fpl_service = FPLService()
