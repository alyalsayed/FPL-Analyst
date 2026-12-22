"""Service for transfer targets, combinations, multi-GW planning, and historical backtests."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import pandas as pd

from fpl_analyst.optimization.transfers import (
    get_market_transfer_targets,
    find_dual_transfer_combos,
    backtest_transfer_strategies,
)
from fpl_analyst.optimization.multi_gw_planner import MultiGWTransferPlanner

logger = logging.getLogger(__name__)


class TransferService:
    """Coordinates market radar, combinatorial pair transfers, multi-horizon planning, and backtests."""

    def get_transfer_market_targets(self, service: Any, gameweek: int, limit: int = 10) -> dict:
        """Global Market Transfer Radar: Top Transfer-In targets, position leaders, enablers, and sell-offs."""
        service.load_data()
        preds_df = service.compute_predictions(gameweek)
        return get_market_transfer_targets(
            predictions_df=preds_df,
            fixtures_df=service.fixtures_df,
            teams_df=service.teams_df,
            target_gw=gameweek,
            limit=limit,
        )

    def find_dual_transfer_combos(
        self,
        service: Any,
        current_squad: List[Dict[str, Any]],
        bank: float = 0.0,
        free_transfers: int = 1,
        gameweek: Optional[int] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Identify optimal 2-player transfer moves (Upgrade + Enabler pairs)."""
        service.load_data()
        gw = gameweek or service.determine_target_gameweek()
        preds_df = service.compute_predictions(gw)
        return find_dual_transfer_combos(
            current_squad=current_squad,
            bank=bank,
            free_transfers=free_transfers,
            predictions_df=preds_df,
            target_gw=gw,
            fixtures_df=service.fixtures_df,
            teams_df=service.teams_df,
            limit=limit,
        )

    def backtest_transfer_strategies(self, service: Any, min_gw: int = 1, max_gw: Optional[int] = None) -> dict:
        """Evaluate historical performance of Model xP transfer recommendations vs Form and Hold strategies."""
        service.load_data()
        current_target = service.determine_target_gameweek()
        end_gw = max_gw or max(1, current_target - 1)
        gws = list(range(min_gw, end_gw + 1))

        top_pids = service.players_df.sort_values("total_points", ascending=False)["id"].head(80).tolist()
        service.get_histories_for_players(top_pids)

        features_per_gw = {}
        for gw in gws:
            try:
                features_per_gw[gw] = service.compute_predictions(gw)
            except Exception as e:
                logger.warning("Could not compute predictions for transfer backtest GW%d: %s", gw, e)

        return backtest_transfer_strategies(
            historical_gws=gws,
            history_dict=service.history_dict,
            players_df=service.players_df,
            features_per_gw=features_per_gw,
        )

    def plan_multi_gameweek_transfers(
        self,
        service: Any,
        current_squad: List[Dict[str, Any]],
        bank: float = 0.0,
        free_transfers: int = 1,
        start_gw: Optional[int] = None,
        horizon: int = 5,
        beam_width: int = 6,
    ) -> Dict[str, Any]:
        """Generate multi-period transfer plans across 5 or 10 gameweeks."""
        service.load_data()
        sgw = start_gw or service.determine_target_gameweek()
        h_gws = list(range(sgw, sgw + horizon))

        preds_by_gw = {}
        base_preds = service.compute_predictions(sgw)
        preds_by_gw[sgw] = base_preds

        for g in h_gws[1:]:
            pred_cache_key = f"{g}_{service.active_model_name}"
            if pred_cache_key in service._predictions_cache:
                preds_by_gw[g] = service._predictions_cache[pred_cache_key].copy()
            else:
                try:
                    preds_by_gw[g] = service.compute_predictions(g)
                except Exception as e:
                    logger.warning("Could not precompute predictions for GW%d in multi-GW plan: %s", g, e)

        planner = MultiGWTransferPlanner(
            current_squad=current_squad,
            bank=bank,
            free_transfers=free_transfers,
            start_gw=sgw,
            horizon=horizon,
            predictions_by_gw=preds_by_gw,
            fixtures_df=service.fixtures_df,
            teams_df=service.teams_df,
            beam_width=beam_width,
        )
        return planner.evaluate_all_strategies()
