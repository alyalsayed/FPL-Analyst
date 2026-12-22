"""Service for captaincy decisions, simulation outcomes, differentials, and injury alerts."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

from fpl_analyst.analysis.captaincy import CaptaincyEngine, backtest_captaincy_strategies

logger = logging.getLogger(__name__)


class CaptaincyService:
    """Manages captaincy recommendation engine, simulation backtests, and player availability alerts."""

    def get_injury_alerts(self, service: Any, gameweek: Optional[int] = None) -> dict:
        """Identify players with physical injury, suspension, or playing-time doubt."""
        service.load_data()
        target_gw = gameweek or service.determine_target_gameweek()
        if isinstance(service._injuries_cache, dict) and target_gw in service._injuries_cache:
            service._record_cache_hit("injuries", target_gw)
            return service._injuries_cache[target_gw]

        service._record_cache_miss("injuries", target_gw)
        df = service.players_df.copy()
        flagged = df[
            (df["status"] != "a")
            | (df["chance_of_playing_next_round"].notna() & (df["chance_of_playing_next_round"] < 100))
        ].copy()

        flagged["price"] = np.round(flagged["now_cost"] / 10.0, 1)
        flagged["ownership_pct"] = flagged["selected_by_percent"].astype(float)
        flagged = flagged.sort_values("ownership_pct", ascending=False)

        cols = ["id", "web_name", "team_name", "position", "status", "news", "chance_of_playing_next_round", "ownership_pct", "price"]
        items = flagged[cols].replace({np.nan: None}).to_dict(orient="records")

        injured = [p for p in items if p["status"] == "i"]
        doubtful = [p for p in items if p["status"] == "d"]
        suspended = [p for p in items if p["status"] == "s"]
        unavailable = [p for p in items if p["status"] in ("u", "n")]

        res = {
            "gameweek": target_gw,
            "total_flagged": len(items),
            "injured": injured,
            "doubtful": doubtful,
            "suspended": suspended,
            "unavailable": unavailable,
            "all_flagged": items[:50],
        }
        if service._injuries_cache is None:
            service._injuries_cache = {}
        service._injuries_cache[target_gw] = res
        return res

    def get_captain_recommendations(self, service: Any, gameweek: int, n: int = 10) -> dict:
        """Top captain picks with Monte Carlo simulation outcomes, distinct recommendations, and tactical rationale."""
        cache_key = (gameweek, n, service.active_model_name)
        if cache_key in service._captain_cache:
            service._record_cache_hit("captain", cache_key)
            return service._captain_cache[cache_key]

        service._record_cache_miss("captain", cache_key)
        service.load_data()
        preds_df = service.compute_predictions(gameweek)
        res = CaptaincyEngine.rank_and_evaluate(
            predictions_df=preds_df,
            players_df=service.players_df,
            fixtures_df=service.fixtures_df,
            teams_df=service.teams_df,
            top_n=n,
            target_gw=gameweek,
        )
        res["recommended_captain"] = res.get("best_overall")
        res["archetypes"] = {
            "best_overall": res.get("best_overall"),
            "safest_pick": res.get("safest_pick"),
            "best_differential": res.get("best_differential"),
            "highest_upside": res.get("highest_upside"),
        }
        res["model_architecture"] = service.get_active_model_display_name()
        res["model_name"] = service.active_model_name
        service._captain_cache[cache_key] = res
        return res

    def backtest_captain_strategies(self, service: Any, min_gw: int = 1, max_gw: Optional[int] = None) -> dict:
        """Evaluate historical performance of Model xP captain selection vs Form and Ownership baselines."""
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
                logger.warning("Could not compute predictions for backtest GW%d: %s", gw, e)

        return backtest_captaincy_strategies(
            historical_gws=gws,
            history_dict=service.history_dict,
            players_df=service.players_df,
            features_per_gw=features_per_gw,
        )

    def get_differential_picks(self, service: Any, gameweek: int, max_ownership: float = 12.0, limit: int = 10) -> List[dict]:
        """High-upside differential targets with low ownership."""
        cache_key = (gameweek, max_ownership, limit, service.active_model_name)
        if cache_key in service._differential_cache:
            service._record_cache_hit("differentials", cache_key)
            return service._differential_cache[cache_key]

        service._record_cache_miss("differentials", cache_key)
        preds_df = service.compute_predictions(gameweek)
        diff_df = preds_df[preds_df["ownership_pct"] <= max_ownership].copy()
        diff_df = diff_df.sort_values("predicted_points", ascending=False).head(limit)

        records = []
        for _, row in diff_df.iterrows():
            venue = "Home" if row.get("is_home_next") else "Away"
            reason = f"Only {row['ownership_pct']:.1f}% owned with {row['predicted_points']:.1f} xP. {venue} match vs difficulty {row['fixture_difficulty_next_1']}."
            records.append({
                "player_id": int(row["player_id"]),
                "web_name": row["web_name"],
                "team": row["team"],
                "position": row["position"],
                "price": float(row["price"]),
                "predicted_points": float(row["predicted_points"]),
                "ownership_pct": float(row["ownership_pct"]),
                "form_3gw": float(row.get("form_3gw", 0)),
                "fixture_difficulty": float(row.get("fixture_difficulty_next_1", 3)),
                "reason": reason,
            })
        service._differential_cache[cache_key] = records
        return records
