"""API Client utilities with tiered in-memory caching, key normalization, and seamless local fallback to FPLService."""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

import dateutil.parser
import numpy as np
import requests
import streamlit as st

from fpl_analyst.services.fpl_service import fpl_service as service

logger = logging.getLogger(__name__)

API_BASE_URL = os.getenv("API_URL", "http://localhost:8000/api/v1")

# Tier 1 In-Memory Client Cache: {norm_key: {"data": ..., "expires_at": ...}}
_CLIENT_MEMORY_CACHE: Dict[Tuple[str, Tuple[Tuple[str, Any], ...]], Dict[str, Any]] = {}

# Telemetry stats
_CLIENT_STATS = {
    "memory_hits": 0,
    "streamlit_hits": 0,
    "misses": 0,
    "api_requests": 0,
    "fallbacks": 0,
}

# Health check cache to eliminate repetitive 2-second socket connect timeouts
_BACKEND_HEALTH: Dict[str, Any] = {"is_alive": None, "checked_at": 0.0}


def normalize_cache_key(endpoint: str, params: Optional[dict] = None) -> Tuple[str, Tuple[Tuple[str, Any], ...]]:
    """Generate canonical normalized cache key for any endpoint and params dictionary."""
    clean_ep = endpoint.strip("/")
    if not params:
        return clean_ep, ()

    norm_items = []
    for k in sorted(params.keys()):
        v = params[k]
        if v is None:
            norm_items.append((str(k), "None"))
        elif isinstance(v, (int, str, bool)):
            norm_items.append((str(k), v))
        elif isinstance(v, float):
            norm_items.append((str(k), round(v, 4)))
        else:
            norm_items.append((str(k), str(v)))
    return clean_ep, tuple(norm_items)


def check_backend_alive(force: bool = False) -> bool:
    """Check backend health with a 15-second TTL cache to eliminate repetitive socket timeouts."""
    now = time.time()
    if not force and _BACKEND_HEALTH["is_alive"] is not None:
        if now - _BACKEND_HEALTH["checked_at"] < 15.0:
            return bool(_BACKEND_HEALTH["is_alive"])

    base_url = API_BASE_URL.rstrip("/")
    test_urls = [f"{base_url}/health"]
    if base_url.endswith("/api/v1"):
        test_urls.append(base_url[:-7] + "/health")

    is_alive = False
    for u in test_urls:
        try:
            resp = requests.get(u, timeout=0.8)
            if resp.status_code == 200:
                is_alive = True
                break
        except Exception:
            continue

    _BACKEND_HEALTH["is_alive"] = is_alive
    _BACKEND_HEALTH["checked_at"] = now
    return is_alive


def format_deadline_countdown(deadline_str: str) -> str:
    """Compute human-friendly countdown string to Gameweek deadline."""
    if not deadline_str:
        return "TBD"
    try:
        deadline = dateutil.parser.isoparse(deadline_str)
        now = datetime.now(timezone.utc)
        diff = deadline - now
        if diff.total_seconds() <= 0:
            return "Deadline Passed"
        days = diff.days
        hours, rem = divmod(diff.seconds, 3600)
        minutes = rem // 60
        if days > 0:
            return f"{days}d {hours}h {minutes}m"
        return f"{hours}h {minutes}m"
    except Exception:
        return deadline_str


def clear_api_cache() -> None:
    """Clear both in-memory client cache and Streamlit cache."""
    _CLIENT_MEMORY_CACHE.clear()
    try:
        st.cache_data.clear()
    except Exception:
        pass
    logger.info("[CACHE FLUSH] Cleared in-memory and Streamlit client caches.")


def get_client_cache_stats() -> Dict[str, Any]:
    """Return operational client-level cache statistics."""
    hits = _CLIENT_STATS["memory_hits"] + _CLIENT_STATS["streamlit_hits"]
    total = hits + _CLIENT_STATS["misses"]
    ratio = round((hits / max(1, total)) * 100, 1)
    return {
        "memory_hits": _CLIENT_STATS["memory_hits"],
        "streamlit_hits": _CLIENT_STATS["streamlit_hits"],
        "total_hits": hits,
        "misses": _CLIENT_STATS["misses"],
        "total_requests": total,
        "hit_ratio_pct": ratio,
        "api_requests": _CLIENT_STATS["api_requests"],
        "fallbacks": _CLIENT_STATS["fallbacks"],
        "cache_entries": len(_CLIENT_MEMORY_CACHE),
    }


def is_cached(endpoint: str, params: Optional[dict] = None) -> bool:
    """Check if an endpoint call is currently available in the in-memory client cache."""
    norm_key = normalize_cache_key(endpoint, params)
    now = time.time()
    if norm_key in _CLIENT_MEMORY_CACHE:
        return now < _CLIENT_MEMORY_CACHE[norm_key]["expires_at"]
    return False


@st.cache_data(ttl=300)
def _cached_fetch_worker(endpoint: str, params_tuple: Tuple[Tuple[str, Any], ...]) -> Optional[Dict[str, Any]]:
    """Streamlit cached worker invoked on in-memory cache misses."""
    params = dict(params_tuple) if params_tuple else None

    # Check if backend is alive
    if check_backend_alive():
        url = f"{API_BASE_URL.rstrip('/')}/{endpoint.lstrip('/')}"
        try:
            _CLIENT_STATS["api_requests"] += 1
            logger.info("[API REQUEST] GET %s params=%s", url, params)
            resp = requests.get(url, params=params, timeout=5)
            if resp.status_code == 200:
                return resp.json()
        except Exception as e:
            logger.debug("HTTP GET to %s failed: %s", url, e)

    # Seamless in-process fallback via FPLService
    _CLIENT_STATS["fallbacks"] += 1
    logger.info("[EMBEDDED FALLBACK] Executing in-process for %s", endpoint)
    return _execute_service_fallback(endpoint, params)


def fetch_api(endpoint: str, params: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    """Safely fetch JSON with in-memory memoization, normalized keys, and direct service fallback."""
    norm_key = normalize_cache_key(endpoint, params)
    now = time.time()

    # 1. Tier 1: In-Memory Client Cache (<0.05 ms)
    if norm_key in _CLIENT_MEMORY_CACHE:
        entry = _CLIENT_MEMORY_CACHE[norm_key]
        if now < entry["expires_at"]:
            _CLIENT_STATS["memory_hits"] += 1
            logger.info("[CACHE HIT - Client Memory] %s %s", norm_key[0], norm_key[1])
            return entry["data"]

    # 2. Tier 2: Streamlit Cache & Fetch Worker
    _CLIENT_STATS["misses"] += 1
    logger.info("[CACHE MISS - Fetching] %s %s", norm_key[0], norm_key[1])

    data = _cached_fetch_worker(norm_key[0], norm_key[1])
    if data is not None:
        _CLIENT_MEMORY_CACHE[norm_key] = {
            "data": data,
            "expires_at": now + 300,
        }
    return data


def _execute_service_fallback(endpoint: str, params: Optional[dict] = None) -> Optional[Dict[str, Any]]:
    """Execute direct in-process FPLService fallback when backend is offline."""
    try:
        service.load_data()

        if endpoint.startswith("overview/"):
            gw = int(endpoint.split("/")[-1])
            return service.get_gameweek_overview(gw)
        elif endpoint.startswith("manager/") and endpoint.endswith("/team"):
            mid = int(endpoint.split("/")[1])
            gw = params.get("gameweek") if params else None
            return service.get_manager_team_data(mid, gw)
        elif endpoint.startswith("manager/"):
            mid = int(endpoint.split("/")[-1])
            info = service.fpl_client.get_manager_info(mid)
            return {
                "id": mid,
                "first_name": info.get("player_first_name", ""),
                "last_name": info.get("player_last_name", ""),
                "team_name": info.get("name", ""),
                "overall_points": info.get("summary_overall_points", 0),
                "overall_rank": info.get("summary_overall_rank", 0),
                "bank": round(info.get("last_deadline_bank", 0) / 10.0, 1),
                "team_value": round(info.get("last_deadline_value", 1000) / 10.0, 1),
                "current_event": info.get("current_event", 1),
                "total_transfers": info.get("last_deadline_total_transfers", 0),
            }
        elif endpoint == "fixtures/fdr-matrix":
            gw = params.get("gameweek") if params else None
            cnt = int(params.get("count", 5)) if params else 5
            return service.get_fdr_matrix(start_gw=gw, count=cnt)
        elif endpoint == "injuries-alerts":
            gw = int(params["gameweek"]) if params and params.get("gameweek") is not None else None
            return service.get_injury_alerts(gameweek=gw)
        elif endpoint == "captains/backtest/history":
            min_gw = int(params.get("min_gw", 1)) if params else 1
            max_gw = int(params["max_gw"]) if params and params.get("max_gw") else None
            return service.backtest_captain_strategies(min_gw=min_gw, max_gw=max_gw)
        elif endpoint.startswith("captains/"):
            gw = int(endpoint.split("/")[-1])
            n = int(params.get("n", 10)) if params else 10
            return service.get_captain_recommendations(gw, n=n)
        elif endpoint.startswith("differentials/"):
            gw = int(endpoint.split("/")[-1])
            max_own = float(params.get("max_ownership", 12.0)) if params else 12.0
            return {"gameweek": gw, "differentials": service.get_differential_picks(gw, max_ownership=max_own)}
        elif endpoint.startswith("transfers/diagnostics/"):
            mid = int(endpoint.split("/")[-1])
            gw = int(params["gameweek"]) if params and params.get("gameweek") is not None else service.determine_target_gameweek()
            team_data = service.get_manager_team_data(mid, gw)
            squad = team_data.get("squad", [])
            preds = service.compute_predictions(gw)
            from fpl_analyst.optimization.transfers import diagnose_squad_problems
            diag = diagnose_squad_problems(squad, preds, target_gw=gw)
            return {"manager_id": mid, "gameweek": gw, "bank": team_data.get("manager", {}).get("bank", 0.0), "diagnostics": diag}
        elif endpoint.startswith("transfers/replacements/"):
            pid = int(endpoint.split("/")[-1])
            gw = int(params["gameweek"]) if params and params.get("gameweek") is not None else service.determine_target_gameweek()
            bank = float(params.get("bank", 0.0)) if params else 0.0
            strat = str(params.get("strategy", "expected_points")) if params else "expected_points"
            mid = int(params.get("manager_id", 0)) if params and params.get("manager_id") else None
            preds = service.compute_predictions(gw)
            p_row = preds[preds["player_id"] == pid]
            outgoing = p_row.iloc[0].to_dict() if not p_row.empty else {"player_id": pid, "price": 5.0, "position": "MID"}
            squad = []
            if mid:
                team_data = service.get_manager_team_data(mid, gw)
                squad = team_data.get("squad", [])
                if bank == 0.0:
                    bank = float(team_data.get("manager", {}).get("bank", 0.0))
            from fpl_analyst.optimization.transfers import find_replacement_candidates
            reps = find_replacement_candidates(outgoing, squad, bank, preds, target_gw=gw, sort_strategy=strat)
            return {"player_id": pid, "outgoing_player": outgoing.get("web_name", f"Player {pid}"), "position": outgoing.get("position", "MID"), "replacements": reps}
        elif endpoint.startswith("predictions/") and endpoint.endswith("/top"):
            gw = int(endpoint.split("/")[1])
            n = int(params.get("n", 10)) if params else 10
            preds = service.compute_predictions(gw).sort_values("predicted_points", ascending=False).head(n)
            return {"gameweek": gw, "top_players": preds[["player_id", "web_name", "position", "team", "price", "predicted_points", "form_3gw"]].to_dict(orient="records")}
        elif endpoint.startswith("predictions/"):
            gw = int(endpoint.split("/")[-1])
            preds = service.compute_predictions(gw)
            return {"gameweek": gw, "predictions": preds.to_dict(orient="records")}
        elif endpoint == "gameweeks":
            return {"gameweeks": service.gameweeks_df.replace({np.nan: None}).to_dict(orient="records")}
        elif endpoint == "teams":
            return {"teams": service.teams_df.replace({np.nan: None}).to_dict(orient="records")}
        elif endpoint == "players":
            return {"players": service.players_df.head(100).to_dict(orient="records")}
        elif endpoint == "analysis/goal-distribution":
            tm = params.get("team") if params else None
            vn = params.get("venue", "all") if params else "all"
            sn = params.get("season", "2024") if params else "2024"
            return service.get_goal_distribution(team_name=tm, venue=vn, season=sn)
        elif endpoint == "analysis/goal-distribution/teams":
            sn = params.get("season", "2024") if params else "2024"
            data = service.get_goal_distribution(season=sn)
            return {"season": sn, "teams": data.get("available_teams", [])}
        elif endpoint == "analysis/goal-distribution/radar":
            sn = params.get("season", "2024") if params else "2024"
            return service.get_goal_distribution_radar(season=sn)
        elif endpoint == "model/gameweeks/completed":
            completed = service.get_completed_gameweek_ids()
            return {
                "completed_gameweeks": completed,
                "min_completed_gw": min(completed) if completed else 1,
                "max_completed_gw": max(completed) if completed else 1,
                "total_completed": len(completed),
            }
        elif endpoint == "model/features":
            from fpl_analyst.ml.features import FEATURE_COLUMNS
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
        elif endpoint == "model/status":
            info = service.get_active_model_info()
            return {
                "active_model_name": service.active_model_name,
                "active_model_architecture": info["model_architecture"],
                "active_model_version": info["version"],
                "is_model_loaded": service.active_model is not None,
                "model_error": service.active_model_error,
                "recent_experiments": service.list_experiments(limit=5),
                "production_metadata": info,
            }
        elif endpoint == "model/experiments":
            lim = int(params.get("limit", 50)) if params else 50
            exps = service.list_experiments(limit=lim)
            return {"total": len(exps), "experiments": exps}
        elif endpoint == "model/experiments/compare":
            raw_ids = params.get("ids", "") if params else ""
            exp_ids = [i.strip() for i in raw_ids.split(",") if i.strip()]
            return service.compare_experiments(exp_ids)
        elif endpoint.startswith("model/experiments/"):
            exp_id = endpoint.split("/")[-1]
            return service.get_experiment_detail(exp_id)
    except Exception as fallback_exc:
        st.error(f"Internal Data Engine Error: {fallback_exc}")
        return None
    return None


def post_api(endpoint: str, payload: dict) -> Optional[Dict[str, Any]]:
    """Post to FastAPI with direct service fallback and cache invalidation."""
    url = f"{API_BASE_URL.rstrip('/')}/{endpoint.lstrip('/')}"
    try:
        resp = requests.post(url, json=payload, timeout=60)
        if resp.status_code == 200:
            if any(k in endpoint for k in ("activate", "select", "train", "refresh")):
                clear_api_cache()
            return resp.json()
    except Exception:
        pass

    # Direct fallback via FPLService & Optimization modules
    try:
        from fpl_analyst.optimization.squad import optimize_squad, recommend_transfers

        if endpoint == "optimize/squad":
            gw = payload.get("gameweek") or service.determine_target_gameweek()
            preds = service.compute_predictions(gw)
            return optimize_squad(
                predictions_df=preds,
                budget=float(payload.get("budget", 100.0)),
                existing_squad=payload.get("existing_squad"),
                free_transfers=int(payload.get("free_transfers", 1)),
            )
        elif endpoint == "optimize/transfers":
            gw = payload.get("gameweek") or service.determine_target_gameweek()
            preds = service.compute_predictions(gw)
            opts = recommend_transfers(
                predictions_df=preds,
                current_squad=payload.get("current_squad", []),
                bank=float(payload.get("bank", 0.0)),
                free_transfers=int(payload.get("free_transfers", 1)),
                max_transfers=int(payload.get("max_transfers", 3)),
            )
            return {"gameweek": gw, "options": opts}
        elif endpoint == "transfers/simulate":
            gw = payload.get("gameweek") or service.determine_target_gameweek()
            preds = service.compute_predictions(gw)
            squad_pids = payload.get("current_squad", [])
            squad_players = []
            for pid in squad_pids:
                p_match = preds[preds["player_id"] == pid]
                if not p_match.empty:
                    squad_players.append(p_match.iloc[0].to_dict())
                else:
                    squad_players.append({"player_id": pid, "price": 5.0, "position": "MID"})
            from fpl_analyst.optimization.transfers import simulate_transfer_combination
            return simulate_transfer_combination(
                current_squad=squad_players,
                transfers_out_pids=payload.get("transfers_out", []),
                transfers_in_pids=payload.get("transfers_in", []),
                bank=float(payload.get("bank", 0.0)),
                free_transfers=int(payload.get("free_transfers", 1)),
                predictions_df=preds,
                target_gw=gw,
            )
        elif endpoint == "model/train":
            model, metadata, is_cached = service.train_experiment(
                model_type=payload.get("model_type", "lightgbm"),
                min_gw=int(payload.get("min_gw", 1)),
                max_gw=int(payload["max_gw"]) if payload.get("max_gw") else None,
                hyperparameters=payload.get("hyperparameters"),
                features=payload.get("features"),
                force_retrain=bool(payload.get("force_retrain", False)),
                run_name=payload.get("run_name"),
            )
            msg = (
                f"⚡ Loaded from intelligent cache ({metadata.get('version')})"
                if is_cached
                else f"🚀 Trained {metadata.get('model_type')} ({metadata.get('version')})"
            )
            clear_api_cache()
            return {
                "status": "success",
                "cached": is_cached,
                "message": msg,
                "experiment": metadata,
                "metrics": metadata.get("metrics", {}),
                "feature_importance": metadata.get("feature_importance", {}),
                "predictions_sample": metadata.get("predictions_sample", []),
            }
        elif endpoint == "model/experiments/match":
            from fpl_analyst.ml.experiment import experiment_registry
            from fpl_analyst.ml.trainer import resolve_model_class
            from fpl_analyst.ml.features import FEATURE_COLUMNS

            completed = service.get_completed_gameweek_ids()
            max_completed = max(completed) if completed else 1
            min_gw = int(payload.get("min_gw", 1))
            max_gw = int(payload.get("max_gw", max_completed))
            m_cls, d_params = resolve_model_class(payload.get("model_type", "lightgbm"))
            merged = {**d_params, **(payload.get("hyperparameters") or {})}
            feats = payload.get("features") or FEATURE_COLUMNS

            cfg_hash = experiment_registry.compute_config_hash(
                model_type=m_cls.__name__,
                hyperparameters=merged,
                features=feats,
                min_gw=min_gw,
                max_gw=max_gw,
                data_version=service.get_data_version(),
            )
            cached_meta = experiment_registry.find_cached_experiment(cfg_hash)
            return {
                "is_cached": cached_meta is not None,
                "config_hash": cfg_hash,
                "cached_experiment": cached_meta.to_dict() if cached_meta else None,
            }
        elif endpoint.startswith("model/experiments/") and endpoint.endswith("/activate"):
            parts = endpoint.split("/")
            exp_id = parts[2]
            success = service.activate_experiment_model(exp_id)
            clear_api_cache()
            return {
                "status": "success" if success else "error",
                "message": f"Activated {exp_id}",
                "active_model_name": service.active_model_name,
                "active_model_info": service.get_active_model_info(),
            }
        elif endpoint == "model/production/select":
            info = service.set_active_production_model(
                experiment_id=payload.get("experiment_id"),
                model_type=payload.get("model_type"),
            )
            clear_api_cache()
            return {
                "status": "success",
                "message": f"Production model set to {info['model_architecture']}",
                "active_model_info": info,
            }
    except Exception as e:
        st.error(f"Optimization Engine Error: {e}")
        return None
    return None
