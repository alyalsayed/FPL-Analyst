"""Comprehensive unit and integration tests for caching, performance, and data freshness."""

from __future__ import annotations

import time
import pytest
from unittest.mock import MagicMock, patch

from fpl_analyst.app.components.api_client import (
    _CLIENT_MEMORY_CACHE,
    _CLIENT_STATS,
    check_backend_alive,
    clear_api_cache,
    fetch_api,
    get_client_cache_stats,
    is_cached,
    normalize_cache_key,
)
from fpl_analyst.services.fpl_service import FPLService, fpl_service


@pytest.fixture(autouse=True)
def reset_caches():
    """Ensure clean cache state before each test run."""
    clear_api_cache()
    fpl_service.clear_all_prediction_caches()
    yield
    clear_api_cache()
    fpl_service.clear_all_prediction_caches()


# --------------------------------------------------------------------------- #
# 1. Client-Side Cache Tests
# --------------------------------------------------------------------------- #

def test_normalize_cache_key():
    """Test that cache keys are normalized regardless of param order or slashes."""
    k1 = normalize_cache_key("/overview/11/", {"gameweek": 11, "count": 5})
    k2 = normalize_cache_key("overview/11", {"count": 5, "gameweek": 11})
    k3 = normalize_cache_key("overview/11", None)
    k4 = normalize_cache_key("/overview/11", {})

    assert k1 == k2
    assert k3 == k4
    assert k1[0] == "overview/11"


def test_client_memory_cache_hit_on_revisit():
    """Test that revisiting an endpoint returns in <1 ms and increments memory hits."""
    # First call: cache miss
    stats_before = get_client_cache_stats()
    res1 = fetch_api("model/status")
    stats_after_miss = get_client_cache_stats()

    assert stats_after_miss["misses"] == stats_before["misses"] + 1
    assert is_cached("model/status") is True

    # Second call (revisit): instant cache hit
    t0 = time.perf_counter()
    res2 = fetch_api("model/status")
    elapsed_ms = (time.perf_counter() - t0) * 1000

    stats_after_hit = get_client_cache_stats()
    assert stats_after_hit["memory_hits"] == stats_before["memory_hits"] + 1
    assert res1 == res2
    assert elapsed_ms < 5.0  # Should be practically instantaneous


def test_client_cache_invalidation():
    """Test that clear_api_cache flushes both in-memory and client-side records."""
    fetch_api("model/status")
    assert is_cached("model/status") is True

    clear_api_cache()
    assert is_cached("model/status") is False
    assert len(_CLIENT_MEMORY_CACHE) == 0


def test_backend_alive_check_caching():
    """Test that check_backend_alive memoizes status and avoids redundant network calls."""
    with patch("requests.get") as mock_get:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_get.return_value = mock_resp

        # First call
        alive1 = check_backend_alive(force=True)
        assert alive1 is True
        assert mock_get.call_count == 1

        # Second call within TTL should NOT invoke requests.get
        alive2 = check_backend_alive(force=False)
        assert alive2 is True
        assert mock_get.call_count == 1


# --------------------------------------------------------------------------- #
# 2. Service-Level Caching Tests
# --------------------------------------------------------------------------- #

def test_service_predictions_and_features_caching():
    """Test that compute_predictions caches both predictions and underlying features."""
    service = FPLService()
    service.clear_all_prediction_caches()

    # First call
    t0 = time.perf_counter()
    df1 = service.compute_predictions(11)
    t_cold = (time.perf_counter() - t0) * 1000

    # Second call for same gameweek
    t0 = time.perf_counter()
    df2 = service.compute_predictions(11)
    t_warm = (time.perf_counter() - t0) * 1000

    assert df2.attrs.get("is_cached") is True
    assert len(df1) == len(df2)
    assert t_warm < t_cold
    assert 11 in service._features_cache

    stats = service.get_cache_stats()
    assert stats["hits"] >= 1


def test_service_captain_and_differential_caching():
    """Test that captaincy Monte Carlo results and differentials are memoized."""
    service = FPLService()
    service.clear_all_prediction_caches()

    # Captain recommendations
    c1 = service.get_captain_recommendations(11, n=5)
    stats1 = service.get_cache_stats()

    c2 = service.get_captain_recommendations(11, n=5)
    stats2 = service.get_cache_stats()

    assert stats2["hits"] == stats1["hits"] + 1
    assert c1["recommended_captain"] == c2["recommended_captain"]

    # Differential picks
    d1 = service.get_differential_picks(11, max_ownership=12.0)
    hits_before_d2 = service.get_cache_stats()["hits"]
    d2 = service.get_differential_picks(11, max_ownership=12.0)
    hits_after_d2 = service.get_cache_stats()["hits"]
    assert hits_after_d2 >= hits_before_d2 + 1
    assert len(d1) == len(d2)


def test_service_injury_alerts_and_overview_caching():
    """Test that injury alerts and gameweek overview use internal service caches."""
    service = FPLService()
    service.clear_all_prediction_caches()

    # Injuries
    inj1 = service.get_injury_alerts()
    inj2 = service.get_injury_alerts()
    assert service._injuries_cache is not None
    assert inj1["total_flagged"] == inj2["total_flagged"]

    # Overview
    ov1 = service.get_gameweek_overview(11)
    ov2 = service.get_gameweek_overview(11)
    assert ov1["gameweek"] == ov2["gameweek"]

    stats = service.get_cache_stats()
    assert stats["hits"] >= 2


def test_service_cache_flush_on_force_refresh():
    """Test that load_data(force_refresh=True) clears all analytical caches."""
    service = FPLService()
    service.compute_predictions(11)
    service.get_gameweek_overview(11)
    service.get_injury_alerts()

    assert len(service._predictions_cache) > 0
    assert service._injuries_cache is not None

    service.load_data(force_refresh=True)

    assert len(service._predictions_cache) == 0
    assert len(service._overview_cache) == 0
    assert service._injuries_cache is None
