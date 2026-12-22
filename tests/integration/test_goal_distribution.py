"""
Unit and integration tests for Team Goal Distribution Analysis.
"""

import pytest
from fastapi.testclient import TestClient

from fpl_analyst.api.main import app
from fpl_analyst.ingestion import (
    GoalDistributionDataProvider,
    PITCH_ZONES,
    ZONE_IDS,
)
from fpl_analyst.analysis import GoalDistributionAnalyzer
from fpl_analyst.app.views.goal_distribution import _render_pitch_zone_svg


@pytest.fixture
def mock_data_provider() -> GoalDistributionDataProvider:
    """Fixture providing a GoalDistributionDataProvider instance with fallback events."""
    provider = GoalDistributionDataProvider()
    return provider


@pytest.fixture
def analyzer(mock_data_provider) -> GoalDistributionAnalyzer:
    """Fixture providing a GoalDistributionAnalyzer instance."""
    return GoalDistributionAnalyzer(data_provider=mock_data_provider)


@pytest.fixture
def test_client() -> TestClient:
    """FastAPI TestClient fixture."""
    return TestClient(app)


class TestGoalDistributionData:
    """Tests for goal distribution data ingestion and pitch zone models."""

    def test_pitch_zones_taxonomy_structure(self):
        assert len(PITCH_ZONES) == 6
        for z in PITCH_ZONES:
            assert "id" in z
            assert "name" in z
            assert "code" in z
            assert "x_range" in z
            assert "y_range" in z
            assert "typical_threats" in z
            assert len(z["typical_threats"]) >= 1

    def test_get_raw_goal_events_returns_valid_structure(self, mock_data_provider):
        events = mock_data_provider.get_raw_goal_events(season="2024")
        assert isinstance(events, list)
        assert len(events) > 0
        first = events[0]
        assert "scoring_team" in first
        assert "conceding_team" in first
        assert "zone_id" in first
        assert "venue" in first
        assert first["zone_id"] in ZONE_IDS

    def test_get_team_names_returns_sorted_list(self, mock_data_provider):
        teams = mock_data_provider.get_team_names(season="2024")
        assert len(teams) >= 20
        assert "Arsenal" in teams
        assert "Liverpool" in teams
        assert teams == sorted(teams)


class TestGoalDistributionAnalyzer:
    """Tests for domain calculations and FPL tactical targeting insights."""

    def test_analyze_team_returns_complete_structure(self, analyzer):
        res = analyzer.analyze_team(team_name="Arsenal", venue="all", season="2024")
        assert res["team"] == "Arsenal"
        assert "attacking" in res
        assert "defending" in res
        assert "fpl_targeting" in res
        assert "data_provenance" in res

        # Attacking breakdown
        att = res["attacking"]
        assert att["total_goals_scored"] >= 0
        assert len(att["zones"]) == 6
        assert att["top_zone"] is not None

        # Defending breakdown
        dfn = res["defending"]
        assert dfn["total_goals_conceded"] >= 0
        assert len(dfn["zones"]) == 6
        assert dfn["most_vulnerable_zone"] is not None

    def test_zone_percentages_sum_to_100_percent(self, analyzer):
        res = analyzer.analyze_team(team_name="Liverpool", venue="all", season="2024")
        att_pcts = sum(z["percentage"] for z in res["attacking"]["zones"])
        dfn_pcts = sum(z["percentage"] for z in res["defending"]["zones"])

        if res["attacking"]["total_goals_scored"] > 0:
            assert abs(att_pcts - 100.0) < 1.0
        if res["defending"]["total_goals_conceded"] > 0:
            assert abs(dfn_pcts - 100.0) < 1.0

    def test_venue_filtering_splits_home_and_away(self, analyzer):
        home_res = analyzer.analyze_team(team_name="Man City", venue="home", season="2024")
        away_res = analyzer.analyze_team(team_name="Man City", venue="away", season="2024")
        all_res = analyzer.analyze_team(team_name="Man City", venue="all", season="2024")

        assert home_res["venue"] == "home"
        assert away_res["venue"] == "away"
        assert all_res["venue"] == "all"
        assert all_res["attacking"]["total_goals_scored"] >= home_res["attacking"]["total_goals_scored"]
        assert all_res["attacking"]["total_goals_scored"] >= away_res["attacking"]["total_goals_scored"]

    def test_fpl_decision_insights_generation(self, analyzer):
        res = analyzer.analyze_team(team_name="Chelsea", venue="all", season="2024")
        fpl = res["fpl_targeting"]
        assert "attack_profile_summary" in fpl
        assert "defensive_vulnerability_summary" in fpl
        assert "clean_sheet_outlook" in fpl
        assert isinstance(fpl["avoid_defenders"], bool)
        assert len(fpl["attack_profile_summary"]) > 10

    def test_league_targeting_radar_ranks_teams(self, analyzer):
        radar = analyzer.get_league_targeting_radar(season="2024")
        assert "teams_ranked" in radar
        assert len(radar["teams_ranked"]) >= 20
        assert "top_defenses_to_target" in radar
        assert "best_defenses_to_avoid" in radar

        # Check sorted descending by concession rate
        ranked = radar["teams_ranked"]
        conceded_rates = [r["goals_conceded_per_game"] for r in ranked]
        assert conceded_rates == sorted(conceded_rates, reverse=True)

    def test_zero_division_safety_for_edge_cases(self, analyzer, monkeypatch):
        # Mock empty events to test zero-goal robustness
        monkeypatch.setattr(analyzer.provider, "get_raw_goal_events", lambda season: [])
        res = analyzer.analyze_team(team_name="Arsenal", venue="all", season="2024")
        assert res["attacking"]["total_goals_scored"] == 0
        assert res["defending"]["total_goals_conceded"] == 0
        for z in res["attacking"]["zones"]:
            assert z["goals"] == 0
            assert z["percentage"] == 0.0


class TestGoalDistributionAPI:
    """Tests for FastAPI endpoints."""

    def test_api_goal_distribution_endpoint(self, test_client):
        resp = test_client.get("/api/v1/analysis/goal-distribution?team=Arsenal&venue=all&season=2024")
        assert resp.status_code == 200
        data = resp.json()
        assert data["team"] == "Arsenal"
        assert "attacking" in data
        assert "defending" in data
        assert "fpl_targeting" in data

    def test_api_goal_distribution_teams_endpoint(self, test_client):
        resp = test_client.get("/api/v1/analysis/goal-distribution/teams?season=2024")
        assert resp.status_code == 200
        data = resp.json()
        assert "teams" in data
        assert len(data["teams"]) >= 20

    def test_api_goal_distribution_radar_endpoint(self, test_client):
        resp = test_client.get("/api/v1/analysis/goal-distribution/radar?season=2024")
        assert resp.status_code == 200
        data = resp.json()
        assert "teams_ranked" in data
        assert "top_defenses_to_target" in data


class TestPitchVisualization:
    """Tests for SVG pitch heatmap rendering."""

    def test_render_pitch_zone_svg_contains_svg_and_zones(self, analyzer):
        res = analyzer.analyze_team(team_name="Arsenal", venue="all", season="2024")
        zones = res["attacking"]["zones"]
        svg_html = _render_pitch_zone_svg(
            zones=zones,
            total_goals=res["attacking"]["total_goals_scored"],
            is_attacking=True,
            team_name="Arsenal",
        )
        assert "<svg" in svg_html
        assert "</svg>" in svg_html
        assert "LEFT FLANK" in svg_html
        assert "6-YD BOX" in svg_html
        assert "CENTRAL 18-YD BOX" in svg_html
        assert "RIGHT FLANK" in svg_html
        assert "OUTSIDE THE BOX" in svg_html
        assert "SET-PIECES & PENALTIES" in svg_html
