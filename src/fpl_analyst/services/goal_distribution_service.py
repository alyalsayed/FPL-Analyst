"""Service for pitch zone goal distributions and targeting radar."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class GoalDistributionService:
    """Coordinates pitch-zone goal analytics and league targeting radar."""

    def get_goal_distribution(
        self,
        service: Any,
        team_name: Optional[str] = None,
        venue: str = "all",
        season: str = "2024",
    ) -> Dict[str, Any]:
        """Analyze pitch zone goal distribution (scored & conceded) for a team or league-wide."""
        cache_key = (team_name, venue, season)
        if cache_key in service._goal_dist_cache:
            service._record_cache_hit("goal_distribution", cache_key)
            return service._goal_dist_cache[cache_key]

        service._record_cache_miss("goal_distribution", cache_key)
        from fpl_analyst.ingestion.goal_distribution_provider import GoalDistributionDataProvider
        from fpl_analyst.analysis.goal_distribution import GoalDistributionAnalyzer

        provider = GoalDistributionDataProvider(fpl_client=service.fpl_client, cache=service.cache)
        analyzer = GoalDistributionAnalyzer(data_provider=provider)

        teams = analyzer.get_available_teams(season=season)
        selected_team = team_name if (team_name and team_name in teams) else (teams[0] if teams else "Arsenal")

        analysis = analyzer.analyze_team(team_name=selected_team, venue=venue, season=season)
        analysis["available_teams"] = teams
        service._goal_dist_cache[cache_key] = analysis
        return analysis

    def get_goal_distribution_radar(self, service: Any, season: str = "2024") -> Dict[str, Any]:
        """Return league-wide team targeting radar based on pitch zone vulnerabilities."""
        if season in service._goal_radar_cache:
            service._record_cache_hit("goal_radar", season)
            return service._goal_radar_cache[season]

        service._record_cache_miss("goal_radar", season)
        from fpl_analyst.ingestion.goal_distribution_provider import GoalDistributionDataProvider
        from fpl_analyst.analysis.goal_distribution import GoalDistributionAnalyzer

        provider = GoalDistributionDataProvider(fpl_client=service.fpl_client, cache=service.cache)
        analyzer = GoalDistributionAnalyzer(data_provider=provider)
        radar = analyzer.get_league_targeting_radar(season=season)
        service._goal_radar_cache[season] = radar
        return radar
