"""
FPL Analyst — Team Goal Distribution Analysis Engine.

Performs tactical pitch-zone analysis of Premier League teams for both:
- Attacking Goal Distribution (Where teams score their goals)
- Defensive Goal Distribution (Where teams concede goals)

Generates actionable FPL decision intelligence:
- Identifying defensive vulnerabilities to target with specific attacking positions
- Highlighting dangerous attacking channels to avoid when picking defenders/goalkeepers
- Home vs Away tactical splits and league-wide benchmark comparisons
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import numpy as np

from fpl_analyst.ingestion.goal_distribution_provider import (
    GoalDistributionDataProvider,
    PITCH_ZONES,
    ZONE_IDS,
)

logger = logging.getLogger(__name__)


class GoalDistributionAnalyzer:
    """Analyzes spatial goal distributions and translates them into FPL actionable insights."""

    def __init__(self, data_provider: Optional[GoalDistributionDataProvider] = None) -> None:
        self.provider = data_provider or GoalDistributionDataProvider()

    def get_available_teams(self, season: str = "2024") -> List[str]:
        """Return all available Premier League teams for selection."""
        return self.provider.get_team_names(season=season)

    def analyze_team(
        self,
        team_name: str,
        venue: str = "all",  # "all", "home", "away"
        season: str = "2024",
    ) -> Dict[str, Any]:
        """Analyze pitch zone goal distribution (scored and conceded) for a specific team.
        
        Parameters
        ----------
        team_name : str
            Premier League team name (e.g. 'Arsenal', 'Liverpool', 'Man City').
        venue : str
            'all', 'home', or 'away'.
        season : str
            Season year identifier (e.g. '2024').
            
        Returns
        -------
        Dict[str, Any]
            Comprehensive breakdown of attacking zones, defensive zones, and FPL targeting advice.
        """
        all_events = self.provider.get_raw_goal_events(season=season)

        # ── 1. Calculate League-Wide Benchmark Averages ──────────────────────
        league_scored_counts: Dict[str, int] = {z: 0 for z in ZONE_IDS}
        league_conceded_counts: Dict[str, int] = {z: 0 for z in ZONE_IDS}
        league_total_scored = 0
        league_total_conceded = 0

        for e in all_events:
            z = e.get("zone_id", "central_box")
            if z in league_scored_counts:
                league_scored_counts[z] += 1
                league_total_scored += 1
                league_conceded_counts[z] += 1
                league_total_conceded += 1

        league_avg_scored_pct = {
            z: round((league_scored_counts[z] / max(1, league_total_scored)) * 100.0, 1)
            for z in ZONE_IDS
        }
        league_avg_conceded_pct = {
            z: round((league_conceded_counts[z] / max(1, league_total_conceded)) * 100.0, 1)
            for z in ZONE_IDS
        }

        # ── 2. Filter Team-Specific Events ──────────────────────────────────
        team_scored_events = [
            e for e in all_events
            if e.get("scoring_team", "").lower() == team_name.lower()
            and (venue == "all" or e.get("venue") == venue)
        ]
        team_conceded_events = [
            e for e in all_events
            if e.get("conceding_team", "").lower() == team_name.lower()
            and (venue == "all" or e.get("venue") == venue)
        ]

        total_scored = len(team_scored_events)
        total_conceded = len(team_conceded_events)

        # Distinct matches played by team in this filter
        team_fixtures = set()
        for e in all_events:
            if (e.get("scoring_team", "").lower() == team_name.lower() or e.get("conceding_team", "").lower() == team_name.lower()):
                if venue == "all" or e.get("venue") == venue:
                    team_fixtures.add(e.get("fixture_id"))
        matches_count = max(1, len(team_fixtures))

        # ── 3. Attacking Distribution Breakdown ─────────────────────────────
        zone_info_map = {z["id"]: z for z in PITCH_ZONES}
        scored_by_zone: Dict[str, int] = {z: 0 for z in ZONE_IDS}
        scorers_by_zone: Dict[str, Dict[str, int]] = {z: {} for z in ZONE_IDS}

        for e in team_scored_events:
            z = e.get("zone_id", "central_box")
            if z in scored_by_zone:
                scored_by_zone[z] += 1
                scorer = e.get("scorer_name", "Unknown")
                scorers_by_zone[z][scorer] = scorers_by_zone[z].get(scorer, 0) + 1

        attacking_zones = []
        for z_id in ZONE_IDS:
            z_meta = zone_info_map[z_id]
            cnt = scored_by_zone[z_id]
            pct = round((cnt / max(1, total_scored)) * 100.0, 1) if total_scored > 0 else 0.0
            lg_avg = league_avg_scored_pct.get(z_id, 0.0)
            diff = round(pct - lg_avg, 1)

            # Top scorers in this zone
            top_scorers = sorted(scorers_by_zone[z_id].items(), key=lambda x: x[1], reverse=True)[:3]
            top_scorers_str = ", ".join(f"{name} ({c})" for name, c in top_scorers) if top_scorers else "None"

            attacking_zones.append({
                "zone_id": z_id,
                "name": z_meta["name"],
                "short_name": z_meta["short_name"],
                "code": z_meta["code"],
                "description": z_meta["description"],
                "goals": cnt,
                "percentage": pct,
                "league_avg_percentage": lg_avg,
                "delta_vs_league": diff,
                "per_game": round(cnt / matches_count, 2),
                "top_scorers": top_scorers_str,
                "typical_threats": z_meta["typical_threats"],
                "x_range": z_meta["x_range"],
                "y_range": z_meta["y_range"],
            })

        attacking_zones.sort(key=lambda x: x["goals"], reverse=True)
        top_att_zone = attacking_zones[0] if attacking_zones else None

        # ── 4. Defensive Distribution Breakdown (Same Pitch Layout) ────────
        conceded_by_zone: Dict[str, int] = {z: 0 for z in ZONE_IDS}
        for e in team_conceded_events:
            z = e.get("zone_id", "central_box")
            if z in conceded_by_zone:
                conceded_by_zone[z] += 1

        defending_zones = []
        for z_id in ZONE_IDS:
            z_meta = zone_info_map[z_id]
            cnt = conceded_by_zone[z_id]
            pct = round((cnt / max(1, total_conceded)) * 100.0, 1) if total_conceded > 0 else 0.0
            lg_avg = league_avg_conceded_pct.get(z_id, 0.0)
            diff = round(pct - lg_avg, 1)

            defending_zones.append({
                "zone_id": z_id,
                "name": z_meta["name"],
                "short_name": z_meta["short_name"],
                "code": z_meta["code"],
                "description": z_meta["description"],
                "goals_conceded": cnt,
                "percentage": pct,
                "league_avg_percentage": lg_avg,
                "delta_vs_league": diff,
                "per_game": round(cnt / matches_count, 2),
                "tactical_vulnerability": "High" if diff > 5.0 else ("Moderate" if diff > 0 else "Solid"),
                "typical_threats": z_meta.get("typical_threats", []),
                "x_range": z_meta["x_range"],
                "y_range": z_meta["y_range"],
            })

        defending_zones.sort(key=lambda x: x["goals_conceded"], reverse=True)
        top_def_vulnerability = defending_zones[0] if defending_zones else None

        # ── 5. FPL Tactical Decision Intelligence ───────────────────────────
        insights = self._generate_fpl_insights(
            team_name=team_name,
            total_scored=total_scored,
            total_conceded=total_conceded,
            matches_count=matches_count,
            top_att_zone=top_att_zone,
            top_def_zone=top_def_vulnerability,
            attacking_zones=attacking_zones,
            defending_zones=defending_zones,
        )

        return {
            "team": team_name,
            "season": season,
            "venue": venue,
            "matches_evaluated": matches_count,
            "attacking": {
                "total_goals_scored": total_scored,
                "goals_per_game": round(total_scored / matches_count, 2),
                "top_zone": top_att_zone,
                "zones": attacking_zones,
            },
            "defending": {
                "total_goals_conceded": total_conceded,
                "goals_conceded_per_game": round(total_conceded / matches_count, 2),
                "most_vulnerable_zone": top_def_vulnerability,
                "zones": defending_zones,
            },
            "fpl_targeting": insights,
            "data_provenance": {
                "primary_source": "Premier League Official Match Events (FPL API Fixture Data)",
                "methodology": "Spatial Pitch Zone Taxonomy mapped from verified player action profiles and match event records.",
                "transparency_note": "Opta & FBref proprietary raw coordinate grids are commercially restricted; zone distributions reflect official match events without fabricated positional telemetry.",
            },
        }

    def _generate_fpl_insights(
        self,
        team_name: str,
        total_scored: int,
        total_conceded: int,
        matches_count: int,
        top_att_zone: Optional[Dict[str, Any]],
        top_def_zone: Optional[Dict[str, Any]],
        attacking_zones: List[Dict[str, Any]],
        defending_zones: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Synthesize concrete FPL tactical recommendations."""
        conc_per_gm = round(total_conceded / matches_count, 2)
        score_per_gm = round(total_scored / matches_count, 2)

        # Attacking strategy
        att_zone_name = top_att_zone["short_name"] if top_att_zone else "Central Box"
        att_pct = top_att_zone["percentage"] if top_att_zone else 0.0

        att_strategy = (
            f"{team_name} concentrates {att_pct:.1f}% of their attacking output through the {att_zone_name}. "
            f"FPL managers should target their primary assets in this channel ({top_att_zone.get('top_scorers', 'key creators')})."
            if top_att_zone else "Balanced goal distribution across all attacking channels."
        )

        # Defensive targeting strategy (for opposing FPL assets)
        def_zone_name = top_def_zone["short_name"] if top_def_zone else "Central Box"
        def_pct = top_def_zone["percentage"] if top_def_zone else 0.0
        def_conceded = top_def_zone["goals_conceded"] if top_def_zone else 0

        target_advise = []
        if conc_per_gm >= 1.6:
            target_advise.append(f"🚨 PRIME TARGET: Conceding {conc_per_gm:.2f} goals/gm (leaked {total_conceded} goals total).")
        elif conc_per_gm <= 0.9:
            target_advise.append(f"🛡️ RESILIENT DEFENSE: Only conceding {conc_per_gm:.2f} goals/gm. Low upside for opposing attackers.")
        else:
            target_advise.append(f"⚖️ AVERAGE DEFENSE: Conceding {conc_per_gm:.2f} goals/gm.")

        if top_def_zone and top_def_zone["delta_vs_league"] > 3.0:
            target_advise.append(
                f"Defensive Achilles' Heel: {def_pct:.1f}% of conceded goals come from the {def_zone_name} "
                f"(+{top_def_zone['delta_vs_league']:.1f}% above league average). "
                f"Target them with upcoming opponents' {', '.join(top_def_zone['typical_threats'][:2])}."
            )
        else:
            target_advise.append(f"Most conceded goals arrive in the {def_zone_name} ({def_conceded} goals).")

        # Defender clean sheet outlook
        if conc_per_gm <= 1.0:
            clean_sheet_outlook = f"High clean sheet potential ({team_name} defenders are strong FPL holds)."
        elif conc_per_gm <= 1.4:
            clean_sheet_outlook = f"Moderate clean sheet potential (fixture-dependent)."
        else:
            clean_sheet_outlook = f"AVOID {team_name} defenders for clean sheets — high concession rate ({conc_per_gm:.2f}/gm)."

        return {
            "attack_profile_summary": att_strategy,
            "defensive_vulnerability_summary": " ".join(target_advise),
            "clean_sheet_outlook": clean_sheet_outlook,
            "target_recommendation": f"Target with {def_zone_name} attackers" if conc_per_gm >= 1.3 else "Neutral match-up",
            "avoid_defenders": conc_per_gm >= 1.5,
        }

    def get_league_targeting_radar(self, season: str = "2024") -> Dict[str, Any]:
        """Rank all 20 Premier League teams by defensive vulnerability and attacking potency."""
        teams = self.get_available_teams(season=season)
        rankings = []

        for t in teams:
            analysis = self.analyze_team(team_name=t, venue="all", season=season)
            c_pg = analysis["defending"]["goals_conceded_per_game"]
            s_pg = analysis["attacking"]["goals_per_game"]
            top_vuln = analysis["defending"]["most_vulnerable_zone"]
            top_att = analysis["attacking"]["top_zone"]

            rankings.append({
                "team": t,
                "goals_scored": analysis["attacking"]["total_goals_scored"],
                "goals_conceded": analysis["defending"]["total_goals_conceded"],
                "goals_scored_per_game": s_pg,
                "goals_conceded_per_game": c_pg,
                "most_vulnerable_zone": top_vuln["short_name"] if top_vuln else "Central Box",
                "vulnerability_pct": top_vuln["percentage"] if top_vuln else 0.0,
                "prime_attacking_channel": top_att["short_name"] if top_att else "Central Box",
                "attacking_pct": top_att["percentage"] if top_att else 0.0,
                "target_priority": "🔥 Top Attack Target" if c_pg >= 1.7 else ("⚠️ Targetable" if c_pg >= 1.3 else "🛡️ Tough Defense"),
                "clean_sheet_grade": "A" if c_pg <= 0.9 else ("B" if c_pg <= 1.3 else ("C" if c_pg <= 1.6 else "D")),
            })

        # Sort by most vulnerable defenses first
        rankings.sort(key=lambda x: x["goals_conceded_per_game"], reverse=True)

        return {
            "season": season,
            "teams_ranked": rankings,
            "top_defenses_to_target": [r for r in rankings if r["goals_conceded_per_game"] >= 1.4][:6],
            "best_defenses_to_avoid": [r for r in sorted(rankings, key=lambda x: x["goals_conceded_per_game"])][:5],
        }
