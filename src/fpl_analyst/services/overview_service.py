"""Service for gameweek overview metadata, deadline alerts, and fixture difficulty matrices."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple
import pandas as pd

logger = logging.getLogger(__name__)


class OverviewService:
    """Coordinates gameweek overview cards and club Fixture Difficulty Rating (FDR) matrices."""

    def get_gameweek_overview(self, service: Any, gameweek: int) -> dict:
        """Top-level gameweek summary with countdown, fixture details, and active model info."""
        cache_key = f"{gameweek}_{service.active_model_name}"
        if cache_key in service._overview_cache:
            service._record_cache_hit("overview", cache_key)
            return service._overview_cache[cache_key]

        service._record_cache_miss("overview", cache_key)
        service.load_data()
        gw_row = service.gameweeks_df[service.gameweeks_df["id"] == gameweek]
        if gw_row.empty:
            gw_row = service.gameweeks_df.iloc[[0]]

        row = gw_row.iloc[0].to_dict()
        deadline = row.get("deadline_time")

        gw_fixtures = service.fixtures_df[service.fixtures_df["event"] == gameweek]
        fixture_count = len(gw_fixtures)

        preds = service.compute_predictions(gameweek)
        avg_xp = round(float(preds["predicted_points"].mean()), 2) if not preds.empty else 3.5

        model_info = service.get_active_model_info()
        actual_model_arch = preds.attrs.get("model_used") if hasattr(preds, "attrs") else model_info["model_architecture"]
        actual_model_name = preds.attrs.get("model_name") if hasattr(preds, "attrs") else model_info["model_name"]
        model_error = preds.attrs.get("fallback_warning") or model_info.get("error")

        alerts = []
        if fixture_count == 0:
            alerts.append(f"Blank Gameweek: No Premier League fixtures scheduled for GW{gameweek}.")
        elif fixture_count < 10:
            alerts.append(f"Reduced Schedule: Only {fixture_count} fixtures in GW{gameweek}.")
        elif fixture_count > 10:
            alerts.append(f"Double Gameweek: {fixture_count} fixtures scheduled in GW{gameweek}!")
        else:
            alerts.append(f"Standard 10-fixture schedule for GW{gameweek}.")

        big_matches = []
        if not gw_fixtures.empty:
            for _, fix in gw_fixtures.head(3).iterrows():
                h_match = service.teams_df[service.teams_df["id"] == fix["team_h"]]
                a_match = service.teams_df[service.teams_df["id"] == fix["team_a"]]
                h_name = h_match["short_name"].iloc[0] if not h_match.empty else str(fix["team_h"])
                a_name = a_match["short_name"].iloc[0] if not a_match.empty else str(fix["team_a"])
                big_matches.append(f"{h_name} vs {a_name}")

        overview_res = {
            "gameweek": gameweek,
            "name": row.get("name", f"Gameweek {gameweek}"),
            "deadline_time": deadline,
            "is_current": bool(row.get("is_current", False)),
            "is_next": bool(row.get("is_next", False)),
            "finished": bool(row.get("finished", False)),
            "fixture_count": fixture_count,
            "avg_predicted_points": avg_xp,
            "highest_score": row.get("highest_score"),
            "average_entry_score": row.get("average_entry_score"),
            "alerts": alerts,
            "sample_fixtures": big_matches,
            "model_architecture": actual_model_arch or model_info["model_architecture"],
            "model_name": actual_model_name or model_info["model_name"],
            "model_version": model_info.get("version", "production"),
            "is_model_loaded": model_info.get("is_loaded", False),
            "model_error": model_error,
        }
        service._overview_cache[cache_key] = overview_res
        return overview_res

    def get_fdr_matrix(self, service: Any, start_gw: Optional[int] = None, count: int = 5) -> dict:
        """Fixture Difficulty Rating (FDR) run across the next N gameweeks for all 20 clubs."""
        start = start_gw or service.determine_target_gameweek()
        cache_key = (start, count)
        if cache_key in service._fdr_cache:
            service._record_cache_hit("fdr", cache_key)
            return service._fdr_cache[cache_key]

        service._record_cache_miss("fdr", cache_key)
        service.load_data()
        end_gw = min(38, start + count - 1)
        target_gws = list(range(start, end_gw + 1))

        teams = service.teams_df.copy() if service.teams_df is not None else pd.DataFrame()
        fixtures = service.fixtures_df.copy() if service.fixtures_df is not None else pd.DataFrame()

        def _clean_text(val: Any, fallback: str) -> str:
            if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
                return fallback
            text = str(val).strip()
            return text if text else fallback

        team_runs = []
        for _, t in teams.iterrows():
            tid = int(t["id"])
            team_name = _clean_text(t.get("name"), f"Team {tid}")
            short_fallback = team_name[:3].upper() if team_name else str(tid)
            short_name = _clean_text(t.get("short_name"), short_fallback)

            t_fixtures = []
            diffs = []
            for gw in target_gws:
                matches = (
                    fixtures[
                        (fixtures["event"] == gw) & ((fixtures["team_h"] == tid) | (fixtures["team_a"] == tid))
                    ]
                    if not fixtures.empty
                    else pd.DataFrame()
                )
                if not matches.empty:
                    for _, fix_row in matches.iterrows():
                        is_home = bool(fix_row["team_h"] == tid)
                        opp_id = int(fix_row["team_a"] if is_home else fix_row["team_h"])
                        opp_team_row = teams[teams["id"] == opp_id]
                        if not opp_team_row.empty:
                            opp_name = _clean_text(opp_team_row.iloc[0].get("name"), str(opp_id))
                            opp_short = _clean_text(opp_team_row.iloc[0].get("short_name"), opp_name[:3].upper())
                        else:
                            opp_short = str(opp_id)
                        raw_diff = fix_row["team_h_difficulty"] if is_home else fix_row["team_a_difficulty"]
                        diff = int(raw_diff) if pd.notna(raw_diff) else 3
                        venue = "H" if is_home else "A"
                        label = f"{opp_short} ({venue})"
                        t_fixtures.append({
                            "gameweek": gw,
                            "opponent_id": opp_id,
                            "opponent_short": opp_short,
                            "is_home": is_home,
                            "difficulty": diff,
                            "display": label,
                        })
                        diffs.append(diff)
                else:
                    t_fixtures.append({
                        "gameweek": gw,
                        "opponent_id": None,
                        "opponent_short": "BLANK",
                        "is_home": False,
                        "difficulty": 0,
                        "display": "BLANK",
                    })

            avg_fdr = round(float(pd.Series(diffs).mean()), 2) if diffs else 3.0
            team_runs.append({
                "team_id": tid,
                "team_name": team_name,
                "short_name": short_name,
                "team_short": short_name,
                "avg_difficulty": avg_fdr,
                "avg_fdr": avg_fdr,
                "fixtures": t_fixtures,
            })

        team_runs.sort(key=lambda x: x["avg_fdr"])
        matrix_res = {
            "gameweeks": target_gws,
            "teams": team_runs,
            "easiest_teams": team_runs[:5],
            "hardest_teams": team_runs[-5:][::-1],
        }
        service._fdr_cache[cache_key] = matrix_res
        return matrix_res
