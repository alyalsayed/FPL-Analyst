"""Regression tests for Gameweek synchronization and Expected Points (xP) reliability."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from fpl_analyst.api.schemas import SimulateTransferRequest
from fpl_analyst.ml.features import FEATURE_COLUMNS, TARGET_COLUMN, build_features
from fpl_analyst.ml.validators import validate_features_df
from fpl_analyst.services.fpl_service import FPLService


class TestGameweekSynchronization:
    """Ensure selected gameweek propagates across views, schemas, services, and caches."""

    def test_no_hardcoded_gw15_in_streamlit_app(self):
        app_path = Path(__file__).resolve().parents[2] / "src" / "fpl_analyst" / "app" / "streamlit_app.py"
        content = app_path.read_text(encoding="utf-8")
        assert "current_or_next_gw = 15" not in content
        assert 'st.sidebar.selectbox(\n    "Select Gameweek"' not in content
        assert "resolve_current_gameweek" in content
        assert "render_goal_distribution_view(selected_gw)" in content
        assert "render_injuries_view(selected_gw)" in content
        assert "render_model_lab_view(selected_gw)" in content

    def test_model_lab_auto_window_and_title(self):
        lab_path = Path(__file__).resolve().parents[2] / "src" / "fpl_analyst" / "app" / "views" / "model_lab.py"
        content = lab_path.read_text(encoding="utf-8")
        assert 'st.slider(\n            "Completed Gameweek Historical Window"' not in content
        assert "AI Machine Learning Model Lab (GW{selected_gw})" in content

    def test_resolve_current_gameweek_status_deadlines_and_edge_cases(self):
        from datetime import datetime, timezone
        from fpl_analyst.utils.helpers import resolve_current_gameweek

        now = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
        events = [
            {"id": 14, "is_current": True, "is_next": False, "finished": True, "deadline_time": "2026-12-05T11:00:00Z"},
            {"id": 15, "is_current": False, "is_next": True, "finished": False, "deadline_time": "2026-12-12T13:30:00Z"},
            {"id": 16, "is_current": False, "is_next": False, "finished": False, "deadline_time": "2026-12-19T11:00:00Z"},
        ]
        # Stale cache where GW15 deadline already passed -> automatically selects GW16
        assert resolve_current_gameweek(events, now=now) == 16

        # Before GW15 deadline -> selects GW15
        before_gw15 = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)
        assert resolve_current_gameweek(events, now=before_gw15) == 15

        # End of season (all finished) -> selects last GW
        all_done = [
            {"id": 37, "is_current": False, "is_next": False, "finished": True, "deadline_time": "2027-05-10T11:00:00Z"},
            {"id": 38, "is_current": True, "is_next": False, "finished": True, "deadline_time": "2027-05-18T11:00:00Z"},
        ]
        assert resolve_current_gameweek(all_done, now=now) == 38

        # API failure / empty / None -> safe fallback to 1
        assert resolve_current_gameweek([], now=now) == 1
        assert resolve_current_gameweek(None, now=now) == 1

    def test_simulate_transfer_request_gw_defaults_to_none(self):
        req = SimulateTransferRequest(
            current_squad=[1, 2, 3],
            transfers_out=[1],
            transfers_in=[4],
        )
        assert req.gameweek is None

    def test_service_caches_are_gw_isolated(self):
        svc = FPLService()
        svc.players_df = pd.DataFrame({
            "id": [1, 2],
            "web_name": ["Haaland", "InjuredStar"],
            "team_id": [1, 2],
            "team_name": ["Man City", "Arsenal"],
            "position": ["FWD", "MID"],
            "now_cost": [150, 100],
            "selected_by_percent": [70.0, 20.0],
            "status": ["a", "i"],
            "chance_of_playing_next_round": [100.0, 0.0],
            "news": ["", "Knee injury"],
            "form": [8.0, 0.0],
            "points_per_game": [7.5, 5.0],
            "total_points": [95, 50],
            "minutes": [900, 500],
            "goals_scored": [10, 4],
            "assists": [2, 2],
            "clean_sheets": [0, 2],
            "ict_index": [100.0, 50.0],
            "influence": [300.0, 150.0],
            "creativity": [150.0, 150.0],
            "threat": [500.0, 150.0],
            "transfers_in_event": [10000, 0],
            "transfers_out_event": [1000, 20000],
        })
        svc.teams_df = pd.DataFrame({
            "id": [1, 2, 3, 4],
            "name": ["Man City", "Arsenal", "Burnley", "Liverpool"],
            "short_name": ["MCI", "ARS", "BUR", "LIV"],
            "strength": [5, 5, 2, 5],
            "strength_overall_home": [5, 5, 2, 5],
            "strength_overall_away": [5, 5, 2, 5],
            "strength_attack_home": [0, 0, 0, 0],
            "strength_attack_away": [0, 0, 0, 0],
            "strength_defence_home": [0, 0, 0, 0],
            "strength_defence_away": [0, 0, 0, 0],
        })
        svc.gameweeks_df = pd.DataFrame({
            "id": [14, 15, 16],
            "name": ["Gameweek 14", "Gameweek 15", "Gameweek 16"],
            "deadline_time": ["2026-12-01T18:30:00Z", "2026-12-08T18:30:00Z", "2026-12-15T18:30:00Z"],
            "is_current": [True, False, False],
            "is_next": [False, True, False],
            "finished": [True, False, False],
            "highest_score": [100, None, None],
            "average_entry_score": [50, None, None],
        })
        svc.fixtures_df = pd.DataFrame({
            "id": [1, 2, 3, 4],
            "event": [15, 15, 16, 16],
            "team_h": [1, 2, 3, 4],
            "team_a": [3, 4, 1, 2],
            "team_h_difficulty": [2, 4, 2, 4],
            "team_a_difficulty": [5, 4, 2, 5],
            "finished": [False, False, False, False],
        })
        svc.history_dict = {
            1: pd.DataFrame({
                "round": [13, 14],
                "total_points": [9, 7],
                "minutes": [90, 90],
                "goals_scored": [1, 1],
                "assists": [0, 0],
                "clean_sheets": [0, 0],
                "goals_conceded": [1, 0],
                "bonus": [2, 1],
                "bps": [30, 28],
                "influence": [40, 35],
                "creativity": [15, 10],
                "threat": [60, 55],
                "ict_index": [11.5, 10.0],
                "value": [150, 150],
                "selected": [8000000, 8100000],
                "transfers_in": [10000, 12000],
                "transfers_out": [2000, 1500],
                "opponent_team": [3, 4],
                "was_home": [True, False],
            }),
            2: pd.DataFrame({
                "round": [13, 14],
                "total_points": [8, 6],
                "minutes": [90, 90],
                "goals_scored": [1, 0],
                "assists": [0, 1],
                "clean_sheets": [0, 1],
                "goals_conceded": [1, 0],
                "bonus": [2, 0],
                "bps": [25, 22],
                "influence": [30, 25],
                "creativity": [25, 20],
                "threat": [35, 30],
                "ict_index": [9.0, 7.5],
                "value": [100, 100],
                "selected": [2000000, 2000000],
                "transfers_in": [5000, 4000],
                "transfers_out": [1000, 2000],
                "opponent_team": [3, 4],
                "was_home": [True, False],
            }),
        }
        svc._checked_history_gw = {1: 14, 2: 14}
        svc.understat_df = pd.DataFrame(columns=["id", "xG", "xA", "npxG", "shots", "key_passes", "time"])

        ov15 = svc.get_gameweek_overview(15)
        ov16 = svc.get_gameweek_overview(16)
        assert ov15["gameweek"] == 15
        assert ov16["gameweek"] == 16
        assert ov15["deadline_time"] != ov16["deadline_time"]

        inj15 = svc.get_injury_alerts(gameweek=15)
        inj16 = svc.get_injury_alerts(gameweek=16)
        assert inj15["gameweek"] == 15
        assert inj16["gameweek"] == 16

        preds15 = svc.compute_predictions(15)
        preds16 = svc.compute_predictions(16)
        assert (preds15["gameweek"] == 15).all()
        assert (preds16["gameweek"] == 16).all()
        # Home/away flipped between GW15 and GW16 for team 1
        h15 = preds15[preds15["player_id"] == 1].iloc[0]
        h16 = preds16[preds16["player_id"] == 1].iloc[0]
        assert h15["is_home_next"] == 1.0
        assert h16["is_home_next"] == 0.0


class TestExpectedPointsReliability:
    """Ensure target construction, anti-leakage, history freshness, and availability scaling work."""

    def test_validate_features_preserves_target_nan(self):
        df = pd.DataFrame({
            "form_3gw": [5.0, np.nan],
            "price": [10.0, 5.0],
            TARGET_COLUMN: [8.0, np.nan],
        })
        validated = validate_features_df(df)
        assert pd.isna(validated.loc[1, TARGET_COLUMN])
        assert validated.loc[0, TARGET_COLUMN] == 8.0
        assert not pd.isna(validated.loc[1, "form_3gw"])

    def test_historical_features_do_not_leak_current_snapshot(self):
        players_df = pd.DataFrame({
            "id": [1],
            "web_name": ["StarPlayer"],
            "team_id": [1],
            "team_name": ["Man City"],
            "position": ["FWD"],
            "now_cost": [160],  # Current price 16.0m
            "selected_by_percent": [80.0],
            "status": ["i"],  # Currently injured in GW15!
            "chance_of_playing_next_round": [0.0],
            "news": ["Injured in GW15"],
            "form": [0.0],
            "points_per_game": [7.0],
            "total_points": [70],
            "minutes": [900],  # Future total minutes
            "goals_scored": [8],
            "assists": [2],
            "clean_sheets": [0],
            "ict_index": [90.0],
            "influence": [250.0],
            "creativity": [100.0],
            "threat": [400.0],
            "transfers_in_event": [0],
            "transfers_out_event": [500000],
        })
        history_dict = {
            1: pd.DataFrame({
                "round": [1, 2, 3],
                "total_points": [6, 9, 12],
                "minutes": [90, 90, 90],
                "goals_scored": [1, 1, 2],
                "assists": [0, 1, 0],
                "clean_sheets": [0, 0, 0],
                "goals_conceded": [1, 0, 1],
                "bonus": [1, 2, 3],
                "bps": [25, 35, 42],
                "influence": [30, 40, 55],
                "creativity": [10, 15, 20],
                "threat": [45, 55, 70],
                "ict_index": [8.5, 11.0, 14.5],
                "value": [140, 142, 145],  # Historical price 14.2m at GW2
                "selected": [4000000, 4500000, 8000000],
                "transfers_in": [100000, 200000, 300000],
                "transfers_out": [10000, 20000, 30000],
                "opponent_team": [2, 3, 4],
                "was_home": [True, False, True],
            })
        }
        teams_df = pd.DataFrame({
            "id": [1, 2, 3, 4],
            "name": ["Man City", "A", "B", "C"],
            "short_name": ["MCI", "A", "B", "C"],
            "strength": [5, 3, 3, 3],
            "strength_overall_home": [5, 3, 3, 3],
            "strength_overall_away": [5, 3, 3, 3],
            "strength_attack_home": [0, 0, 0, 0],
            "strength_attack_away": [0, 0, 0, 0],
            "strength_defence_home": [0, 0, 0, 0],
            "strength_defence_away": [0, 0, 0, 0],
        })
        fixtures_df = pd.DataFrame({
            "id": [1, 2],
            "event": [3, 4],
            "team_h": [1, 1],
            "team_a": [4, 2],
            "team_h_difficulty": [2, 3],
            "team_a_difficulty": [4, 3],
        })
        understat_df = pd.DataFrame(columns=["id", "xG", "xA", "npxG", "shots", "key_passes", "time"])

        # Historical GW3: player was fit and priced at 14.2m in GW2
        hist_feat = build_features(players_df, history_dict, fixtures_df, teams_df, understat_df, target_gameweek=3)
        row = hist_feat.iloc[0]
        assert row["availability"] == 1.0  # Must NOT leak GW15 status='i'
        assert abs(row["price"] - 14.2) < 1e-6  # Must use GW2 value=142
        assert row["target_points"] == 12.0
        assert row["team_strength_attack"] > 0.0  # Fallback to overall strength

        # Future GW4: player is now injured (status='i', chance=0)
        fut_feat = build_features(players_df, history_dict, fixtures_df, teams_df, understat_df, target_gameweek=4)
        fut_row = fut_feat.iloc[0]
        assert fut_row["availability"] == 0.0
        assert pd.isna(fut_row["target_points"])

    def test_stale_histories_are_refreshed(self):
        svc = FPLService()
        svc.players_df = pd.DataFrame({"id": [1], "total_points": [50]})
        svc.gameweeks_df = pd.DataFrame({"id": [10, 14], "finished": [True, True]})
        svc.history_dict = {
            1: pd.DataFrame({"round": [1, 2, 10], "total_points": [2, 5, 8], "minutes": [90, 90, 90]})
        }
        svc.fpl_client = MagicMock()
        svc.fpl_client.get_all_player_histories.return_value = {
            1: pd.DataFrame({"round": [1, 2, 10, 14], "total_points": [2, 5, 8, 11], "minutes": [90, 90, 90, 90]})
        }
        svc.save_player_histories_to_db = MagicMock()

        svc.get_histories_for_players([1])
        svc.fpl_client.get_all_player_histories.assert_called_once_with([1])
        assert int(svc.history_dict[1]["round"].max()) == 14

    def test_unavailable_players_receive_zero_xp(self):
        svc = FPLService()
        svc.players_df = pd.DataFrame({
            "id": [1, 2],
            "web_name": ["FitHaaland", "InjuredPlayer"],
            "team_id": [1, 2],
            "team_name": ["Man City", "Arsenal"],
            "position": ["FWD", "MID"],
            "now_cost": [150, 90],
            "selected_by_percent": [70.0, 20.0],
            "status": ["a", "i"],
            "chance_of_playing_next_round": [100.0, 0.0],
            "news": ["", "Out for season"],
            "form": [8.0, 7.0],
            "points_per_game": [8.0, 7.0],
            "total_points": [95, 80],
            "minutes": [900, 850],
            "goals_scored": [10, 6],
            "assists": [2, 4],
            "clean_sheets": [0, 3],
            "ict_index": [100.0, 90.0],
            "influence": [300.0, 250.0],
            "creativity": [150.0, 200.0],
            "threat": [500.0, 300.0],
            "transfers_in_event": [10000, 0],
            "transfers_out_event": [1000, 50000],
        })
        svc.teams_df = pd.DataFrame({
            "id": [1, 2, 3, 4],
            "name": ["Man City", "Arsenal", "Burnley", "Wolves"],
            "short_name": ["MCI", "ARS", "BUR", "WOL"],
            "strength": [5, 5, 2, 2],
            "strength_overall_home": [5, 5, 2, 2],
            "strength_overall_away": [5, 5, 2, 2],
            "strength_attack_home": [1350, 1320, 1050, 1050],
            "strength_attack_away": [1320, 1300, 1020, 1020],
            "strength_defence_home": [1320, 1310, 1040, 1040],
            "strength_defence_away": [1290, 1280, 1010, 1010],
        })
        svc.gameweeks_df = pd.DataFrame({"id": [14, 15], "finished": [True, False], "is_next": [False, True]})
        svc.fixtures_df = pd.DataFrame({
            "id": [1, 2],
            "event": [15, 15],
            "team_h": [1, 2],
            "team_a": [3, 4],
            "team_h_difficulty": [2, 2],
            "team_a_difficulty": [5, 5],
        })
        svc.history_dict = {
            1: pd.DataFrame({
                "round": [12, 13, 14],
                "total_points": [8, 9, 7],
                "minutes": [90, 90, 90],
                "goals_scored": [1, 1, 1],
                "assists": [0, 0, 0],
                "clean_sheets": [0, 0, 0],
                "goals_conceded": [1, 0, 1],
                "bonus": [2, 3, 1],
                "bps": [30, 35, 25],
                "influence": [40, 45, 35],
                "creativity": [10, 15, 10],
                "threat": [60, 65, 50],
                "ict_index": [11.0, 12.5, 9.5],
                "value": [150, 150, 150],
                "selected": [8000000, 8100000, 8200000],
                "transfers_in": [10000, 12000, 15000],
                "transfers_out": [2000, 1500, 1000],
                "opponent_team": [3, 4, 3],
                "was_home": [True, False, True],
            }),
            2: pd.DataFrame({
                "round": [12, 13, 14],
                "total_points": [10, 8, 9],
                "minutes": [90, 90, 90],
                "goals_scored": [1, 1, 1],
                "assists": [1, 0, 1],
                "clean_sheets": [1, 0, 1],
                "goals_conceded": [0, 1, 0],
                "bonus": [3, 2, 2],
                "bps": [38, 30, 32],
                "influence": [45, 35, 40],
                "creativity": [35, 30, 35],
                "threat": [50, 40, 45],
                "ict_index": [13.0, 10.5, 12.0],
                "value": [90, 90, 90],
                "selected": [2000000, 2100000, 2200000],
                "transfers_in": [20000, 25000, 30000],
                "transfers_out": [1000, 1000, 1000],
                "opponent_team": [3, 4, 3],
                "was_home": [True, False, True],
            }),
        }
        svc._checked_history_gw = {1: 14, 2: 14}
        svc.understat_df = pd.DataFrame(columns=["id", "xG", "xA", "npxG", "shots", "key_passes", "time"])

        preds = svc.compute_predictions(15)
        fit_xp = float(preds[preds["player_id"] == 1]["predicted_points"].iloc[0])
        inj_xp = float(preds[preds["player_id"] == 2]["predicted_points"].iloc[0])
        assert inj_xp == 0.0
        assert fit_xp > inj_xp


class TestPitchHeatmapSvgRendering:
    """Ensure tactical pitch SVG markup is never parsed as a Markdown indented code block."""

    def test_pitch_zone_svg_has_no_blank_or_indented_lines(self):
        from fpl_analyst.app.views.goal_distribution import _render_pitch_zone_svg

        zones = [
            {"zone_id": "left_flank", "goals": 2, "percentage": 20.0, "delta_vs_league": 2.0},
            {"zone_id": "six_yard_box", "goals": 3, "percentage": 30.0, "delta_vs_league": 5.0},
            {"zone_id": "central_box", "goals": 4, "percentage": 40.0, "delta_vs_league": -1.0},
            {"zone_id": "right_flank", "goals": 1, "percentage": 10.0, "delta_vs_league": -3.0},
            {"zone_id": "outside_box", "goals": 0, "percentage": 0.0, "delta_vs_league": -3.0},
            {"zone_id": "set_piece_penalty", "goals": 2, "percentage": 20.0, "delta_vs_league": 0.0},
        ]
        att_html = _render_pitch_zone_svg(zones, total_goals=10, is_attacking=True, team_name="Arsenal")
        def_html = _render_pitch_zone_svg(zones, total_goals=8, is_attacking=False, team_name="Arsenal")

        for html in (att_html, def_html):
            assert "<svg " in html
            assert "</svg>" in html
            lines = html.splitlines()
            assert all(line != "" for line in lines), "Blank lines inside HTML break CommonMark HTML blocks"
            assert all(not line.startswith("    ") for line in lines), "4-space indented lines render as code blocks"

        assert "turfPattern_att" in att_html
        assert "turfPattern_def" in def_html


class TestFdrMatrixTeamFields:
    """Ensure FDR matrix includes short_name/avg_difficulty and handles incomplete team data."""

    def test_fdr_matrix_returns_short_name_and_handles_missing_fields(self):
        svc = FPLService()
        svc.players_df = pd.DataFrame({"id": [1], "total_points": [10]})
        svc.teams_df = pd.DataFrame({
            "id": [1, 2, 3],
            "name": ["Arsenal", "Burnley", None],
            "short_name": ["ARS", None, ""],
        })
        svc.fixtures_df = pd.DataFrame({
            "id": [1, 2],
            "event": [16, 17],
            "team_h": [1, 2],
            "team_a": [2, 3],
            "team_h_difficulty": [2, np.nan],
            "team_a_difficulty": [4, 3],
        })
        svc.gameweeks_df = pd.DataFrame({"id": [16], "is_next": [True], "finished": [False]})

        matrix = svc.get_fdr_matrix(start_gw=16, count=2)
        for group_key in ("teams", "easiest_teams", "hardest_teams"):
            assert len(matrix[group_key]) == 3
            for team in matrix[group_key]:
                assert "short_name" in team and team["short_name"]
                assert "team_short" in team and team["team_short"] == team["short_name"]
                assert "avg_difficulty" in team
                assert "avg_fdr" in team and team["avg_fdr"] == team["avg_difficulty"]
                assert "team_name" in team and team["team_name"]

        burnley = next(t for t in matrix["teams"] if t["team_id"] == 2)
        assert burnley["short_name"] == "BUR"
        team3 = next(t for t in matrix["teams"] if t["team_id"] == 3)
        assert team3["team_name"] == "Team 3"

    def test_render_fixtures_view_with_fdr_data_and_incomplete_dicts(self, monkeypatch):
        from unittest.mock import MagicMock
        import fpl_analyst.app.views.fixtures as fixtures_view

        fake_st = MagicMock()
        fake_st.columns.return_value = (MagicMock(), MagicMock())
        monkeypatch.setattr(fixtures_view, "st", fake_st)
        monkeypatch.setattr(
            fixtures_view,
            "fetch_api",
            lambda *args, **kwargs: {
                "teams": [
                    {
                        "team_id": 1,
                        "team_name": "Arsenal",
                        "short_name": "ARS",
                        "avg_difficulty": 2.4,
                        "fixtures": [{"gameweek": 16, "display": "BUR (H)", "difficulty": 2}],
                    },
                    {
                        # Legacy/incomplete shape missing short_name and avg_difficulty
                        "team_id": 2,
                        "team_name": "Burnley",
                        "team_short": "BUR",
                        "avg_fdr": 3.2,
                        "fixtures": [{"gameweek": 16, "display": "ARS (A)", "difficulty": 4}],
                    },
                ],
                "easiest_teams": [
                    {"team_id": 1, "team_name": "Arsenal", "short_name": "ARS", "avg_difficulty": 2.4},
                    {"team_id": 2, "team_name": "Burnley", "team_short": "BUR", "avg_fdr": 3.2},
                ],
                "hardest_teams": [
                    {"team_id": 2, "team_name": "Burnley", "team_short": "BUR", "avg_fdr": 3.2},
                ],
            },
        )

        # Should not raise KeyError: 'short_name' or 'avg_difficulty'
        fixtures_view.render_fixtures_view(16)
        fake_st.dataframe.assert_called_once()
