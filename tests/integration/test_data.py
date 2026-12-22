"""Unit tests for data collection, caching, and FPL API parsing."""

import time
import pytest
import pandas as pd
from unittest.mock import patch, MagicMock

from fpl_analyst.storage.caching import FileCache
from fpl_analyst.ingestion import FPLClient


class TestFileCache:
    """Test JSON file caching logic, TTL expiry, and clearing."""

    def test_set_and_get(self, tmp_path):
        cache = FileCache(cache_dir=str(tmp_path), ttl_seconds=3600)
        cache.set("test_key", {"data": [1, 2, 3]})
        result = cache.get("test_key")
        assert result == {"data": [1, 2, 3]}

    def test_expired_cache(self, tmp_path):
        cache = FileCache(cache_dir=str(tmp_path), ttl_seconds=0)  # expires immediately
        cache.set("test_key", {"data": "value"})
        time.sleep(0.05)
        result = cache.get("test_key")
        assert result is None

    def test_missing_key(self, tmp_path):
        cache = FileCache(cache_dir=str(tmp_path), ttl_seconds=3600)
        assert cache.get("nonexistent_key") is None

    def test_clear(self, tmp_path):
        cache = FileCache(cache_dir=str(tmp_path), ttl_seconds=3600)
        cache.set("k1", "v1")
        cache.set("k2", "v2")
        cache.clear()
        assert cache.get("k1") is None
        assert cache.get("k2") is None


class TestFPLClient:
    """Test official FPL API client response parsing and DataFrame transformation."""

    @patch.object(FPLClient, "_get")
    def test_get_players_returns_dataframe(self, mock_get):
        mock_get.return_value = {
            "elements": [
                {
                    "id": 1,
                    "web_name": "Salah",
                    "team": 10,
                    "element_type": 3,
                    "now_cost": 130,
                    "selected_by_percent": "45.2",
                    "status": "a",
                    "chance_of_playing_next_round": 100,
                    "news": "",
                    "form": "8.5",
                    "points_per_game": "7.2",
                    "total_points": 150,
                    "minutes": 900,
                    "goals_scored": 10,
                    "assists": 5,
                    "clean_sheets": 2,
                    "ict_index": "120.5",
                    "influence": "400.3",
                    "creativity": "350.1",
                    "threat": "500.7",
                    "ep_next": "6.5",
                    "ep_this": "6.2",
                    "transfers_in_event": 50000,
                    "transfers_out_event": 10000,
                }
            ],
            "teams": [
                {
                    "id": 10,
                    "name": "Liverpool",
                    "short_name": "LIV",
                    "strength": 5,
                    "strength_overall_home": 1300,
                    "strength_overall_away": 1280,
                    "strength_attack_home": 1350,
                    "strength_attack_away": 1320,
                    "strength_defence_home": 1300,
                    "strength_defence_away": 1250,
                }
            ],
            "events": [],
        }

        client = FPLClient(cache=None)
        players = client.get_players()

        assert isinstance(players, pd.DataFrame)
        assert len(players) == 1
        assert players.iloc[0]["web_name"] == "Salah"
        assert players.iloc[0]["position"] == "MID"
        assert players.iloc[0]["team_name"] == "Liverpool"

    @patch.object(FPLClient, "_get")
    def test_get_teams_returns_dataframe(self, mock_get):
        mock_get.return_value = {
            "elements": [],
            "events": [],
            "teams": [
                {
                    "id": 1,
                    "name": "Arsenal",
                    "short_name": "ARS",
                    "strength": 5,
                    "strength_overall_home": 1300,
                    "strength_overall_away": 1280,
                    "strength_attack_home": 1350,
                    "strength_attack_away": 1320,
                    "strength_defence_home": 1300,
                    "strength_defence_away": 1250,
                }
            ],
        }

        client = FPLClient(cache=None)
        teams = client.get_teams()
        assert isinstance(teams, pd.DataFrame)
        assert len(teams) == 1
        assert teams.iloc[0]["name"] == "Arsenal"

    @patch.object(FPLClient, "_get")
    def test_manager_endpoints(self, mock_get):
        mock_get.return_value = {
            "id": 1,
            "player_first_name": "John",
            "player_last_name": "Doe",
            "name": "Champions FC",
            "summary_overall_points": 500,
            "summary_overall_rank": 1000,
            "last_deadline_bank": 15,
            "last_deadline_value": 1020,
            "current_event": 10,
            "picks": [
                {"element": 1, "position": 1, "is_captain": True, "is_vice_captain": False, "multiplier": 2}
            ],
        }

        client = FPLClient(cache=None)
        info = client.get_manager_info(1)
        assert info["name"] == "Champions FC"
        assert info["player_first_name"] == "John"

        picks = client.get_manager_picks(1, 10)
        assert len(picks["picks"]) == 1
        assert picks["picks"][0]["is_captain"] is True
