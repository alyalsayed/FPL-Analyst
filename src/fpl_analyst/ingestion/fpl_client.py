"""
FPL Analyst — Official FPL API client.

Wraps every public endpoint exposed by ``fantasy.premierleague.com/api``
and returns clean pandas DataFrames ready for downstream analysis.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests

from fpl_analyst.config import get_settings
from fpl_analyst.storage.caching import FileCache

logger = logging.getLogger(__name__)

# FPL element_type → readable position code
POSITION_MAP: Dict[int, str] = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


def _safe_float(value: Any) -> float:
    """Convert *value* to float, returning ``NaN`` for anything un-parseable.

    Handles ``None``, the string ``"None"``, empty strings, and other
    non-numeric sentinels that the FPL API occasionally returns.
    """
    if value is None:
        return np.nan
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if s == "" or s.lower() == "none":
        return np.nan
    try:
        return float(s)
    except (ValueError, TypeError):
        return np.nan


class FPLClient:
    """Client for the official Fantasy Premier League REST API.

    Parameters
    ----------
    base_url : str, optional
        API root URL.  Defaults to the value from application settings.
    cache : FileCache, optional
        File-based cache instance.  When provided, GET responses are
        cached transparently.
    """

    _USER_AGENT = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )

    def __init__(
        self,
        base_url: Optional[str] = None,
        cache: Optional[FileCache] = None,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.FPL_BASE_URL).rstrip("/")
        self.cache = cache if cache is not None else FileCache(cache_dir=settings.CACHE_DIR, ttl_seconds=settings.CACHE_TTL_SECONDS)
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": self._USER_AGENT})

        # Team-ID → team-name lookup (populated lazily)
        self._team_map: Optional[Dict[int, str]] = None

    # ── Low-level GET with cache / retries ────────────────────────────────

    def _get(self, endpoint: str) -> dict:
        """Perform a GET request with caching, retries, and exponential backoff.

        Parameters
        ----------
        endpoint : str
            Relative path appended to ``base_url`` (e.g. ``/bootstrap-static/``).

        Returns
        -------
        dict
            Parsed JSON response.

        Raises
        ------
        requests.HTTPError
            After all retries are exhausted.
        """
        url = f"{self.base_url}{endpoint}"
        cache_key = f"fpl_{endpoint}"

        # Try cache first
        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached

        max_retries = 3
        last_exc: Optional[Exception] = None

        for attempt in range(1, max_retries + 1):
            try:
                logger.debug("GET %s (attempt %d/%d)", url, attempt, max_retries)
                resp = self._session.get(url, timeout=30)
                resp.raise_for_status()
                data = resp.json()

                if self.cache is not None:
                    self.cache.set(cache_key, data)

                return data

            except requests.RequestException as exc:
                last_exc = exc
                wait = 2 ** attempt  # 2, 4, 8 seconds
                logger.warning(
                    "Request to %s failed (attempt %d/%d): %s — retrying in %ds",
                    url,
                    attempt,
                    max_retries,
                    exc,
                    wait,
                )
                time.sleep(wait)

        logger.error("All %d retries exhausted for %s", max_retries, url)
        raise last_exc  # type: ignore[misc]

    # ── Bootstrap-static helpers ──────────────────────────────────────────

    def get_bootstrap_static(self) -> dict:
        """Return the raw ``/bootstrap-static/`` response."""
        return self._get("/bootstrap-static/")

    def _ensure_team_map(self) -> Dict[int, str]:
        """Lazily build and cache the team-id → team-name lookup."""
        if self._team_map is None:
            bs = self.get_bootstrap_static()
            self._team_map = {t["id"]: t["name"] for t in bs.get("teams", [])}
        return self._team_map

    # ── DataFrame endpoints ───────────────────────────────────────────────

    def get_players(self) -> pd.DataFrame:
        """Return a DataFrame of all FPL players (elements).

        Columns
        -------
        id, web_name, team_id, team_name, element_type, position,
        now_cost, selected_by_percent, status,
        chance_of_playing_next_round, news, form, points_per_game,
        total_points, minutes, goals_scored, assists, clean_sheets,
        ict_index, influence, creativity, threat, ep_next, ep_this,
        transfers_in_event, transfers_out_event
        """
        bs = self.get_bootstrap_static()
        elements = bs.get("elements", [])
        team_map = self._ensure_team_map()

        rows = []
        for el in elements:
            rows.append(
                {
                    "id": el["id"],
                    "web_name": el.get("web_name", ""),
                    "team_id": el.get("team"),
                    "team_name": team_map.get(el.get("team"), "Unknown"),
                    "element_type": el.get("element_type"),
                    "position": POSITION_MAP.get(el.get("element_type"), "UNK"),
                    "now_cost": el.get("now_cost"),
                    "selected_by_percent": _safe_float(el.get("selected_by_percent")),
                    "status": el.get("status"),
                    "chance_of_playing_next_round": el.get("chance_of_playing_next_round"),
                    "news": el.get("news"),
                    "form": _safe_float(el.get("form")),
                    "points_per_game": _safe_float(el.get("points_per_game")),
                    "total_points": el.get("total_points", 0),
                    "minutes": el.get("minutes", 0),
                    "goals_scored": el.get("goals_scored", 0),
                    "assists": el.get("assists", 0),
                    "clean_sheets": el.get("clean_sheets", 0),
                    "ict_index": _safe_float(el.get("ict_index")),
                    "influence": _safe_float(el.get("influence")),
                    "creativity": _safe_float(el.get("creativity")),
                    "threat": _safe_float(el.get("threat")),
                    "ep_next": _safe_float(el.get("ep_next")),
                    "ep_this": _safe_float(el.get("ep_this")),
                    "transfers_in_event": el.get("transfers_in_event", 0),
                    "transfers_out_event": el.get("transfers_out_event", 0),
                    "penalties_order": el.get("penalties_order"),
                    "direct_freekicks_order": el.get("direct_freekicks_order"),
                    "corners_and_indirect_freekicks_order": el.get("corners_and_indirect_freekicks_order"),
                    "expected_goals": _safe_float(el.get("expected_goals")),
                    "expected_assists": _safe_float(el.get("expected_assists")),
                    "expected_goal_involvements": _safe_float(el.get("expected_goal_involvements")),
                }
            )

        df = pd.DataFrame(rows)
        logger.info("Fetched %d players from FPL API.", len(df))
        return df

    def get_teams(self) -> pd.DataFrame:
        """Return a DataFrame of all Premier League teams.

        Columns
        -------
        id, name, short_name, strength, strength_overall_home,
        strength_overall_away, strength_attack_home, strength_attack_away,
        strength_defence_home, strength_defence_away
        """
        bs = self.get_bootstrap_static()
        teams = bs.get("teams", [])

        cols = [
            "id",
            "name",
            "short_name",
            "strength",
            "strength_overall_home",
            "strength_overall_away",
            "strength_attack_home",
            "strength_attack_away",
            "strength_defence_home",
            "strength_defence_away",
        ]

        rows = [{c: t.get(c) for c in cols} for t in teams]
        df = pd.DataFrame(rows, columns=cols)
        logger.info("Fetched %d teams from FPL API.", len(df))
        return df

    def get_gameweeks(self) -> pd.DataFrame:
        """Return a DataFrame of all FPL gameweeks (events).

        Columns
        -------
        id, name, deadline_time, is_current, is_next, finished,
        highest_score, average_entry_score
        """
        bs = self.get_bootstrap_static()
        events = bs.get("events", [])

        rows = []
        for ev in events:
            rows.append(
                {
                    "id": ev["id"],
                    "name": ev.get("name", ""),
                    "deadline_time": ev.get("deadline_time"),
                    "is_current": ev.get("is_current", False),
                    "is_next": ev.get("is_next", False),
                    "finished": ev.get("finished", False),
                    "highest_score": ev.get("highest_score"),
                    "average_entry_score": ev.get("average_entry_score"),
                }
            )

        df = pd.DataFrame(rows)
        logger.info("Fetched %d gameweeks from FPL API.", len(df))
        return df

    def get_player_history(self, player_id: int) -> pd.DataFrame:
        """Return per-gameweek history for a single player.

        Columns
        -------
        round, total_points, minutes, goals_scored, assists,
        clean_sheets, goals_conceded, bonus, bps, influence,
        creativity, threat, ict_index, value, selected,
        transfers_in, transfers_out, opponent_team, was_home
        """
        data = self._get(f"/element-summary/{player_id}/")
        history = data.get("history", [])

        if not history:
            logger.debug("No history for player %d", player_id)
            return pd.DataFrame()

        rows = []
        for h in history:
            rows.append(
                {
                    "round": h.get("round"),
                    "total_points": h.get("total_points", 0),
                    "minutes": h.get("minutes", 0),
                    "goals_scored": h.get("goals_scored", 0),
                    "assists": h.get("assists", 0),
                    "clean_sheets": h.get("clean_sheets", 0),
                    "goals_conceded": h.get("goals_conceded", 0),
                    "bonus": h.get("bonus", 0),
                    "bps": h.get("bps", 0),
                    "influence": _safe_float(h.get("influence")),
                    "creativity": _safe_float(h.get("creativity")),
                    "threat": _safe_float(h.get("threat")),
                    "ict_index": _safe_float(h.get("ict_index")),
                    "value": h.get("value", 0),
                    "selected": h.get("selected", 0),
                    "transfers_in": h.get("transfers_in", 0),
                    "transfers_out": h.get("transfers_out", 0),
                    "opponent_team": h.get("opponent_team"),
                    "was_home": h.get("was_home", False),
                }
            )

        return pd.DataFrame(rows)

    def get_player_fixtures(self, player_id: int) -> pd.DataFrame:
        """Return upcoming fixtures for a single player.

        Columns
        -------
        event, team_h, team_a, is_home, difficulty
        """
        data = self._get(f"/element-summary/{player_id}/")
        fixtures = data.get("fixtures", [])

        if not fixtures:
            logger.debug("No fixtures for player %d", player_id)
            return pd.DataFrame()

        rows = []
        for f in fixtures:
            rows.append(
                {
                    "event": f.get("event"),
                    "team_h": f.get("team_h"),
                    "team_a": f.get("team_a"),
                    "is_home": f.get("is_home", False),
                    "difficulty": f.get("difficulty"),
                }
            )

        return pd.DataFrame(rows)

    def get_fixtures(self) -> pd.DataFrame:
        """Return all fixtures for the season.

        Columns
        -------
        id, event, team_h, team_a, team_h_difficulty, team_a_difficulty,
        team_h_score, team_a_score, finished, kickoff_time
        """
        data = self._get("/fixtures/")

        rows = []
        for f in data:
            rows.append(
                {
                    "id": f.get("id"),
                    "event": f.get("event"),
                    "team_h": f.get("team_h"),
                    "team_a": f.get("team_a"),
                    "team_h_difficulty": f.get("team_h_difficulty"),
                    "team_a_difficulty": f.get("team_a_difficulty"),
                    "team_h_score": f.get("team_h_score"),
                    "team_a_score": f.get("team_a_score"),
                    "finished": f.get("finished", False),
                    "kickoff_time": f.get("kickoff_time"),
                }
            )

        df = pd.DataFrame(rows)
        logger.info("Fetched %d fixtures from FPL API.", len(df))
        return df

    def get_all_player_histories(
        self,
        player_ids: Optional[List[int]] = None,
    ) -> Dict[int, pd.DataFrame]:
        """Batch-fetch per-gameweek history for many players.

        Parameters
        ----------
        player_ids : list of int, optional
            Specific player IDs to fetch.  When *None*, fetches history
            for **every** player currently in the game (can be slow).

        Returns
        -------
        dict[int, pd.DataFrame]
            Mapping of player_id → history DataFrame.

        Notes
        -----
        Includes a 0.5 s delay between requests to respect rate limits.
        """
        if player_ids is None:
            players_df = self.get_players()
            player_ids = players_df["id"].tolist()

        total = len(player_ids)
        logger.info("Fetching history for %d players …", total)

        histories: Dict[int, pd.DataFrame] = {}
        for idx, pid in enumerate(player_ids, start=1):
            try:
                hist = self.get_player_history(pid)
                if not hist.empty:
                    histories[pid] = hist
            except Exception as exc:
                logger.warning("Failed to fetch history for player %d: %s", pid, exc)

            if idx % 50 == 0 or idx == total:
                logger.info("Progress: %d / %d players fetched.", idx, total)

            # Rate limiting — 0.5 s between requests
            time.sleep(0.5)

        logger.info(
            "Finished fetching player histories: %d / %d succeeded.",
            len(histories),
            total,
        )
        return histories

    # ── Manager Entry Endpoints ──────────────────────────────────────────

    def get_manager_info(self, manager_id: int) -> dict:
        """Fetch manager / entry overview profile."""
        return self._get(f"/entry/{manager_id}/")

    def get_manager_picks(self, manager_id: int, gameweek: int) -> dict:
        """Fetch 15-player squad picks and active chip for a manager in a given gameweek."""
        return self._get(f"/entry/{manager_id}/event/{gameweek}/picks/")

    def get_manager_history(self, manager_id: int) -> dict:
        """Fetch gameweek performance history, chips, and past seasons for a manager."""
        return self._get(f"/entry/{manager_id}/history/")
