"""
FPL Analyst — Understat.com scraping client.

Scrapes expected-goals (xG) data that is embedded as JavaScript variables
in Understat HTML pages.  Data is hex-encoded JSON; this module handles
decoding, parsing, and fuzzy-matching to FPL player IDs.
"""

from __future__ import annotations

import codecs
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from fpl_analyst.config import get_settings
from fpl_analyst.storage.caching import FileCache

logger = logging.getLogger(__name__)


def _decode_understat_data(raw: str) -> Any:
    """Decode hex-escaped JSON that Understat embeds in ``<script>`` tags.

    Understat encodes characters such as ``'`` as ``\\x27``.  This
    function reverses that encoding before deserialising.
    """
    try:
        decoded = codecs.decode(raw, "unicode_escape")
    except Exception:
        decoded = raw

    # Also handle explicit hex escapes that codecs.decode might miss
    decoded = re.sub(
        r"\\x([0-9a-fA-F]{2})",
        lambda m: chr(int(m.group(1), 16)),
        decoded,
    )

    return json.loads(decoded)


class UnderstatClient:
    """Scraper for Understat.com xG / xA data.

    Parameters
    ----------
    cache : FileCache, optional
        File-based cache.  When provided, scraped HTML pages are cached
        to avoid hammering the site on repeated calls.
    """

    BASE_URL = "https://understat.com"
    _USER_AGENT = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )

    def __init__(self, cache: Optional[FileCache] = None) -> None:
        self.cache = cache
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": self._USER_AGENT})

    # ── Low-level page fetcher ────────────────────────────────────────────

    def _get_page(self, url: str) -> str:
        """Fetch an HTML page with caching, retries, and exponential backoff.

        Parameters
        ----------
        url : str
            Full URL to fetch.

        Returns
        -------
        str
            HTML content of the page.
        """
        cache_key = f"understat_{url}"

        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return cached  # type: ignore[return-value]

        max_retries = 3
        last_exc: Optional[Exception] = None

        for attempt in range(1, max_retries + 1):
            try:
                logger.debug("GET %s (attempt %d/%d)", url, attempt, max_retries)
                resp = self._session.get(url, timeout=30)
                resp.raise_for_status()
                html = resp.text

                if self.cache is not None:
                    self.cache.set(cache_key, html)

                return html

            except requests.RequestException as exc:
                last_exc = exc
                wait = 2 ** attempt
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

    # ── Parsing helpers ───────────────────────────────────────────────────

    @staticmethod
    def _extract_json_var(html: str, var_name: str) -> Any:
        """Extract and decode a JavaScript variable from Understat HTML.

        Understat embeds data like::

            var playersData = JSON.parse('..hex-encoded JSON..');

        This method finds the pattern, extracts the raw string, and
        decodes it.

        Parameters
        ----------
        html : str
            Full HTML source of the page.
        var_name : str
            JavaScript variable name (e.g. ``"playersData"``).

        Returns
        -------
        Any
            Parsed Python object (usually a list of dicts).

        Raises
        ------
        ValueError
            If the variable cannot be found in the page source.
        """
        # Pattern: var <name> = JSON.parse('<data>')
        pattern = rf"var\s+{re.escape(var_name)}\s*=\s*JSON\.parse\(\s*'(.+?)'\s*\)"
        match = re.search(pattern, html, re.DOTALL)
        if match:
            return _decode_understat_data(match.group(1))

        # Fallback: var <name> = <json>;
        pattern2 = rf"var\s+{re.escape(var_name)}\s*=\s*(\[.*?\]|\{{.*?\}})\s*;"
        match2 = re.search(pattern2, html, re.DOTALL)
        if match2:
            return json.loads(match2.group(1))

        raise ValueError(
            f"Could not find JavaScript variable '{var_name}' in page source."
        )

    # ── Public API ────────────────────────────────────────────────────────

    def get_league_players(
        self,
        league: str = "EPL",
        season: str = "2024",
    ) -> pd.DataFrame:
        """Scrape per-player xG data from Understat's league page.

        Parameters
        ----------
        league : str
            League identifier (``"EPL"``, ``"La_Liga"``, etc.).
        season : str
            Starting year of the season (e.g. ``"2024"`` for 2024/25).

        Returns
        -------
        pd.DataFrame
            Columns: id, player_name, team, games, time, goals, xG,
            assists, xA, npg, npxG, xGChain, xGBuildup, shots,
            key_passes.
        """
        url = f"{self.BASE_URL}/league/{league}/{season}"
        html = self._get_page(url)

        try:
            players_raw = self._extract_json_var(html, "playersData")
        except ValueError:
            logger.error(
                "Failed to extract playersData from %s — page structure may have changed.",
                url,
            )
            return pd.DataFrame()

        float_cols = [
            "xG",
            "xA",
            "npg",
            "npxG",
            "xGChain",
            "xGBuildup",
        ]
        int_cols = ["games", "time", "goals", "assists", "shots", "key_passes"]

        rows: List[Dict[str, Any]] = []
        for p in players_raw:
            row: Dict[str, Any] = {
                "id": p.get("id"),
                "player_name": p.get("player_name", ""),
                "team": p.get("team_title", ""),
                "games": 0,
                "time": 0,
                "goals": 0,
                "xG": 0.0,
                "assists": 0,
                "xA": 0.0,
                "npg": 0,
                "npxG": 0.0,
                "xGChain": 0.0,
                "xGBuildup": 0.0,
                "shots": 0,
                "key_passes": 0,
            }

            for col in float_cols:
                try:
                    row[col] = float(p.get(col, 0))
                except (ValueError, TypeError):
                    row[col] = np.nan

            for col in int_cols:
                try:
                    row[col] = int(p.get(col, 0))
                except (ValueError, TypeError):
                    row[col] = 0

            rows.append(row)

        df = pd.DataFrame(rows)
        logger.info(
            "Scraped %d players from Understat (%s %s).", len(df), league, season
        )
        return df

    def get_team_stats(
        self,
        team_name: str,
        season: str = "2024",
    ) -> dict:
        """Scrape team-level xG / xGA statistics from Understat.

        Parameters
        ----------
        team_name : str
            Understat team name (e.g. ``"Manchester_City"``).
        season : str
            Starting year of the season.

        Returns
        -------
        dict
            Keys: ``"team"``, ``"season"``, ``"xG"``, ``"xGA"``,
            ``"scored"``, ``"conceded"``, ``"matches"``.
        """
        # Understat uses underscores in URLs for multi-word team names
        safe_name = team_name.replace(" ", "_")
        url = f"{self.BASE_URL}/team/{safe_name}/{season}"
        html = self._get_page(url)

        result: Dict[str, Any] = {
            "team": team_name,
            "season": season,
            "xG": 0.0,
            "xGA": 0.0,
            "scored": 0,
            "conceded": 0,
            "matches": 0,
        }

        try:
            dates_data = self._extract_json_var(html, "datesData")
        except ValueError:
            logger.warning(
                "Could not extract datesData for team '%s' season %s.",
                team_name,
                season,
            )
            return result

        # datesData is a list of match records
        total_xg = 0.0
        total_xga = 0.0
        total_scored = 0
        total_conceded = 0

        for match in dates_data:
            try:
                is_home = str(match.get("h", {}).get("title", "")).replace("_", " ").lower() == team_name.replace("_", " ").lower()

                if is_home:
                    total_xg += float(match.get("xG", {}).get("h", 0))
                    total_xga += float(match.get("xG", {}).get("a", 0))
                    total_scored += int(match.get("goals", {}).get("h", 0))
                    total_conceded += int(match.get("goals", {}).get("a", 0))
                else:
                    total_xg += float(match.get("xG", {}).get("a", 0))
                    total_xga += float(match.get("xG", {}).get("h", 0))
                    total_scored += int(match.get("goals", {}).get("a", 0))
                    total_conceded += int(match.get("goals", {}).get("h", 0))

                total_scored_temp = total_scored  # keep running
            except (ValueError, TypeError, KeyError) as exc:
                logger.debug("Skipping malformed match record: %s", exc)
                continue

        result["xG"] = round(total_xg, 2)
        result["xGA"] = round(total_xga, 2)
        result["scored"] = total_scored
        result["conceded"] = total_conceded
        result["matches"] = len(dates_data)

        logger.info(
            "Team stats for %s (%s): xG=%.2f, xGA=%.2f, %d matches",
            team_name,
            season,
            result["xG"],
            result["xGA"],
            result["matches"],
        )
        return result

    # ── FPL ↔ Understat matching ──────────────────────────────────────────

    @staticmethod
    def match_understat_to_fpl(
        understat_df: pd.DataFrame,
        fpl_players_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Fuzzy-match Understat players to FPL players by name and team.

        Uses simple lowercase / stripped string comparison.  Players that
        cannot be matched are dropped with a warning.

        Parameters
        ----------
        understat_df : pd.DataFrame
            Understat player data (must contain ``player_name`` and
            ``team`` columns).
        fpl_players_df : pd.DataFrame
            FPL player data (must contain ``web_name`` and
            ``team_name`` columns).

        Returns
        -------
        pd.DataFrame
            Merged DataFrame with columns from both sources.  Understat
            columns are prefixed with ``us_`` where names collide.
        """
        if understat_df.empty or fpl_players_df.empty:
            logger.warning("One or both DataFrames are empty — returning empty merge.")
            return pd.DataFrame()

        # --- Build normalised lookup from understat ----------------------
        us = understat_df.copy()
        us["_name_norm"] = (
            us["player_name"]
            .str.lower()
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
        us["_team_norm"] = (
            us["team"]
            .str.lower()
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

        fpl = fpl_players_df.copy()
        fpl["_name_norm"] = (
            fpl["web_name"]
            .str.lower()
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
        fpl["_team_norm"] = (
            fpl["team_name"]
            .str.lower()
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

        # Common EPL team name mappings (Understat → FPL)
        _team_aliases: Dict[str, List[str]] = {
            "manchester united": ["man utd"],
            "manchester city": ["man city"],
            "tottenham": ["spurs"],
            "wolverhampton wanderers": ["wolves"],
            "newcastle united": ["newcastle"],
            "west ham": ["west ham united", "west ham"],
            "nottingham forest": ["nott'm forest"],
            "brighton": ["brighton and hove albion", "brighton"],
            "leicester": ["leicester city"],
            "ipswich": ["ipswich town"],
            "southampton": ["southampton"],
        }

        # Build reverse lookup: any alias → canonical understat name
        alias_map: Dict[str, str] = {}
        for canonical, aliases in _team_aliases.items():
            for a in aliases:
                alias_map[a] = canonical
            alias_map[canonical] = canonical

        def normalise_team(name: str) -> str:
            return alias_map.get(name, name)

        us["_team_key"] = us["_team_norm"].apply(normalise_team)
        fpl["_team_key"] = fpl["_team_norm"].apply(normalise_team)

        # --- Attempt 1: exact name + team match -------------------------
        merged = fpl.merge(
            us,
            left_on=["_name_norm", "_team_key"],
            right_on=["_name_norm", "_team_key"],
            how="inner",
            suffixes=("", "_us"),
        )

        # --- Attempt 2: name-only match for unmatched FPL players --------
        matched_fpl_ids = set(merged["id"].tolist()) if "id" in merged.columns else set()
        unmatched_fpl = fpl[~fpl["id"].isin(matched_fpl_ids)]

        if not unmatched_fpl.empty:
            name_only = unmatched_fpl.merge(
                us,
                on="_name_norm",
                how="inner",
                suffixes=("", "_us"),
            )
            if not name_only.empty:
                merged = pd.concat([merged, name_only], ignore_index=True)

        # Clean up helper columns
        drop_cols = [c for c in merged.columns if c.startswith("_")]
        merged.drop(columns=drop_cols, inplace=True, errors="ignore")

        n_total = len(fpl_players_df)
        n_matched = merged["id"].nunique() if "id" in merged.columns else 0
        logger.info(
            "Matched %d / %d FPL players to Understat data.",
            n_matched,
            n_total,
        )
        if n_matched < n_total:
            logger.warning(
                "%d FPL players could not be matched to Understat.",
                n_total - n_matched,
            )

        return merged
