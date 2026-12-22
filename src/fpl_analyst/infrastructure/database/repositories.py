"""FPL Analyst — Database repositories and DataFrame persistence helpers.

Clean architecture data access implementation for Premier League teams, players,
gameweeks, fixtures, and historical match logs.
"""

from __future__ import annotations

import logging
from typing import Any, Optional
import pandas as pd

from fpl_analyst.infrastructure.database.session import get_engine

logger = logging.getLogger(__name__)


def save_dataframe(df: pd.DataFrame, table_name: str, engine: Any = None) -> None:
    """Bulk-insert a DataFrame into table_name, replacing existing rows."""
    if engine is None:
        engine = get_engine()
    if df.empty:
        logger.warning("save_dataframe called with empty DataFrame for '%s'", table_name)
        return
    df.to_sql(table_name, con=engine, if_exists="replace", index=False)
    logger.info("Saved %d rows to table '%s'.", len(df), table_name)


def load_dataframe(table_name: str, engine: Any = None) -> Optional[pd.DataFrame]:
    """Load a DataFrame from database table if it exists and is populated."""
    if engine is None:
        engine = get_engine()
    try:
        df = pd.read_sql_table(table_name, con=engine)
        if not df.empty:
            logger.info("Loaded %d rows from DB table '%s'", len(df), table_name)
            return df
    except Exception as exc:
        logger.debug("Table '%s' not present or load error: %s", table_name, exc)
    return None


class PlayerRepository:
    """Repository handling player profiles and historical match performance."""

    TABLE_PLAYERS = "players"
    TABLE_PLAYER_HISTORY = "player_history"

    def __init__(self, engine: Any = None) -> None:
        self.engine = engine

    def get_all_players(self) -> Optional[pd.DataFrame]:
        return load_dataframe(self.TABLE_PLAYERS, engine=self.engine)

    def save_players(self, df: pd.DataFrame) -> None:
        save_dataframe(df, self.TABLE_PLAYERS, engine=self.engine)

    def get_player_history(self, player_id: int) -> Optional[pd.DataFrame]:
        df = load_dataframe(self.TABLE_PLAYER_HISTORY, engine=self.engine)
        if df is not None and not df.empty and "player_id" in df.columns:
            filtered = df[df["player_id"] == player_id]
            return filtered if not filtered.empty else None
        return None

    def save_player_history(self, df: pd.DataFrame) -> None:
        save_dataframe(df, self.TABLE_PLAYER_HISTORY, engine=self.engine)


class TeamRepository:
    """Repository handling Premier League teams and gameweek schedule metadata."""

    TABLE_TEAMS = "teams"
    TABLE_GAMEWEEKS = "gameweeks"
    TABLE_FIXTURES = "fixtures"

    def __init__(self, engine: Any = None) -> None:
        self.engine = engine

    def get_all_teams(self) -> Optional[pd.DataFrame]:
        return load_dataframe(self.TABLE_TEAMS, engine=self.engine)

    def save_teams(self, df: pd.DataFrame) -> None:
        save_dataframe(df, self.TABLE_TEAMS, engine=self.engine)

    def get_all_gameweeks(self) -> Optional[pd.DataFrame]:
        return load_dataframe(self.TABLE_GAMEWEEKS, engine=self.engine)

    def save_gameweeks(self, df: pd.DataFrame) -> None:
        save_dataframe(df, self.TABLE_GAMEWEEKS, engine=self.engine)

    def get_all_fixtures(self) -> Optional[pd.DataFrame]:
        return load_dataframe(self.TABLE_FIXTURES, engine=self.engine)

    def save_fixtures(self, df: pd.DataFrame) -> None:
        save_dataframe(df, self.TABLE_FIXTURES, engine=self.engine)
