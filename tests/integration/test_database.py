"""Integration tests for the infrastructure database layer.

Verifies schema creation, engine/session lifecycle, DataFrame persistence,
transaction rollbacks, and repository operations.
"""

import pandas as pd
import pytest
from sqlalchemy import text

from fpl_analyst.infrastructure.database import (
    Base,
    Fixture,
    Gameweek,
    Player,
    PlayerHistory,
    PlayerRepository,
    Team,
    TeamRepository,
    get_engine,
    get_session,
    init_db,
    load_dataframe,
    reset_engine,
    save_dataframe,
)


@pytest.fixture
def in_memory_engine():
    """Create a pristine SQLite in-memory engine and teardown after test."""
    reset_engine()
    engine = get_engine(db_url="sqlite:///:memory:")
    init_db(engine=engine)
    yield engine
    reset_engine()


class TestDatabaseLifecycleAndSchema:
    def test_init_db_creates_all_expected_tables(self, in_memory_engine):
        with in_memory_engine.connect() as conn:
            result = conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
            )
            tables = [row[0] for row in result.fetchall()]

        assert "teams" in tables
        assert "players" in tables
        assert "gameweeks" in tables
        assert "fixtures" in tables
        assert "player_history" in tables

    def test_session_commit_and_rollback(self, in_memory_engine):
        # 1. Successful commit
        with get_session(engine=in_memory_engine) as session:
            team = Team(id=1, name="Arsenal", short_name="ARS")
            session.add(team)

        with get_session(engine=in_memory_engine) as session:
            saved_team = session.query(Team).filter_by(id=1).first()
            assert saved_team is not None
            assert saved_team.name == "Arsenal"

        # 2. Rollback on exception
        with pytest.raises(RuntimeError):
            with get_session(engine=in_memory_engine) as session:
                team2 = Team(id=2, name="Chelsea", short_name="CHE")
                session.add(team2)
                raise RuntimeError("Simulated transaction error")

        with get_session(engine=in_memory_engine) as session:
            aborted_team = session.query(Team).filter_by(id=2).first()
            assert aborted_team is None


class TestDataFramePersistence:
    def test_save_and_load_dataframe(self, in_memory_engine):
        df_in = pd.DataFrame(
            [
                {"id": 1, "name": "Arsenal", "short_name": "ARS", "strength": 4},
                {"id": 2, "name": "Chelsea", "short_name": "CHE", "strength": 4},
            ]
        )
        save_dataframe(df_in, "teams", engine=in_memory_engine)

        df_out = load_dataframe("teams", engine=in_memory_engine)
        assert df_out is not None
        assert len(df_out) == 2
        assert list(df_out["name"]) == ["Arsenal", "Chelsea"]

    def test_save_empty_dataframe_does_not_crash(self, in_memory_engine):
        empty_df = pd.DataFrame()
        save_dataframe(empty_df, "empty_table", engine=in_memory_engine)
        result = load_dataframe("empty_table", engine=in_memory_engine)
        assert result is None

    def test_load_nonexistent_table_returns_none(self, in_memory_engine):
        result = load_dataframe("non_existent_table_xyz", engine=in_memory_engine)
        assert result is None


class TestRepositories:
    def test_player_repository_operations(self, in_memory_engine):
        repo = PlayerRepository(engine=in_memory_engine)

        players_df = pd.DataFrame(
            [
                {"id": 10, "web_name": "Saka", "position": "MID", "now_cost": 100},
                {"id": 20, "web_name": "Haaland", "position": "FWD", "now_cost": 150},
            ]
        )
        repo.save_players(players_df)

        loaded_players = repo.get_all_players()
        assert loaded_players is not None
        assert len(loaded_players) == 2
        assert "Saka" in loaded_players["web_name"].values

        history_df = pd.DataFrame(
            [
                {"player_id": 10, "round": 1, "total_points": 8},
                {"player_id": 10, "round": 2, "total_points": 12},
                {"player_id": 20, "round": 1, "total_points": 13},
            ]
        )
        repo.save_player_history(history_df)

        saka_history = repo.get_player_history(10)
        assert saka_history is not None
        assert len(saka_history) == 2
        assert list(saka_history["total_points"]) == [8, 12]

        haaland_history = repo.get_player_history(20)
        assert haaland_history is not None
        assert len(haaland_history) == 1

        missing_history = repo.get_player_history(999)
        assert missing_history is None

    def test_team_repository_operations(self, in_memory_engine):
        repo = TeamRepository(engine=in_memory_engine)

        teams_df = pd.DataFrame([{"id": 1, "name": "Arsenal", "short_name": "ARS"}])
        repo.save_teams(teams_df)
        assert len(repo.get_all_teams()) == 1

        gw_df = pd.DataFrame([{"id": 1, "name": "Gameweek 1", "finished": True}])
        repo.save_gameweeks(gw_df)
        assert len(repo.get_all_gameweeks()) == 1

        fixtures_df = pd.DataFrame([{"id": 101, "team_h": 1, "team_a": 2}])
        repo.save_fixtures(fixtures_df)
        assert len(repo.get_all_fixtures()) == 1
