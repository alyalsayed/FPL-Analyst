"""
FPL Analyst — SQLAlchemy ORM database models.
"""

from __future__ import annotations

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class Team(Base):
    """Premier League team."""

    __tablename__ = "teams"

    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    short_name = Column(String, nullable=False)
    strength = Column(Integer)
    strength_overall_home = Column(Integer)
    strength_overall_away = Column(Integer)
    strength_attack_home = Column(Integer)
    strength_attack_away = Column(Integer)
    strength_defence_home = Column(Integer)
    strength_defence_away = Column(Integer)

    def __repr__(self) -> str:
        return f"<Team(id={self.id}, name='{self.name}')>"


class Player(Base):
    """FPL player (element)."""

    __tablename__ = "players"

    id = Column(Integer, primary_key=True)
    web_name = Column(String, nullable=False)
    team_id = Column(Integer, nullable=False)
    position = Column(String(3), nullable=False)  # GKP / DEF / MID / FWD
    now_cost = Column(Integer)  # in tenths of millions (e.g. 100 = £10.0m)
    selected_by_percent = Column(Float)
    status = Column(String)
    chance_of_playing_next_round = Column(Integer, nullable=True)
    news = Column(String, nullable=True)
    form = Column(Float)
    points_per_game = Column(Float)
    total_points = Column(Integer)
    minutes = Column(Integer)
    goals_scored = Column(Integer)
    assists = Column(Integer)
    clean_sheets = Column(Integer)
    ict_index = Column(Float)
    influence = Column(Float)
    creativity = Column(Float)
    threat = Column(Float)
    ep_next = Column(Float, nullable=True)
    ep_this = Column(Float, nullable=True)
    transfers_in_event = Column(Integer)
    transfers_out_event = Column(Integer)

    def __repr__(self) -> str:
        return f"<Player(id={self.id}, web_name='{self.web_name}', position='{self.position}')>"


class Gameweek(Base):
    """FPL gameweek (event)."""

    __tablename__ = "gameweeks"

    id = Column(Integer, primary_key=True)
    name = Column(String)
    deadline_time = Column(DateTime)
    is_current = Column(Boolean)
    is_next = Column(Boolean)
    finished = Column(Boolean)
    highest_score = Column(Integer, nullable=True)
    average_score = Column(Integer, nullable=True)

    def __repr__(self) -> str:
        return f"<Gameweek(id={self.id}, name='{self.name}')>"


class Fixture(Base):
    """Premier League fixture."""

    __tablename__ = "fixtures"

    id = Column(Integer, primary_key=True)
    gameweek_id = Column(Integer, nullable=True)
    team_h = Column(Integer, nullable=False)
    team_a = Column(Integer, nullable=False)
    team_h_difficulty = Column(Integer)
    team_a_difficulty = Column(Integer)
    team_h_score = Column(Integer, nullable=True)
    team_a_score = Column(Integer, nullable=True)
    finished = Column(Boolean)
    kickoff_time = Column(DateTime, nullable=True)

    def __repr__(self) -> str:
        return f"<Fixture(id={self.id}, team_h={self.team_h}, team_a={self.team_a})>"


class PlayerHistory(Base):
    """Per-gameweek historical stats for a single player."""

    __tablename__ = "player_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, nullable=False)
    gameweek = Column(Integer, nullable=False)
    total_points = Column(Integer)
    minutes = Column(Integer)
    goals_scored = Column(Integer)
    assists = Column(Integer)
    clean_sheets = Column(Integer)
    goals_conceded = Column(Integer)
    bonus = Column(Integer)
    bps = Column(Integer)
    influence = Column(Float)
    creativity = Column(Float)
    threat = Column(Float)
    ict_index = Column(Float)
    value = Column(Integer)
    selected = Column(Integer)
    transfers_in = Column(Integer)
    transfers_out = Column(Integer)
    opponent_team = Column(Integer)
    was_home = Column(Boolean)

    __table_args__ = (
        UniqueConstraint("player_id", "gameweek", name="uq_player_gameweek"),
    )

    def __repr__(self) -> str:
        return (
            f"<PlayerHistory(player_id={self.player_id}, gameweek={self.gameweek})>"
        )
