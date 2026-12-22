"""FPL Analyst — Database session management and connection pooling.

Provides engine lifecycle management, scoped transactions with auto-rollback,
and declarative schema initialization.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Generator, Optional

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from fpl_analyst.config import get_settings
from fpl_analyst.infrastructure.database.models import Base

logger = logging.getLogger(__name__)

_engine: Optional[Engine] = None


def get_engine(db_url: Optional[str] = None) -> Engine:
    """Return a cached SQLAlchemy engine using the configured or provided DATABASE_URL."""
    global _engine
    if db_url is not None:
        return _create_engine_instance(db_url)

    if _engine is None:
        settings = get_settings()
        _engine = _create_engine_instance(settings.DATABASE_URL)
        logger.info("Database engine initialized for %s", settings.DATABASE_URL)
    return _engine


def _create_engine_instance(url: str) -> Engine:
    """Instantiate and configure SQLAlchemy engine with directory safety for SQLite."""
    if url.startswith("sqlite:///"):
        db_file = url.replace("sqlite:///", "")
        if db_file not in (":memory:", ""):
            path = Path(db_file).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            # If target db doesn't exist, check root fallback to preserve historical data
            if not path.exists() and Path("fpl_analyst.db").exists():
                import shutil
                shutil.copy2("fpl_analyst.db", path)
                logger.info("Preserved existing database by copying to %s", path)

    return create_engine(
        url,
        pool_pre_ping=True,
        echo=False,
    )


def reset_engine() -> None:
    """Reset the cached singleton engine (used during tests or re-configuration)."""
    global _engine
    if _engine is not None:
        _engine.dispose()
        _engine = None


@contextmanager
def get_session(engine: Optional[Engine] = None) -> Generator[Session, None, None]:
    """Yield a scoped SQLAlchemy session with automatic transaction commit/rollback."""
    bind_engine = engine or get_engine()
    session_factory = sessionmaker(bind=bind_engine)
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(engine: Optional[Engine] = None) -> None:
    """Create all tables defined on the declarative Base (if they don't exist)."""
    target_engine = engine or get_engine()
    Base.metadata.create_all(target_engine)
    logger.info("Database tables verified/created on engine %s", target_engine.url)
