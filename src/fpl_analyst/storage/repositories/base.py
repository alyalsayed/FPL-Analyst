"""Storage repository base helpers (delegates to infrastructure.database)."""

from fpl_analyst.infrastructure.database.repositories import (
    load_dataframe,
    save_dataframe,
)

__all__ = ["save_dataframe", "load_dataframe"]
