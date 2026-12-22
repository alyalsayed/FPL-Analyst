"""Data validation and cleaning functions for FPL data pipelines.

Provides validation for raw player data, history data, and the final
feature-engineered DataFrame to ensure data quality before model training
and prediction.
"""

import logging
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------- #
# Required columns per DataFrame type
# --------------------------------------------------------------------- #

_REQUIRED_PLAYER_COLS: List[str] = [
    "id",
    "web_name",
    "team_id",
    "team_name",
    "position",
    "now_cost",
    "selected_by_percent",
    "status",
    "form",
    "total_points",
    "minutes",
    "goals_scored",
    "assists",
    "clean_sheets",
    "ict_index",
    "influence",
    "creativity",
    "threat",
]

_REQUIRED_HISTORY_COLS: List[str] = [
    "round",
    "total_points",
    "minutes",
    "goals_scored",
    "assists",
    "clean_sheets",
    "goals_conceded",
    "bonus",
    "bps",
    "influence",
    "creativity",
    "threat",
    "ict_index",
    "value",
    "selected",
    "transfers_in",
    "transfers_out",
    "opponent_team",
    "was_home",
]


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #


def _ensure_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """Convert columns to numeric, coercing errors to NaN."""
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# --------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------- #


def validate_players_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean a player DataFrame.

    Steps:
      1. Check that all required columns exist.
      2. Drop rows with missing ``id``.
      3. Convert numeric columns to proper types.
      4. Clip unreasonable values (negative minutes, costs, etc.).
      5. Fill remaining NaN in numeric columns with 0.

    Args:
        df: Raw player DataFrame from FPLClient.get_players().

    Returns:
        Cleaned DataFrame.

    Raises:
        ValueError: If required columns are missing.
    """
    df = df.copy()

    # 1. Check required columns
    missing = set(_REQUIRED_PLAYER_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Player DataFrame missing required columns: {missing}")

    # 2. Drop rows without an id
    before = len(df)
    df = df.dropna(subset=["id"])
    dropped = before - len(df)
    if dropped:
        logger.warning("Dropped %d player rows with missing id", dropped)

    # 3. Ensure id is integer
    df["id"] = df["id"].astype(int)

    # 4. Convert numeric columns
    numeric_cols = [
        "now_cost",
        "selected_by_percent",
        "form",
        "total_points",
        "minutes",
        "goals_scored",
        "assists",
        "clean_sheets",
        "ict_index",
        "influence",
        "creativity",
        "threat",
        "points_per_game",
        "ep_next",
        "ep_this",
        "transfers_in_event",
        "transfers_out_event",
        "chance_of_playing_next_round",
    ]
    df = _ensure_numeric(df, numeric_cols)

    # 5. Clip unreasonable values
    df["minutes"] = df["minutes"].clip(lower=0)
    df["now_cost"] = df["now_cost"].clip(lower=0)
    df["total_points"] = df["total_points"].clip(lower=-20)  # allows negative
    df["goals_scored"] = df["goals_scored"].clip(lower=0)
    df["assists"] = df["assists"].clip(lower=0)
    df["clean_sheets"] = df["clean_sheets"].clip(lower=0)
    if "selected_by_percent" in df.columns:
        df["selected_by_percent"] = df["selected_by_percent"].clip(lower=0, upper=100)

    # 6. Fill remaining numeric NaN with 0
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    logger.info("Validated players DataFrame: %d rows", len(df))
    return df


def validate_history_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean a player history DataFrame.

    Steps:
      1. Check that all required columns exist.
      2. Convert numeric columns.
      3. Drop rows with missing round.
      4. Sort by round ascending.
      5. Clip unreasonable values and fill NaN.

    Args:
        df: Raw history DataFrame from FPLClient.get_player_history().

    Returns:
        Cleaned DataFrame.

    Raises:
        ValueError: If required columns are missing.
    """
    if df is None or df.empty:
        logger.debug("Empty history DataFrame — returning empty frame")
        return pd.DataFrame(columns=_REQUIRED_HISTORY_COLS)

    df = df.copy()

    missing = set(_REQUIRED_HISTORY_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"History DataFrame missing required columns: {missing}")

    # Convert numeric columns
    numeric_cols = [
        "round",
        "total_points",
        "minutes",
        "goals_scored",
        "assists",
        "clean_sheets",
        "goals_conceded",
        "bonus",
        "bps",
        "influence",
        "creativity",
        "threat",
        "ict_index",
        "value",
        "selected",
        "transfers_in",
        "transfers_out",
        "opponent_team",
    ]
    df = _ensure_numeric(df, numeric_cols)

    # Drop rows without a round
    df = df.dropna(subset=["round"])
    df["round"] = df["round"].astype(int)

    # Sort chronologically
    df = df.sort_values("round").reset_index(drop=True)

    # Clip
    df["minutes"] = df["minutes"].clip(lower=0, upper=120)
    df["total_points"] = df["total_points"].clip(lower=-20, upper=30)
    df["goals_scored"] = df["goals_scored"].clip(lower=0)
    df["assists"] = df["assists"].clip(lower=0)
    df["clean_sheets"] = df["clean_sheets"].clip(lower=0, upper=1)
    df["bonus"] = df["bonus"].clip(lower=0, upper=3)

    # Fill NaN in numeric columns
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Ensure was_home is boolean
    if "was_home" in df.columns:
        df["was_home"] = df["was_home"].astype(bool)

    return df


def validate_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the feature-engineered DataFrame before model input.

    Steps:
      1. Replace infinite values with NaN.
      2. Fill NaN — numeric features with 0, except columns where
         median imputation is more appropriate (rolling averages).
      3. Log any remaining issues.

    Args:
        df: Feature-engineered DataFrame produced by build_features().

    Returns:
        Cleaned DataFrame ready for model consumption.
    """
    df = df.copy()

    # 1. Replace inf/-inf with NaN (exclude target_points from feature imputation)
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != "target_points"]
    inf_count = np.isinf(df[numeric_cols]).sum().sum()
    if inf_count:
        logger.warning("Replaced %d infinite values with NaN", inf_count)
        df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    # 2. Columns where median fill is more appropriate
    median_fill_cols = [
        col
        for col in numeric_cols
        if any(
            prefix in col
            for prefix in [
                "form_",
                "avg_",
                "home_avg_",
                "away_avg_",
                "xG_",
                "xA_",
                "npxG_",
                "fixture_difficulty",
                "team_strength",
                "opp_strength",
                "value_score",
            ]
        )
    ]

    for col in median_fill_cols:
        if col in df.columns and df[col].isna().any():
            median_val = df[col].median()
            fill_val = median_val if pd.notna(median_val) else 0.0
            df[col] = df[col].fillna(fill_val)

    # 3. Handle availability chance default (available status defaults to 100%, not 0%)
    if "chance_of_playing" in df.columns and df["chance_of_playing"].isna().any():
        if "status" in df.columns:
            df["chance_of_playing"] = df["chance_of_playing"].fillna(
                df["status"].apply(lambda s: 100.0 if str(s).lower() == "a" else 0.0)
            )
        else:
            df["chance_of_playing"] = df["chance_of_playing"].fillna(100.0)

    # 4. Fill everything else with 0
    remaining_nan = df[numeric_cols].isna().sum().sum()
    if remaining_nan:
        logger.info("Filling %d remaining NaN values with 0", remaining_nan)
        df[numeric_cols] = df[numeric_cols].fillna(0)

    # Final sanity check
    total_nan = df[numeric_cols].isna().sum().sum()
    total_inf = np.isinf(df[numeric_cols]).sum().sum()
    if total_nan or total_inf:
        logger.error(
            "Features DataFrame still contains %d NaN and %d inf values after validation",
            total_nan,
            total_inf,
        )

    logger.info("Validated features DataFrame: %d rows, %d columns", len(df), len(df.columns))
    return df
