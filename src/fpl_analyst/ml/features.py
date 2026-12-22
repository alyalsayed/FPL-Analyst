"""Core feature engineering module for FPL points prediction.

Builds a rich feature matrix for each player at a given target gameweek,
using only data available *before* that gameweek to avoid data leakage.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from fpl_analyst.ml.validators import validate_features_df

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Canonical feature / target column lists
# ------------------------------------------------------------------ #

FEATURE_COLUMNS: List[str] = [
    "form_3gw",
    "form_5gw",
    "form_10gw",
    "avg_points_3",
    "avg_points_5",
    "avg_points_10",
    "avg_minutes_3",
    "avg_minutes_5",
    "avg_goals_3",
    "avg_assists_3",
    "avg_cs_3",
    "avg_bonus_3",
    "avg_bps_3",
    "avg_ict_3",
    "avg_influence_3",
    "avg_creativity_3",
    "avg_threat_3",
    "xG_per90",
    "xA_per90",
    "npxG_per90",
    "home_avg_points",
    "away_avg_points",
    "is_home_next",
    "fixture_difficulty_next_1",
    "fixture_difficulty_avg_next_3",
    "fixture_difficulty_avg_next_5",
    "team_strength_attack",
    "team_strength_defence",
    "opp_strength_defence",
    "opp_strength_attack",
    "availability",
    "ownership_pct",
    "transfers_balance_pct",
    "value_score",
    "minutes_pct",
    "position_encoded",
    "price",
]

TARGET_COLUMN: str = "target_points"

# Metadata columns kept alongside the feature matrix but NOT used as features
_META_COLUMNS: List[str] = ["player_id", "web_name", "position", "team", "gameweek"]

# Position encoding map
_POSITION_MAP: Dict[str, int] = {"GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}


# ------------------------------------------------------------------ #
# Internal helpers
# ------------------------------------------------------------------ #


def _rolling_mean(history: pd.DataFrame, column: str, n: int) -> float:
    """Mean of the last *n* rows of *column* (already sorted by round)."""
    if history is None or history.empty or column not in history.columns:
        return 0.0
    tail = history[column].tail(n)
    if tail.empty:
        return 0.0
    return float(tail.mean())


def _safe_per90(total: float, total_minutes: float) -> float:
    """Normalise a cumulative stat to per-90-minute rate."""
    if total_minutes <= 0:
        return 0.0
    return total / total_minutes * 90.0


def _get_upcoming_fixtures(
    fixtures_df: Optional[pd.DataFrame],
    team_id: int,
    target_gw: int,
    n: int,
) -> pd.DataFrame:
    """Return the next *n* fixtures for *team_id* from *target_gw* onward.

    Returns a DataFrame with columns ``event``, ``is_home``, ``difficulty``,
    ``opponent_team``, sorted by ``event``.
    """
    if fixtures_df is None or fixtures_df.empty:
        return pd.DataFrame(columns=["event", "is_home", "difficulty", "opponent_team"])

    upcoming = fixtures_df[
        (fixtures_df["event"] >= target_gw)
        & ((fixtures_df["team_h"] == team_id) | (fixtures_df["team_a"] == team_id))
    ].copy()

    if upcoming.empty:
        return pd.DataFrame(columns=["event", "is_home", "difficulty", "opponent_team"])

    upcoming = upcoming.sort_values("event").head(n)

    rows = []
    for _, fix in upcoming.iterrows():
        is_home = fix["team_h"] == team_id
        difficulty = fix["team_h_difficulty"] if is_home else fix["team_a_difficulty"]
        opponent = fix["team_a"] if is_home else fix["team_h"]
        rows.append(
            {
                "event": int(fix["event"]),
                "is_home": is_home,
                "difficulty": float(difficulty) if pd.notna(difficulty) else 3.0,
                "opponent_team": int(opponent),
            }
        )
    return pd.DataFrame(rows)


def _compute_availability(row: pd.Series) -> float:
    """Derive an availability score in [0, 1] from player status fields."""
    status = row.get("status", "a")
    chance = row.get("chance_of_playing_next_round")

    if status == "a":
        return 1.0

    # Explicit chance provided by the API
    if pd.notna(chance):
        return float(chance) / 100.0

    # Heuristic fallback based on status code
    status_map = {
        "d": 0.5,  # doubtful
        "i": 0.0,  # injured
        "s": 0.0,  # suspended
        "u": 0.0,  # unavailable
        "n": 0.0,  # not available
    }
    return status_map.get(str(status).lower(), 0.5)


def _compute_historical_availability(hist: pd.DataFrame, avg_minutes_3: float) -> float:
    """Estimate pre-deadline availability for a historical GW strictly from prior match history."""
    if hist is None or hist.empty:
        return 1.0
    if "minutes" in hist.columns:
        last_mins = float(hist["minutes"].iloc[-1])
        if last_mins > 0:
            return 1.0
        if avg_minutes_3 > 0:
            return 0.5
        return 0.0
    return 1.0


def _team_strength_value(team_info: Optional[pd.Series], specific_key: str, overall_key: str) -> float:
    """Return specific team strength or fall back to overall strength when 0/missing."""
    if team_info is None:
        return 0.0
    val = team_info.get(specific_key, 0)
    if pd.notna(val) and float(val) > 0:
        return float(val)
    overall = team_info.get(overall_key, 0)
    if pd.notna(overall) and float(overall) > 0:
        return float(overall)
    base_strength = team_info.get("strength", 0)
    return float(base_strength) if pd.notna(base_strength) else 0.0


# ------------------------------------------------------------------ #
# Public API
# ------------------------------------------------------------------ #


def build_features(
    players_df: pd.DataFrame,
    history_dict: Dict[int, pd.DataFrame],
    fixtures_df: pd.DataFrame,
    teams_df: pd.DataFrame,
    understat_df: pd.DataFrame,
    target_gameweek: int,
) -> pd.DataFrame:
    """Build the full feature matrix for predicting *target_gameweek*.

    For every player in *players_df* the function computes rolling form,
    fixture difficulty, team strength, ownership, understat xG metrics and
    more — using **only** data from gameweeks strictly before
    *target_gameweek* to prevent data leakage.

    Args:
        players_df: Player-level snapshot from ``FPLClient.get_players()``.
        history_dict: Mapping of ``player_id`` → history DataFrame.
        fixtures_df: Season fixtures from ``FPLClient.get_fixtures()``.
        teams_df: Team attributes from ``FPLClient.get_teams()``.
        understat_df: Understat data already matched to FPL player ids.
        target_gameweek: The gameweek to predict performance for.

    Returns:
        A validated DataFrame with one row per player, containing all
        ``FEATURE_COLUMNS``, metadata columns, and ``target_points``
        (NaN when the gameweek has not been played yet).
    """
    logger.info("Building features for GW%d (%d players)", target_gameweek, len(players_df))

    # Index teams for quick lookup
    teams_idx: Dict[int, pd.Series] = {}
    if teams_df is not None and not teams_df.empty:
        teams_idx = {int(row["id"]): row for _, row in teams_df.iterrows()}

    # Index understat data by player id if available
    understat_idx: Dict[int, pd.Series] = {}
    if understat_df is not None and not understat_df.empty:
        id_col = "id" if "id" in understat_df.columns else "player_id"
        if id_col in understat_df.columns:
            for _, row in understat_df.iterrows():
                pid = row.get(id_col)
                if pd.notna(pid):
                    understat_idx[int(pid)] = row

    # Pre-index upcoming fixtures per team for target_gameweek (20 calls max instead of 600+)
    team_fixtures_cache: Dict[int, pd.DataFrame] = {}
    if fixtures_df is not None and not fixtures_df.empty:
        unique_teams = players_df["team_id"].dropna().unique() if "team_id" in players_df.columns else []
        for tid in unique_teams:
            team_fixtures_cache[int(tid)] = _get_upcoming_fixtures(fixtures_df, int(tid), target_gameweek, n=5)

    records: List[Dict] = []

    for _, player in players_df.iterrows():
        pid = int(player["id"])
        team_id = int(player.get("team_id", 0))
        position = str(player.get("position", "MID"))

        # ----- history (only GWs < target) ----- #
        hist = history_dict.get(pid, pd.DataFrame())
        if hist is not None and not hist.empty and "round" in hist.columns:
            hist = hist[hist["round"] < target_gameweek].sort_values("round")
        else:
            hist = pd.DataFrame()

        # ----- rolling form features ----- #
        feat: Dict[str, float] = {}
        feat["form_3gw"] = _rolling_mean(hist, "total_points", 3)
        feat["form_5gw"] = _rolling_mean(hist, "total_points", 5)
        feat["form_10gw"] = _rolling_mean(hist, "total_points", 10)
        feat["avg_points_3"] = feat["form_3gw"]
        feat["avg_points_5"] = feat["form_5gw"]
        feat["avg_points_10"] = feat["form_10gw"]

        feat["avg_minutes_3"] = _rolling_mean(hist, "minutes", 3)
        feat["avg_minutes_5"] = _rolling_mean(hist, "minutes", 5)

        feat["avg_goals_3"] = _rolling_mean(hist, "goals_scored", 3)
        feat["avg_assists_3"] = _rolling_mean(hist, "assists", 3)
        feat["avg_cs_3"] = _rolling_mean(hist, "clean_sheets", 3)
        feat["avg_bonus_3"] = _rolling_mean(hist, "bonus", 3)
        feat["avg_bps_3"] = _rolling_mean(hist, "bps", 3)

        feat["avg_ict_3"] = _rolling_mean(hist, "ict_index", 3)
        feat["avg_influence_3"] = _rolling_mean(hist, "influence", 3)
        feat["avg_creativity_3"] = _rolling_mean(hist, "creativity", 3)
        feat["avg_threat_3"] = _rolling_mean(hist, "threat", 3)

        # ----- understat per-90 features ----- #
        urow = understat_idx.get(pid)
        if urow is not None:
            total_mins = float(urow.get("time", 0))
            feat["xG_per90"] = _safe_per90(float(urow.get("xG", 0)), total_mins)
            feat["xA_per90"] = _safe_per90(float(urow.get("xA", 0)), total_mins)
            feat["npxG_per90"] = _safe_per90(float(urow.get("npxG", 0)), total_mins)
        else:
            feat["xG_per90"] = 0.0
            feat["xA_per90"] = 0.0
            feat["npxG_per90"] = 0.0

        # ----- home / away averages ----- #
        if not hist.empty and "was_home" in hist.columns and "total_points" in hist.columns:
            home_pts = hist.loc[hist["was_home"] == True, "total_points"]  # noqa: E712
            away_pts = hist.loc[hist["was_home"] == False, "total_points"]  # noqa: E712
            feat["home_avg_points"] = float(home_pts.mean()) if not home_pts.empty else 0.0
            feat["away_avg_points"] = float(away_pts.mean()) if not away_pts.empty else 0.0
        else:
            feat["home_avg_points"] = 0.0
            feat["away_avg_points"] = 0.0

        # ----- fixture difficulty & is_home_next ----- #
        if team_id in team_fixtures_cache:
            upcoming = team_fixtures_cache[team_id]
        else:
            upcoming = _get_upcoming_fixtures(fixtures_df, team_id, target_gameweek, n=5)

        if not upcoming.empty:
            first = upcoming.iloc[0]
            feat["is_home_next"] = 1.0 if first["is_home"] else 0.0
            feat["fixture_difficulty_next_1"] = float(first["difficulty"])
            feat["fixture_difficulty_avg_next_3"] = float(
                upcoming.head(3)["difficulty"].mean()
            )
            feat["fixture_difficulty_avg_next_5"] = float(
                upcoming.head(5)["difficulty"].mean()
            )

            # ----- team / opponent strength ----- #
            opp_id = int(first["opponent_team"])
            team_info = teams_idx.get(team_id)
            opp_info = teams_idx.get(opp_id)

            if team_info is not None:
                if first["is_home"]:
                    feat["team_strength_attack"] = _team_strength_value(
                        team_info, "strength_attack_home", "strength_overall_home"
                    )
                    feat["team_strength_defence"] = _team_strength_value(
                        team_info, "strength_defence_home", "strength_overall_home"
                    )
                else:
                    feat["team_strength_attack"] = _team_strength_value(
                        team_info, "strength_attack_away", "strength_overall_away"
                    )
                    feat["team_strength_defence"] = _team_strength_value(
                        team_info, "strength_defence_away", "strength_overall_away"
                    )
            else:
                feat["team_strength_attack"] = 0.0
                feat["team_strength_defence"] = 0.0

            if opp_info is not None:
                if first["is_home"]:
                    # opponent is away
                    feat["opp_strength_defence"] = _team_strength_value(
                        opp_info, "strength_defence_away", "strength_overall_away"
                    )
                    feat["opp_strength_attack"] = _team_strength_value(
                        opp_info, "strength_attack_away", "strength_overall_away"
                    )
                else:
                    # opponent is home
                    feat["opp_strength_defence"] = _team_strength_value(
                        opp_info, "strength_defence_home", "strength_overall_home"
                    )
                    feat["opp_strength_attack"] = _team_strength_value(
                        opp_info, "strength_attack_home", "strength_overall_home"
                    )
            else:
                feat["opp_strength_defence"] = 0.0
                feat["opp_strength_attack"] = 0.0
        else:
            feat["is_home_next"] = 0.0
            feat["fixture_difficulty_next_1"] = 3.0
            feat["fixture_difficulty_avg_next_3"] = 3.0
            feat["fixture_difficulty_avg_next_5"] = 3.0
            feat["team_strength_attack"] = 0.0
            feat["team_strength_defence"] = 0.0
            feat["opp_strength_defence"] = 0.0
            feat["opp_strength_attack"] = 0.0

        # ----- target (determine historical vs future GW before snapshot-sensitive features) ----- #
        full_hist = history_dict.get(pid, pd.DataFrame())
        if full_hist is not None and not full_hist.empty and "round" in full_hist.columns and "total_points" in full_hist.columns:
            target_row = full_hist[full_hist["round"] == target_gameweek]
            feat[TARGET_COLUMN] = (
                float(target_row["total_points"].iloc[0]) if not target_row.empty else np.nan
            )
        else:
            target_row = pd.DataFrame()
            feat[TARGET_COLUMN] = np.nan

        is_historical = not target_row.empty

        # ----- availability ----- #
        if is_historical:
            feat["availability"] = _compute_historical_availability(hist, feat["avg_minutes_3"])
        else:
            feat["availability"] = _compute_availability(player)

        # ----- ownership & transfers (strictly historical when available) ----- #
        current_ownership = float(player.get("selected_by_percent", 0) or 0)
        if not hist.empty and "selected" in hist.columns:
            last_selected = float(hist["selected"].iloc[-1])
        else:
            last_selected = 1.0  # avoid division by zero

        if is_historical and not hist.empty and "selected" in hist.columns:
            latest_hist_sel = float(full_hist["selected"].iloc[-1]) if "selected" in full_hist.columns else 0.0
            if current_ownership > 0 and latest_hist_sel > 0:
                est_total_managers = latest_hist_sel / (current_ownership / 100.0)
                feat["ownership_pct"] = min(100.0, max(0.0, last_selected / est_total_managers * 100.0))
            else:
                feat["ownership_pct"] = current_ownership
        else:
            feat["ownership_pct"] = current_ownership

        if is_historical and not hist.empty and "transfers_in" in hist.columns and "transfers_out" in hist.columns:
            transfers_in = float(hist["transfers_in"].iloc[-1] or 0)
            transfers_out = float(hist["transfers_out"].iloc[-1] or 0)
        else:
            transfers_in = float(player.get("transfers_in_event", 0) or 0)
            transfers_out = float(player.get("transfers_out_event", 0) or 0)

        feat["transfers_balance_pct"] = (
            (transfers_in - transfers_out) / max(last_selected, 1) * 100.0
        )

        # ----- value ----- #
        if not hist.empty and "value" in hist.columns and pd.notna(hist["value"].iloc[-1]) and float(hist["value"].iloc[-1]) > 0:
            price = float(hist["value"].iloc[-1]) / 10.0
        else:
            now_cost = float(player.get("now_cost", 0) or 0)
            price = now_cost / 10.0
        feat["value_score"] = (
            feat["avg_points_5"] / price if price > 0 else 0.0
        )

        # ----- other ----- #
        if not hist.empty and "minutes" in hist.columns:
            hist_minutes = float(hist["minutes"].sum())
            max_possible = max(len(hist), target_gameweek - 1, 1) * 90.0
            feat["minutes_pct"] = min(hist_minutes / max_possible, 1.0)
        elif is_historical:
            feat["minutes_pct"] = 0.0
        else:
            total_minutes = float(player.get("minutes", 0) or 0)
            max_possible = max(target_gameweek, 1) * 90.0
            feat["minutes_pct"] = min(total_minutes / max_possible, 1.0)

        feat["position_encoded"] = float(_POSITION_MAP.get(position, 3))
        feat["price"] = price

        # ----- metadata ----- #
        feat["player_id"] = pid
        feat["web_name"] = player.get("web_name", "")
        feat["position"] = position
        feat["team"] = player.get("team_name", "")
        feat["gameweek"] = target_gameweek
        status = str(player.get("status", "a")).lower()
        feat["status"] = status
        feat["news"] = player.get("news", "")
        raw_chance = player.get("chance_of_playing_next_round")
        if pd.isna(raw_chance) or raw_chance is None:
            feat["chance_of_playing"] = 100.0 if status == "a" else 0.0
        else:
            feat["chance_of_playing"] = float(raw_chance)
        feat["total_points"] = player.get("total_points", 0)
        feat["points_per_game"] = float(player.get("points_per_game", 0.0) or 0.0)

        records.append(feat)

    result = pd.DataFrame(records)

    # Ensure every feature column exists (fill missing with 0)
    for col in FEATURE_COLUMNS:
        if col not in result.columns:
            result[col] = 0.0

    # Validate and clean
    result = validate_features_df(result)

    logger.info(
        "Feature matrix shape: %s  (target NaN: %d / %d)",
        result.shape,
        result[TARGET_COLUMN].isna().sum(),
        len(result),
    )
    return result


def build_training_dataset(
    players_df: pd.DataFrame,
    history_dict: Dict[int, pd.DataFrame],
    fixtures_df: pd.DataFrame,
    teams_df: pd.DataFrame,
    understat_df: pd.DataFrame,
    gameweek_range: Tuple[int, int] = (5, 38),
) -> pd.DataFrame:
    """Build feature matrices across multiple gameweeks for model training.

    For each gameweek in *gameweek_range* (inclusive), features are computed
    using **only** data from prior gameweeks, and the target is the actual
    points scored in that gameweek — ensuring no data leakage.

    Args:
        players_df: Player snapshot.
        history_dict: Player histories keyed by player id.
        fixtures_df: Season fixtures.
        teams_df: Team attributes.
        understat_df: Matched understat data.
        gameweek_range: ``(start_gw, end_gw)`` inclusive.  Defaults to
            (5, 38) so that each sample has at least 4 GWs of history.

    Returns:
        Concatenated DataFrame with ``target_points`` populated for all
        gameweeks that have been played, and NaN for future gameweeks.
    """
    start_gw, end_gw = gameweek_range
    logger.info("Building training dataset for GW%d – GW%d", start_gw, end_gw)

    frames: List[pd.DataFrame] = []

    for gw in range(start_gw, end_gw + 1):
        try:
            gw_features = build_features(
                players_df=players_df,
                history_dict=history_dict,
                fixtures_df=fixtures_df,
                teams_df=teams_df,
                understat_df=understat_df,
                target_gameweek=gw,
            )
            frames.append(gw_features)
        except Exception:
            logger.exception("Failed to build features for GW%d — skipping", gw)

    if not frames:
        logger.error("No feature frames were built for the requested range")
        return pd.DataFrame()

    dataset = pd.concat(frames, ignore_index=True)

    # Drop rows where target is unknown (future / missing)
    has_target = dataset[TARGET_COLUMN].notna()
    logger.info(
        "Training dataset: %d total rows, %d with target",
        len(dataset),
        has_target.sum(),
    )

    return dataset
