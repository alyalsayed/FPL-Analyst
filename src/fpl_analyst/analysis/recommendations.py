"""
FPL gameweek recommendations and analysis.

Generates human-readable, data-driven recommendations covering captain picks,
budget gems, differentials, players to avoid, and transfer suggestions.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Column defaults for safe access ─────────────────────────────────────────
_FEATURE_DEFAULTS: Dict[str, float] = {
    "form_3gw": 0.0,
    "form_5gw": 0.0,
    "form_10gw": 0.0,
    "avg_points_3": 0.0,
    "avg_points_5": 0.0,
    "avg_points_10": 0.0,
    "fixture_difficulty_next_1": 3.0,
    "fixture_difficulty_avg_next_3": 3.0,
    "fixture_difficulty_avg_next_5": 3.0,
    "availability": 1.0,
    "ownership_pct": 0.0,
    "price": 0.0,
    "value_score": 0.0,
    "is_home_next": 0,
    "xG_per90": 0.0,
    "xA_per90": 0.0,
    "minutes_pct": 1.0,
    "team_strength_attack": 0.0,
    "team_strength_defence": 0.0,
}


def _safe_get(row: pd.Series, col: str) -> Any:
    """Return the value of *col* from *row*, falling back to a default."""
    val = row.get(col, _FEATURE_DEFAULTS.get(col, 0.0))
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return _FEATURE_DEFAULTS.get(col, 0.0)
    return val


def _safe_round(value: Any, decimals: int = 2) -> float:
    """Round *value* safely, returning 0.0 for non-numeric inputs."""
    try:
        return round(float(value), decimals)
    except (TypeError, ValueError):
        return 0.0


# ── Merged data helper ──────────────────────────────────────────────────────

def _build_merged(
    predictions_df: pd.DataFrame,
    players_df: pd.DataFrame,
    features_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge predictions, raw player data, and features into one DataFrame.

    Falls back gracefully when a source DataFrame is empty or missing
    expected columns.
    """
    base = predictions_df.copy()

    if not base.empty and "predicted_points" in base.columns:
        base["predicted_points"] = base["predicted_points"].clip(0, 25)

    # Merge features (left join on player_id)
    if features_df is not None and not features_df.empty and "player_id" in features_df.columns:
        feat_cols = [
            c for c in features_df.columns
            if c not in base.columns or c == "player_id"
        ]
        if feat_cols:
            base = base.merge(
                features_df[feat_cols], on="player_id", how="left"
            )

    # Merge player-level data from the API (left join)
    if players_df is not None and not players_df.empty and "player_id" in players_df.columns:
        player_cols = [
            c for c in players_df.columns
            if c not in base.columns or c == "player_id"
        ]
        if player_cols:
            base = base.merge(
                players_df[player_cols], on="player_id", how="left"
            )

    # Backfill missing feature columns with defaults
    for col, default in _FEATURE_DEFAULTS.items():
        if col not in base.columns:
            base[col] = default
        else:
            base[col] = base[col].fillna(default)

    return base


# ── Reason builders ─────────────────────────────────────────────────────────

def _top_player_reason(row: pd.Series) -> str:
    """Human-readable reason for a top player pick."""
    parts: List[str] = []

    form = _safe_get(row, "form_3gw")
    if form >= 5.0:
        parts.append(f"Excellent form ({_safe_round(form, 1)} pts/gw over last 3)")
    elif form >= 3.0:
        parts.append(f"Good form ({_safe_round(form, 1)} pts/gw over last 3)")

    fdr = _safe_get(row, "fixture_difficulty_next_1")
    is_home = _safe_get(row, "is_home_next")
    venue = "home" if is_home else "away"
    if fdr <= 2:
        parts.append(f"easy {venue} fixture (difficulty {int(fdr)})")
    elif fdr >= 4:
        parts.append(f"tough {venue} fixture (difficulty {int(fdr)})")
    else:
        parts.append(f"{venue} fixture (difficulty {int(fdr)})")

    xg = _safe_get(row, "xG_per90")
    xa = _safe_get(row, "xA_per90")
    if xg > 0.3:
        parts.append(f"high xG ({_safe_round(xg)}/90)")
    if xa > 0.3:
        parts.append(f"strong xA ({_safe_round(xa)}/90)")

    return ", ".join(parts) if parts else "Predicted to perform well this gameweek"


def _captain_reason(row: pd.Series) -> str:
    """Reason string for a captain recommendation."""
    parts: List[str] = []

    form = _safe_get(row, "form_5gw")
    parts.append(f"5-GW form {_safe_round(form, 1)} pts/gw")

    fdr = _safe_get(row, "fixture_difficulty_next_1")
    is_home = _safe_get(row, "is_home_next")
    venue = "home" if is_home else "away"
    parts.append(f"{'favourable' if fdr <= 2 else 'tough' if fdr >= 4 else 'moderate'} {venue} fixture (FDR {int(fdr)})")

    xg = _safe_get(row, "xG_per90")
    if xg > 0.2:
        parts.append(f"xG {_safe_round(xg)}/90")

    pp = _safe_get(row, "predicted_points")
    parts.append(f"predicted {_safe_round(pp, 1)} pts")

    return ", ".join(parts)


def _budget_reason(row: pd.Series) -> str:
    """Reason for a budget pick."""
    price = _safe_get(row, "price")
    form = _safe_get(row, "form_5gw")
    fdr = _safe_get(row, "fixture_difficulty_next_1")
    is_home = _safe_get(row, "is_home_next")
    venue = "home" if is_home else "away"

    atk = _safe_get(row, "team_strength_attack")
    defence_opp = ""
    if fdr <= 2:
        defence_opp = " vs weak defence"

    return (
        f"Budget gem: £{_safe_round(price, 1)}m, averaging {_safe_round(form, 1)} pts "
        f"over last 5 GWs, plays {venue}{defence_opp} (FDR {int(fdr)})"
    )


def _avoid_reason(row: pd.Series) -> str:
    """Reason for flagging a player to avoid."""
    parts: List[str] = []

    avail = _safe_get(row, "availability")
    if avail < 0.75:
        pct = int(avail * 100)
        parts.append(f"injury concern ({pct}% chance of playing)")

    fdr = _safe_get(row, "fixture_difficulty_next_1")
    form = _safe_get(row, "form_3gw")
    if fdr >= 4 and form < 3:
        is_home = _safe_get(row, "is_home_next")
        venue = "home" if is_home else "away"
        parts.append(
            f"difficult {venue} fixture (FDR {int(fdr)}) with poor form "
            f"({_safe_round(form, 1)} pts/gw)"
        )

    mins = _safe_get(row, "minutes_pct")
    own = _safe_get(row, "ownership_pct")
    if mins < 0.5 and own > 5:
        parts.append(
            f"low playing time ({int(mins * 100)}% minutes) despite "
            f"{_safe_round(own, 1)}% ownership"
        )

    return "Avoid: " + "; ".join(parts) if parts else "Poor outlook for this gameweek"


def _transfer_reason(row: pd.Series) -> str:
    """Reason for a transfer suggestion."""
    parts: List[str] = []
    vs = _safe_get(row, "value_score")
    form = _safe_get(row, "form_3gw")
    price = _safe_get(row, "price")
    pp = _safe_get(row, "predicted_points")

    parts.append(f"£{_safe_round(price, 1)}m")
    if vs > 0:
        parts.append(f"value score {_safe_round(vs, 2)}")
    parts.append(f"form {_safe_round(form, 1)} pts/gw (3 GW)")
    parts.append(f"predicted {_safe_round(pp, 1)} pts")

    fdr = _safe_get(row, "fixture_difficulty_next_1")
    if fdr <= 2:
        parts.append("easy upcoming fixture")

    return ", ".join(parts)


# ── Core recommendation generator ───────────────────────────────────────────

def generate_recommendations(
    predictions_df: pd.DataFrame,
    players_df: pd.DataFrame,
    features_df: pd.DataFrame,
    gameweek: int,
) -> Dict:
    """Generate comprehensive recommendations for a given *gameweek*.

    Parameters
    ----------
    predictions_df : pd.DataFrame
        Must include ``predicted_points`` plus the standard identification
        columns (player_id, web_name, team, position, price).
    players_df : pd.DataFrame
        Original player data from the FPL API.
    features_df : pd.DataFrame
        Feature-engineered data from ``preprocessing.features``.
    gameweek : int
        Target gameweek number.

    Returns
    -------
    dict
        Keyed sections: *gameweek*, *top_10*, *best_by_position*,
        *best_budget*, *best_differentials*, *captain_picks*,
        *players_to_avoid*, *transfer_suggestions*.
    """
    if predictions_df is None or predictions_df.empty:
        logger.warning("Empty predictions_df - returning skeleton recommendations")
        return _empty_recommendations(gameweek)

    merged = _build_merged(predictions_df, players_df, features_df)
    merged = merged.sort_values("predicted_points", ascending=False).reset_index(drop=True)

    # ── Top 10 overall ───────────────────────────────────────────────────
    top_10_rows = merged.head(10)
    top_10 = [
        {
            "player_id": int(r["player_id"]),
            "web_name": str(r["web_name"]),
            "team": str(r["team"]),
            "position": str(r["position"]),
            "predicted_points": _safe_round(r["predicted_points"]),
            "price": _safe_round(r["price"], 1),
            "form_3gw": _safe_round(_safe_get(r, "form_3gw"), 1),
            "fixture_difficulty_next_1": int(_safe_get(r, "fixture_difficulty_next_1")),
            "reason": _top_player_reason(r),
        }
        for _, r in top_10_rows.iterrows()
    ]

    # ── Best by position ─────────────────────────────────────────────────
    best_by_position: Dict[str, List[dict]] = {}
    for pos in ("GKP", "DEF", "MID", "FWD"):
        pos_df = merged[merged["position"] == pos].head(5)
        best_by_position[pos] = [
            {
                "player_id": int(r["player_id"]),
                "web_name": str(r["web_name"]),
                "team": str(r["team"]),
                "position": pos,
                "predicted_points": _safe_round(r["predicted_points"]),
                "price": _safe_round(r["price"], 1),
                "form_3gw": _safe_round(_safe_get(r, "form_3gw"), 1),
                "fixture_difficulty_next_1": int(_safe_get(r, "fixture_difficulty_next_1")),
                "reason": _top_player_reason(r),
            }
            for _, r in pos_df.iterrows()
        ]

    # ── Budget picks (price < 6.0, good predictions) ────────────────────
    budget_df = merged[merged["price"] < 6.0].sort_values(
        "predicted_points", ascending=False
    ).head(10)
    best_budget = [
        {
            "player_id": int(r["player_id"]),
            "web_name": str(r["web_name"]),
            "team": str(r["team"]),
            "position": str(r["position"]),
            "predicted_points": _safe_round(r["predicted_points"]),
            "price": _safe_round(r["price"], 1),
            "form_3gw": _safe_round(_safe_get(r, "form_3gw"), 1),
            "fixture_difficulty_next_1": int(_safe_get(r, "fixture_difficulty_next_1")),
            "value_score": _safe_round(_safe_get(r, "value_score")),
            "reason": _budget_reason(r),
        }
        for _, r in budget_df.iterrows()
    ]

    # ── Differentials (ownership < 10%) ──────────────────────────────────
    diff_df = merged[merged["ownership_pct"] < 10.0].sort_values(
        "predicted_points", ascending=False
    ).head(10)
    best_differentials = [
        {
            "player_id": int(r["player_id"]),
            "web_name": str(r["web_name"]),
            "team": str(r["team"]),
            "position": str(r["position"]),
            "predicted_points": _safe_round(r["predicted_points"]),
            "price": _safe_round(r["price"], 1),
            "form_3gw": _safe_round(_safe_get(r, "form_3gw"), 1),
            "fixture_difficulty_next_1": int(_safe_get(r, "fixture_difficulty_next_1")),
            "ownership_pct": _safe_round(_safe_get(r, "ownership_pct"), 1),
            "reason": _top_player_reason(r),
        }
        for _, r in diff_df.iterrows()
    ]

    # ── Captain picks (top 5 by predicted points) ────────────────────────
    captain_df = merged.head(5)
    captain_picks = [
        {
            "player_id": int(r["player_id"]),
            "web_name": str(r["web_name"]),
            "team": str(r["team"]),
            "position": str(r["position"]),
            "predicted_points": _safe_round(r["predicted_points"]),
            "form_5gw": _safe_round(_safe_get(r, "form_5gw"), 1),
            "fixture_difficulty_next_1": int(_safe_get(r, "fixture_difficulty_next_1")),
            "is_home_next": bool(_safe_get(r, "is_home_next")),
            "reason": _captain_reason(r),
        }
        for _, r in captain_df.iterrows()
    ]

    # ── Players to avoid ─────────────────────────────────────────────────
    avoid_mask = (
        (merged["availability"] < 0.75)
        | (
            (merged["fixture_difficulty_next_1"] >= 4)
            & (merged["form_3gw"] < 3)
        )
        | (
            (merged["minutes_pct"] < 0.5)
            & (merged["ownership_pct"] > 5)
        )
    )
    avoid_df = merged[avoid_mask].sort_values("ownership_pct", ascending=False).head(10)
    players_to_avoid = [
        {
            "player_id": int(r["player_id"]),
            "web_name": str(r["web_name"]),
            "team": str(r["team"]),
            "position": str(r["position"]),
            "predicted_points": _safe_round(r["predicted_points"]),
            "ownership_pct": _safe_round(_safe_get(r, "ownership_pct"), 1),
            "availability": _safe_round(_safe_get(r, "availability")),
            "fixture_difficulty_next_1": int(_safe_get(r, "fixture_difficulty_next_1")),
            "reason": _avoid_reason(r),
        }
        for _, r in avoid_df.iterrows()
    ]

    # ── Transfer suggestions (best value pickups) ────────────────────────
    # Sort by a blend of value_score and predicted_points
    transfer_df = merged.copy()
    transfer_df["_transfer_score"] = (
        transfer_df["predicted_points"] * 0.6
        + transfer_df["value_score"] * 0.4
    )
    transfer_df = transfer_df.sort_values("_transfer_score", ascending=False).head(10)
    transfer_suggestions = [
        {
            "player_id": int(r["player_id"]),
            "web_name": str(r["web_name"]),
            "team": str(r["team"]),
            "position": str(r["position"]),
            "predicted_points": _safe_round(r["predicted_points"]),
            "price": _safe_round(r["price"], 1),
            "value_score": _safe_round(_safe_get(r, "value_score")),
            "form_3gw": _safe_round(_safe_get(r, "form_3gw"), 1),
            "reason": _transfer_reason(r),
        }
        for _, r in transfer_df.iterrows()
    ]

    return {
        "gameweek": gameweek,
        "top_10": top_10,
        "best_by_position": best_by_position,
        "best_budget": best_budget,
        "best_differentials": best_differentials,
        "captain_picks": captain_picks,
        "players_to_avoid": players_to_avoid,
        "transfer_suggestions": transfer_suggestions,
    }


# ── Report formatter ────────────────────────────────────────────────────────

def format_recommendation_report(recommendations: Dict) -> str:
    """Format *recommendations* into a readable text report.

    Sections
    --------
    1. Header with gameweek number.
    2. Top 10 Players table.
    3. Best by Position (4 mini-tables).
    4. Budget Picks table.
    5. Differential Picks table.
    6. Captain Recommendations.
    7. Players to Avoid.
    8. Transfer Suggestions.
    """
    gw = recommendations.get("gameweek", "?")
    lines: List[str] = []

    # ── Header ───────────────────────────────────────────────────────────
    lines.append("=" * 72)
    lines.append(f"  FPL ANALYST — GAMEWEEK {gw} RECOMMENDATIONS")
    lines.append("=" * 72)
    lines.append("")

    # ── Top 10 ───────────────────────────────────────────────────────────
    lines.append(_section_header("TOP 10 PREDICTED PLAYERS"))
    top_10 = recommendations.get("top_10", [])
    if top_10:
        lines.append(_table(
            headers=["#", "Player", "Pos", "Team", "Pts", "Price", "Form", "FDR", "Reason"],
            rows=[
                [
                    str(i + 1),
                    p["web_name"],
                    p["position"],
                    p["team"],
                    str(p["predicted_points"]),
                    f"£{p['price']}m",
                    str(p["form_3gw"]),
                    str(p["fixture_difficulty_next_1"]),
                    p["reason"],
                ]
                for i, p in enumerate(top_10)
            ],
        ))
    else:
        lines.append("  No data available.")
    lines.append("")

    # ── Best by position ─────────────────────────────────────────────────
    lines.append(_section_header("BEST BY POSITION"))
    best_by_pos = recommendations.get("best_by_position", {})
    for pos in ("GKP", "DEF", "MID", "FWD"):
        players = best_by_pos.get(pos, [])
        lines.append(f"  ── {pos} ──")
        if players:
            lines.append(_table(
                headers=["#", "Player", "Team", "Pts", "Price", "Form", "FDR"],
                rows=[
                    [
                        str(i + 1),
                        p["web_name"],
                        p["team"],
                        str(p["predicted_points"]),
                        f"£{p['price']}m",
                        str(p["form_3gw"]),
                        str(p["fixture_difficulty_next_1"]),
                    ]
                    for i, p in enumerate(players)
                ],
            ))
        else:
            lines.append("  No data available.")
        lines.append("")

    # ── Budget picks ─────────────────────────────────────────────────────
    lines.append(_section_header("BUDGET PICKS (Under £6.0m)"))
    budget = recommendations.get("best_budget", [])
    if budget:
        lines.append(_table(
            headers=["#", "Player", "Pos", "Team", "Pts", "Price", "Value", "Reason"],
            rows=[
                [
                    str(i + 1),
                    p["web_name"],
                    p["position"],
                    p["team"],
                    str(p["predicted_points"]),
                    f"£{p['price']}m",
                    str(p["value_score"]),
                    p["reason"],
                ]
                for i, p in enumerate(budget)
            ],
        ))
    else:
        lines.append("  No budget picks found.")
    lines.append("")

    # ── Differentials ────────────────────────────────────────────────────
    lines.append(_section_header("DIFFERENTIAL PICKS (Ownership < 10%)"))
    diffs = recommendations.get("best_differentials", [])
    if diffs:
        lines.append(_table(
            headers=["#", "Player", "Pos", "Team", "Pts", "Price", "Own%", "Reason"],
            rows=[
                [
                    str(i + 1),
                    p["web_name"],
                    p["position"],
                    p["team"],
                    str(p["predicted_points"]),
                    f"£{p['price']}m",
                    f"{p['ownership_pct']}%",
                    p["reason"],
                ]
                for i, p in enumerate(diffs)
            ],
        ))
    else:
        lines.append("  No differentials found.")
    lines.append("")

    # ── Captain picks ────────────────────────────────────────────────────
    lines.append(_section_header("CAPTAIN RECOMMENDATIONS"))
    captains = recommendations.get("captain_picks", [])
    if captains:
        for i, c in enumerate(captains):
            marker = " ★ TOP PICK" if i == 0 else ""
            lines.append(
                f"  {i + 1}. {c['web_name']} ({c['position']}, {c['team']})"
                f"  —  {c['predicted_points']} pts{marker}"
            )
            lines.append(f"     {c['reason']}")
            lines.append("")
    else:
        lines.append("  No captain data available.")
    lines.append("")

    # ── Players to avoid ─────────────────────────────────────────────────
    lines.append(_section_header("PLAYERS TO AVOID"))
    avoid = recommendations.get("players_to_avoid", [])
    if avoid:
        lines.append(_table(
            headers=["#", "Player", "Pos", "Team", "Pts", "Own%", "Avail", "FDR", "Reason"],
            rows=[
                [
                    str(i + 1),
                    p["web_name"],
                    p["position"],
                    p["team"],
                    str(p["predicted_points"]),
                    f"{p['ownership_pct']}%",
                    f"{int(p['availability'] * 100)}%",
                    str(p["fixture_difficulty_next_1"]),
                    p["reason"],
                ]
                for i, p in enumerate(avoid)
            ],
        ))
    else:
        lines.append("  No players flagged.")
    lines.append("")

    # ── Transfer suggestions ─────────────────────────────────────────────
    lines.append(_section_header("TRANSFER SUGGESTIONS"))
    transfers = recommendations.get("transfer_suggestions", [])
    if transfers:
        lines.append(_table(
            headers=["#", "Player", "Pos", "Team", "Pts", "Price", "Value", "Reason"],
            rows=[
                [
                    str(i + 1),
                    p["web_name"],
                    p["position"],
                    p["team"],
                    str(p["predicted_points"]),
                    f"£{p['price']}m",
                    str(p["value_score"]),
                    p["reason"],
                ]
                for i, p in enumerate(transfers)
            ],
        ))
    else:
        lines.append("  No transfer suggestions available.")
    lines.append("")

    lines.append("=" * 72)
    lines.append(f"  Report generated for Gameweek {gw}")
    lines.append("=" * 72)

    return "\n".join(lines)


# ── Formatting helpers ───────────────────────────────────────────────────────

def _section_header(title: str) -> str:
    """Return a formatted section header string."""
    return f"─── {title} {'─' * max(1, 66 - len(title))}\n"


def _table(headers: List[str], rows: List[List[str]]) -> str:
    """Build a simple fixed-width text table (no external dependencies).

    Computes column widths from headers and data, then renders with
    ``|``-separated columns and a divider row.
    """
    if not rows:
        return "  (no data)\n"

    # Compute column widths
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i < len(col_widths):
                col_widths[i] = max(col_widths[i], len(cell))
            else:
                col_widths.append(len(cell))

    def _fmt_row(cells: List[str]) -> str:
        padded = [
            cells[i].ljust(col_widths[i]) if i < len(cells) else " " * col_widths[i]
            for i in range(len(col_widths))
        ]
        return "  | " + " | ".join(padded) + " |"

    divider = "  |-" + "-|-".join("-" * w for w in col_widths) + "-|"

    out_lines = [_fmt_row(headers), divider]
    for row in rows:
        out_lines.append(_fmt_row(row))

    return "\n".join(out_lines)


def _empty_recommendations(gameweek: int) -> Dict:
    """Return a valid but empty recommendations dict."""
    return {
        "gameweek": gameweek,
        "top_10": [],
        "best_by_position": {"GKP": [], "DEF": [], "MID": [], "FWD": []},
        "best_budget": [],
        "best_differentials": [],
        "captain_picks": [],
        "players_to_avoid": [],
        "transfer_suggestions": [],
    }
