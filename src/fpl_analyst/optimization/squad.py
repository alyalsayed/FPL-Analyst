"""
FPL squad optimization using integer linear programming (PuLP).

Provides functions to:
- Select an optimal 15-player squad under FPL budget and roster constraints.
- Pick the best starting XI and formation from a given squad.
- Recommend transfers that maximize net expected-points gain.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import pandas as pd
import pulp

from fpl_analyst.config import (
    BUDGET,
    MAX_PER_TEAM,
    POSITION_REQUIREMENTS,
    SQUAD_SIZE,
    STARTING_XI_SIZE,
    TRANSFER_HIT_COST,
    VALID_FORMATIONS,
)

logger = logging.getLogger(__name__)

# Map formation string → outfield position counts (DEF, MID, FWD)
_FORMATION_MAP: Dict[str, Dict[str, int]] = {}
for _f in VALID_FORMATIONS:
    _parts = list(map(int, _f.split("-")))
    _FORMATION_MAP[_f] = {"DEF": _parts[0], "MID": _parts[1], "FWD": _parts[2]}


# ── Helpers ──────────────────────────────────────────────────────────────────

def _make_dict_vars(prob: pulp.LpProblem, name: str, indices: list, cat: str = "Binary", lowBound=None, upBound=None) -> dict:
    """Create variable dict supporting PuLP 3 and PuLP 4."""
    if hasattr(prob, "add_variable_dicts"):
        return prob.add_variable_dicts(name, indices, cat=cat, lowBound=lowBound, upBound=upBound)
    elif hasattr(pulp, "LpVariable") and hasattr(pulp.LpVariable, "dicts"):
        return pulp.LpVariable.dicts(name, indices, cat=cat, lowBound=lowBound, upBound=upBound)
    else:
        return {i: _make_var(prob, f"{name}_{i}", cat=cat, lowBound=lowBound, upBound=upBound) for i in indices}


def _make_var(prob: pulp.LpProblem, name: str, cat: str = "Binary", lowBound=None, upBound=None):
    """Create single variable supporting PuLP 3 and PuLP 4."""
    if hasattr(prob, "add_variable"):
        return prob.add_variable(name=name, cat=cat, lowBound=lowBound, upBound=upBound)
    else:
        return pulp.LpVariable(name, cat=cat, lowBound=lowBound, upBound=upBound)


def _solve_problem(prob: pulp.LpProblem):
    """Solve problem adaptively supporting both PuLP 3 and PuLP 4."""
    if hasattr(pulp, "PULP_CBC_CMD"):
        try:
            return prob.solve(pulp.PULP_CBC_CMD(msg=0))
        except Exception:
            pass
    return prob.solve()


def _is_optimal(solve_res, prob: pulp.LpProblem) -> bool:
    """Check if solve status is optimal across PuLP versions."""
    if hasattr(solve_res, "status"):
        return solve_res.status == 1 or getattr(solve_res, "has_solution", False)
    if solve_res == 1:
        return True
    if getattr(prob, "status", None) == 1:
        return True
    return False


def _prepare_predictions(predictions_df: pd.DataFrame) -> pd.DataFrame:
    """Validate, clean and return a working copy of *predictions_df*."""
    if predictions_df is None or predictions_df.empty:
        logger.warning("predictions_df is empty – returning empty DataFrame")
        return pd.DataFrame(
            columns=[
                "player_id",
                "web_name",
                "position",
                "team",
                "price",
                "predicted_points",
            ]
        )

    required_cols = {
        "player_id",
        "web_name",
        "position",
        "team",
        "price",
        "predicted_points",
    }
    missing = required_cols - set(predictions_df.columns)
    if missing:
        raise ValueError(f"predictions_df missing columns: {missing}")

    df = predictions_df.copy()

    # Clip predicted points to sane range
    df["predicted_points"] = df["predicted_points"].clip(0, 25)

    # Filter unavailable players when the column exists
    if "availability" in df.columns:
        before = len(df)
        df = df[df["availability"] >= 0.25].copy()
        dropped = before - len(df)
        if dropped:
            logger.info("Filtered out %d unavailable players (availability < 0.25)", dropped)

    # Drop rows with NaN in critical columns
    df = df.dropna(subset=["player_id", "position", "price", "predicted_points"])

    # Ensure types
    df["player_id"] = df["player_id"].astype(int)
    df["price"] = df["price"].astype(float)
    df["predicted_points"] = df["predicted_points"].astype(float)

    return df.reset_index(drop=True)


def _player_dict(row: pd.Series) -> dict:
    """Convert a DataFrame row to a player dict."""
    return {
        "player_id": int(row["player_id"]),
        "web_name": str(row["web_name"]),
        "position": str(row["position"]),
        "team": str(row["team"]),
        "price": float(row["price"]),
        "predicted_points": float(row["predicted_points"]),
    }


# ── Starting XI optimisation ────────────────────────────────────────────────

def optimize_starting_xi(squad: List[dict]) -> Dict:
    """Select the best starting XI from a 15-player *squad*.

    Rules
    -----
    * Exactly 1 GKP.
    * At least 3 DEF.
    * At least 1 FWD.
    * Outfield formation must be one of ``VALID_FORMATIONS``.
    * Maximise total ``predicted_points`` of the XI.

    Returns
    -------
    dict
        ``starting_xi``, ``bench`` (GKP first, then descending predicted
        points), ``formation``, ``captain``, ``vice_captain``.
    """
    if not squad:
        logger.warning("Empty squad passed to optimize_starting_xi")
        return {
            "starting_xi": [],
            "bench": [],
            "formation": "",
            "captain": {},
            "vice_captain": {},
        }

    # Index players
    players = {i: p for i, p in enumerate(squad)}

    prob = pulp.LpProblem("StartingXI", pulp.LpMaximize)

    # Binary decision variables: 1 = in starting XI
    x = _make_dict_vars(prob, "start", list(players.keys()), cat="Binary")

    # Objective: maximise predicted points of the XI
    prob += pulp.lpSum(x[i] * players[i]["predicted_points"] for i in players)

    # Exactly 11 starters
    prob += pulp.lpSum(x[i] for i in players) == STARTING_XI_SIZE

    # Position constraints
    gkp_ids = [i for i, p in players.items() if p["position"] == "GKP"]
    def_ids = [i for i, p in players.items() if p["position"] == "DEF"]
    mid_ids = [i for i, p in players.items() if p["position"] == "MID"]
    fwd_ids = [i for i, p in players.items() if p["position"] == "FWD"]

    # Exactly 1 GKP
    prob += pulp.lpSum(x[i] for i in gkp_ids) == 1

    # At least 3 DEF, at most 5
    prob += pulp.lpSum(x[i] for i in def_ids) >= 3
    prob += pulp.lpSum(x[i] for i in def_ids) <= 5

    # At least 1 FWD (updated rule), at most 3
    prob += pulp.lpSum(x[i] for i in fwd_ids) >= 1
    prob += pulp.lpSum(x[i] for i in fwd_ids) <= 3

    # MID bounds implied, but add for safety: at least 2 MID, at most 5
    prob += pulp.lpSum(x[i] for i in mid_ids) >= 2
    prob += pulp.lpSum(x[i] for i in mid_ids) <= 5

    # Solve
    solve_res = _solve_problem(prob)

    if not _is_optimal(solve_res, prob):
        logger.warning("Starting XI solver did not reach optimal status – returning heuristic fallback")
        # Heuristic fallback: sort by predicted_points, pick top 11 (naive)
        sorted_squad = sorted(squad, key=lambda p: p["predicted_points"], reverse=True)
        starting_xi = sorted_squad[:STARTING_XI_SIZE]
        bench = sorted_squad[STARTING_XI_SIZE:]
    else:
        starting_xi = [players[i] for i in players if pulp.value(x[i]) > 0.5]
        bench = [players[i] for i in players if pulp.value(x[i]) < 0.5]

    # Determine formation from the starting XI
    pos_counts = {"DEF": 0, "MID": 0, "FWD": 0}
    for p in starting_xi:
        if p["position"] in pos_counts:
            pos_counts[p["position"]] += 1
    formation = f"{pos_counts['DEF']}-{pos_counts['MID']}-{pos_counts['FWD']}"
    if formation not in VALID_FORMATIONS:
        logger.warning("Formation %s not in valid set – continuing anyway", formation)

    # Order bench: bench GKP first, then by predicted_points descending
    bench_gkp = [p for p in bench if p["position"] == "GKP"]
    bench_outfield = sorted(
        [p for p in bench if p["position"] != "GKP"],
        key=lambda p: p["predicted_points"],
        reverse=True,
    )
    bench = bench_gkp + bench_outfield

    # Captain / vice-captain: highest predicted points in starting XI
    xi_sorted = sorted(starting_xi, key=lambda p: p["predicted_points"], reverse=True)
    captain = xi_sorted[0] if xi_sorted else {}
    vice_captain = xi_sorted[1] if len(xi_sorted) > 1 else {}

    return {
        "starting_xi": starting_xi,
        "bench": bench,
        "formation": formation,
        "captain": captain,
        "vice_captain": vice_captain,
    }


# ── Full squad optimisation ─────────────────────────────────────────────────

def optimize_squad(
    predictions_df: pd.DataFrame,
    budget: float = BUDGET,
    existing_squad: Optional[List[int]] = None,
    free_transfers: int = 1,
    transfer_cost: int = 4,
    max_per_team: int = MAX_PER_TEAM,
) -> Dict:
    """Find the optimal 15-player squad maximising expected points.

    Parameters
    ----------
    predictions_df : pd.DataFrame
        Must contain *player_id*, *web_name*, *position*, *team*, *price*,
        *predicted_points*.  Optionally *availability*.
    budget : float
        Total budget in millions (default 100.0).
    existing_squad : list[int] | None
        Player-ids of the current squad.  When provided the solver accounts
        for transfer costs.
    free_transfers : int
        Number of free transfers available.
    transfer_cost : int
        Points penalty per additional transfer beyond *free_transfers*.
    max_per_team : int
        Maximum players allowed from any single team.

    Returns
    -------
    dict
        See module docstring for full schema.
    """
    df = _prepare_predictions(predictions_df)

    if df.empty:
        logger.warning("No players available after filtering – returning empty result")
        return _empty_squad_result()

    existing_set: set = set(existing_squad) if existing_squad else set()

    # ── Build ILP ────────────────────────────────────────────────────────
    prob = pulp.LpProblem("FPL_Squad", pulp.LpMaximize)

    player_ids = df["player_id"].tolist()
    idx_map = {pid: i for i, pid in enumerate(player_ids)}

    # Decision variables: x[pid] = 1 if player is selected
    x = _make_dict_vars(prob, "sel", player_ids, cat="Binary")

    # --- Transfer penalty modelling ---
    # If we have an existing squad we introduce a helper variable for the
    # number of *new* players (transfers in).
    if existing_set:
        # t[pid] = 1 if pid is selected AND pid was NOT in existing squad
        # For players already in the squad, t[pid] is fixed to 0.
        t = {}
        for pid in player_ids:
            if pid in existing_set:
                t[pid] = 0  # keeping, not a transfer
            else:
                t[pid] = _make_var(prob, f"trans_{pid}", cat="Binary")
                # Link: t[pid] == x[pid] (since player was not in squad,
                # selecting them IS a transfer)
                prob += t[pid] == x[pid]

        num_transfers = pulp.lpSum(
            t[pid] for pid in player_ids if not isinstance(t[pid], (int, float))
        )

        # Extra transfers above free_transfers incur a cost.
        # We model this via an auxiliary variable `extra` >= 0 with
        #   extra >= num_transfers - free_transfers
        extra = _make_var(prob, "extra_transfers", lowBound=0, cat="Integer")
        prob += extra >= num_transfers - free_transfers
        # Also ensure extra is 0 when transfers <= free_transfers
        # (the >= constraint plus minimisation via objective handles this)

        # Objective: maximise predicted points minus transfer penalty
        prob += (
            pulp.lpSum(
                x[pid] * float(df.loc[idx_map[pid], "predicted_points"])
                for pid in player_ids
            )
            - transfer_cost * extra
        )
    else:
        # No existing squad – simple objective
        prob += pulp.lpSum(
            x[pid] * float(df.loc[idx_map[pid], "predicted_points"])
            for pid in player_ids
        )

    # ── Constraints ──────────────────────────────────────────────────────

    # 1. Budget
    prob += (
        pulp.lpSum(
            x[pid] * float(df.loc[idx_map[pid], "price"]) for pid in player_ids
        )
        <= budget
    )

    # 2. Position requirements (exactly N per position)
    for pos, req in POSITION_REQUIREMENTS.items():
        pos_pids = df.loc[df["position"] == pos, "player_id"].tolist()
        prob += pulp.lpSum(x[pid] for pid in pos_pids) == req

    # 3. Squad size
    prob += pulp.lpSum(x[pid] for pid in player_ids) == SQUAD_SIZE

    # 4. Max per team
    for team_name in df["team"].unique():
        team_pids = df.loc[df["team"] == team_name, "player_id"].tolist()
        prob += pulp.lpSum(x[pid] for pid in team_pids) <= max_per_team

    # ── Solve ────────────────────────────────────────────────────────────
    solve_res = _solve_problem(prob)

    if not _is_optimal(solve_res, prob):
        logger.warning("Squad optimiser did not reach optimal status – returning empty result")
        return _empty_squad_result()

    # ── Extract solution ─────────────────────────────────────────────────
    selected_pids = [pid for pid in player_ids if pulp.value(x[pid]) > 0.5]
    squad_df = df[df["player_id"].isin(selected_pids)].copy()
    squad_df = squad_df.sort_values("predicted_points", ascending=False)

    squad_list: List[dict] = [_player_dict(row) for _, row in squad_df.iterrows()]

    # Starting XI, bench, captain, formation
    xi_result = optimize_starting_xi(squad_list)

    total_cost = round(squad_df["price"].sum(), 1)

    # Expected points: starting XI points + captain bonus (captain counted twice)
    captain = xi_result["captain"]
    expected_pts = sum(p["predicted_points"] for p in xi_result["starting_xi"])
    if captain:
        expected_pts += captain["predicted_points"]  # captain earns double
    expected_pts = round(expected_pts, 2)

    # Transfers in / out
    transfers_in: List[dict] = []
    transfers_out: List[dict] = []
    pts_deducted = 0
    if existing_set:
        selected_set = set(selected_pids)
        new_pids = selected_set - existing_set
        removed_pids = existing_set - selected_set

        transfers_in = [
            _player_dict(squad_df[squad_df["player_id"] == pid].iloc[0])
            for pid in new_pids
            if pid in squad_df["player_id"].values
        ]
        # For transfers out we need player info from the original df
        for pid in removed_pids:
            row = df[df["player_id"] == pid]
            if not row.empty:
                transfers_out.append(_player_dict(row.iloc[0]))
            else:
                transfers_out.append({"player_id": pid})

        num_actual = len(new_pids)
        extra_count = max(0, num_actual - free_transfers)
        pts_deducted = extra_count * transfer_cost

    return {
        "squad": squad_list,
        "starting_xi": xi_result["starting_xi"],
        "bench": xi_result["bench"],
        "captain": xi_result["captain"],
        "vice_captain": xi_result["vice_captain"],
        "formation": xi_result["formation"],
        "total_cost": total_cost,
        "expected_points": expected_pts,
        "transfers_in": transfers_in,
        "transfers_out": transfers_out,
        "transfer_cost": pts_deducted,
    }


# ── Transfer recommendations ────────────────────────────────────────────────

def recommend_transfers(
    predictions_df: pd.DataFrame,
    current_squad: List[int],
    bank: float = 0.0,
    free_transfers: int = 1,
    max_transfers: int = 3,
    transfer_cost: int = 4,
) -> List[Dict]:
    """Recommend the best transfers for the upcoming gameweek.

    For each number of transfers from 1 to *max_transfers*, the function
    finds the optimal squad allowing exactly that many changes and computes
    the net expected-points gain after deducting transfer costs.

    Parameters
    ----------
    predictions_df : pd.DataFrame
        Predictions with at least the standard columns.
    current_squad : list[int]
        Player-ids currently in the squad.
    bank : float
        Money in the bank (added to budget).
    free_transfers : int
        Available free transfers.
    max_transfers : int
        Maximum number of transfers to evaluate.
    transfer_cost : int
        Points penalty per extra transfer.

    Returns
    -------
    list[dict]
        One entry per transfer count; the ``recommended`` flag marks the
        option with the best net points gain.
    """
    df = _prepare_predictions(predictions_df)
    if df.empty or not current_squad:
        logger.warning("Cannot recommend transfers – empty data or squad")
        return []

    current_set = set(current_squad)

    # Current squad value → effective budget
    current_squad_df = df[df["player_id"].isin(current_set)]
    current_value = current_squad_df["price"].sum() if not current_squad_df.empty else 0.0
    effective_budget = current_value + bank

    # Baseline: current squad expected points (optimise XI from current squad)
    current_squad_players = [
        _player_dict(row) for _, row in current_squad_df.iterrows()
    ]
    if len(current_squad_players) < SQUAD_SIZE:
        logger.warning(
            "Only %d of %d current squad players found in predictions",
            len(current_squad_players),
            SQUAD_SIZE,
        )

    baseline_xi = optimize_starting_xi(current_squad_players)
    baseline_pts = sum(p["predicted_points"] for p in baseline_xi["starting_xi"])
    if baseline_xi["captain"]:
        baseline_pts += baseline_xi["captain"]["predicted_points"]

    options: List[Dict] = []

    for n in range(1, max_transfers + 1):
        # Build a constrained optimisation allowing exactly n transfers
        result = _optimize_with_exact_transfers(
            df=df,
            current_squad=current_set,
            budget=effective_budget,
            num_transfers=n,
            free_transfers=free_transfers,
            transfer_cost=transfer_cost,
        )
        if result is None:
            continue

        new_expected = result["expected_points"]
        pts_penalty = max(0, n - free_transfers) * transfer_cost
        points_gain = round(new_expected - baseline_pts - pts_penalty, 2)

        options.append(
            {
                "num_transfers": n,
                "transfers_in": result["transfers_in"],
                "transfers_out": result["transfers_out"],
                "points_gain": points_gain,
                "new_squad_expected": round(new_expected, 2),
                "recommended": False,
            }
        )

    # Mark the option with the highest points_gain as recommended
    if options:
        best = max(options, key=lambda o: o["points_gain"])
        best["recommended"] = True

    return options


def _optimize_with_exact_transfers(
    df: pd.DataFrame,
    current_squad: set,
    budget: float,
    num_transfers: int,
    free_transfers: int,
    transfer_cost: int,
) -> Optional[Dict]:
    """Solve for the optimal squad allowing exactly *num_transfers* changes."""
    prob = pulp.LpProblem(f"FPL_Transfer_{num_transfers}", pulp.LpMaximize)

    player_ids = df["player_id"].tolist()
    idx_map = {pid: i for i, pid in enumerate(player_ids)}

    x = _make_dict_vars(prob, "sel", player_ids, cat="Binary")

    # Objective: maximise predicted points (penalty applied outside solver)
    prob += pulp.lpSum(
        x[pid] * float(df.loc[idx_map[pid], "predicted_points"])
        for pid in player_ids
    )

    # Budget
    prob += (
        pulp.lpSum(
            x[pid] * float(df.loc[idx_map[pid], "price"]) for pid in player_ids
        )
        <= budget
    )

    # Position requirements
    for pos, req in POSITION_REQUIREMENTS.items():
        pos_pids = df.loc[df["position"] == pos, "player_id"].tolist()
        prob += pulp.lpSum(x[pid] for pid in pos_pids) == req

    # Squad size
    prob += pulp.lpSum(x[pid] for pid in player_ids) == SQUAD_SIZE

    # Max per team
    for team_name in df["team"].unique():
        team_pids = df.loc[df["team"] == team_name, "player_id"].tolist()
        prob += pulp.lpSum(x[pid] for pid in team_pids) <= MAX_PER_TEAM

    # Exactly num_transfers new players (not in current squad)
    new_pids = [pid for pid in player_ids if pid not in current_squad]
    prob += pulp.lpSum(x[pid] for pid in new_pids) == num_transfers

    # Solve
    solve_res = _solve_problem(prob)

    if not _is_optimal(solve_res, prob):
        logger.info(
            "No feasible solution for exactly %d transfers", num_transfers
        )
        return None

    selected_pids = [pid for pid in player_ids if pulp.value(x[pid]) > 0.5]
    squad_df = df[df["player_id"].isin(selected_pids)].sort_values(
        "predicted_points", ascending=False
    )
    squad_list = [_player_dict(row) for _, row in squad_df.iterrows()]

    xi_result = optimize_starting_xi(squad_list)
    captain = xi_result["captain"]
    expected_pts = sum(p["predicted_points"] for p in xi_result["starting_xi"])
    if captain:
        expected_pts += captain["predicted_points"]

    selected_set = set(selected_pids)
    in_pids = selected_set - current_squad
    out_pids = current_squad - selected_set

    transfers_in = [
        _player_dict(squad_df[squad_df["player_id"] == pid].iloc[0])
        for pid in in_pids
        if pid in squad_df["player_id"].values
    ]
    transfers_out: List[dict] = []
    for pid in out_pids:
        row = df[df["player_id"] == pid]
        if not row.empty:
            transfers_out.append(_player_dict(row.iloc[0]))
        else:
            transfers_out.append({"player_id": pid})

    return {
        "expected_points": expected_pts,
        "transfers_in": transfers_in,
        "transfers_out": transfers_out,
    }


# ── Empty-result helper ─────────────────────────────────────────────────────

def _empty_squad_result() -> Dict:
    """Return a valid but empty squad result dict."""
    return {
        "squad": [],
        "starting_xi": [],
        "bench": [],
        "captain": {},
        "vice_captain": {},
        "formation": "",
        "total_cost": 0.0,
        "expected_points": 0.0,
        "transfers_in": [],
        "transfers_out": [],
        "transfer_cost": 0,
    }
