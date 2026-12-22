"""
FPL Analyst — Multi-Gameweek Transfer Planner Engine (5 and 10 GW Horizons).

Solves multi-period transfer planning using Beam Search across rolling gameweek horizons:
- Evaluates transfer timing: Transfer Now vs Roll Free Transfer vs Dual Moves vs Hits (-4 pts).
- Models official FPL free-transfer accumulation (rolling up to 5 banked FTs).
- Incorporates dynamic fixture difficulty, Blank Gameweeks (0 xP), and Double Gameweeks (2x xP).
- Enforces strict FPL squad composition, club limits (max 3 per team), and selling price economics.
- Applies time-decay discounting (gamma=0.96) to account for prediction uncertainty.
- Generates and compares multiple strategic archetypes:
  1. Recommended Optimal Path (Balanced Multi-Period)
  2. Patient / Zero-Hit Path (Roll-heavy, strict no-hit preservation)
  3. Aggressive Path (Short-term high-upside moves with calculated hits)
  4. Hold / Roll Benchmark (Baseline squad with 0 transfers)
"""

from __future__ import annotations

import copy
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from fpl_analyst.config import (
    BUDGET,
    MAX_PER_TEAM,
    POSITION_REQUIREMENTS,
    SQUAD_SIZE,
    STARTING_XI_SIZE,
    TRANSFER_HIT_COST,
    VALID_FORMATIONS,
)
from fpl_analyst.optimization.transfers import (
    compute_multi_gw_projection,
    diagnose_squad_problems,
    find_replacement_candidates,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Fast Starting XI Formation Evaluator
# --------------------------------------------------------------------------- #

_VALID_OUTFIELD_FORMATIONS = [
    (3, 5, 2),
    (3, 4, 3),
    (4, 4, 2),
    (4, 3, 3),
    (4, 5, 1),
    (5, 3, 2),
    (5, 4, 1),
    (5, 2, 3),
]


def fast_evaluate_squad_xi(squad: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Fast deterministic starting XI, captain, and bench selector.

    Evaluates all 8 valid FPL formations and returns the configuration that
    maximizes total expected points from the starting XI.
    Runs in < 0.05 milliseconds without external solver overhead.
    """
    if len(squad) < SQUAD_SIZE:
        return {
            "starting_xi": squad,
            "bench": [],
            "formation": "3-5-2",
            "captain": squad[0] if squad else {},
            "vice_captain": squad[1] if len(squad) > 1 else {},
            "xi_points": sum(p.get("predicted_points", 0.0) for p in squad),
            "captain_points": squad[0].get("predicted_points", 0.0) if squad else 0.0,
            "bench_points": 0.0,
            "total_expected_points": sum(p.get("predicted_points", 0.0) for p in squad),
        }

    # Group players by position, sorted by predicted_points descending
    by_pos: Dict[str, List[Dict[str, Any]]] = {"GKP": [], "DEF": [], "MID": [], "FWD": []}
    for p in squad:
        pos = p.get("position", "MID")
        if pos in by_pos:
            by_pos[pos].append(p)

    for pos in by_pos:
        by_pos[pos].sort(key=lambda x: float(x.get("predicted_points", 0.0) or 0.0), reverse=True)

    # GKP: 1 starter, 1 bench
    starting_gkp = by_pos["GKP"][:1]
    bench_gkp = by_pos["GKP"][1:]

    best_score = -1e9
    best_starters: List[Dict[str, Any]] = []
    best_formation_str = "3-5-2"

    for d_cnt, m_cnt, f_cnt in _VALID_OUTFIELD_FORMATIONS:
        if (
            len(by_pos["DEF"]) >= d_cnt
            and len(by_pos["MID"]) >= m_cnt
            and len(by_pos["FWD"]) >= f_cnt
        ):
            chosen_def = by_pos["DEF"][:d_cnt]
            chosen_mid = by_pos["MID"][:m_cnt]
            chosen_fwd = by_pos["FWD"][:f_cnt]

            xi_candidates = starting_gkp + chosen_def + chosen_mid + chosen_fwd
            score = sum(float(p.get("predicted_points", 0.0) or 0.0) for p in xi_candidates)

            if score > best_score:
                best_score = score
                best_starters = xi_candidates
                best_formation_str = f"{d_cnt}-{m_cnt}-{f_cnt}"

    starter_pids = {int(p["player_id"]) for p in best_starters}
    outfield_bench = [p for p in squad if int(p["player_id"]) not in starter_pids and p["position"] != "GKP"]
    outfield_bench.sort(key=lambda x: float(x.get("predicted_points", 0.0) or 0.0), reverse=True)
    bench = bench_gkp + outfield_bench

    # Captain and Vice-Captain from starting XI
    sorted_starters = sorted(best_starters, key=lambda x: float(x.get("predicted_points", 0.0) or 0.0), reverse=True)
    captain = sorted_starters[0] if sorted_starters else {}
    vice_captain = sorted_starters[1] if len(sorted_starters) > 1 else captain

    xi_pts = round(sum(float(p.get("predicted_points", 0.0) or 0.0) for p in best_starters), 2)
    cap_pts = round(float(captain.get("predicted_points", 0.0) or 0.0), 2)
    bench_pts = round(sum(float(p.get("predicted_points", 0.0) or 0.0) for p in bench), 2)

    # Total expected includes XI + Captain's extra 1x points + small bench auto-sub expectation (10%)
    total_pts = round(xi_pts + cap_pts + (0.10 * bench_pts), 2)

    return {
        "starting_xi": best_starters,
        "bench": bench,
        "formation": best_formation_str,
        "captain": captain,
        "vice_captain": vice_captain,
        "xi_points": xi_pts,
        "captain_points": cap_pts,
        "bench_points": bench_pts,
        "total_expected_points": total_pts,
    }


# --------------------------------------------------------------------------- #
# Data Transfer Objects
# --------------------------------------------------------------------------- #

@dataclass
class PlannedTransfer:
    """Details of an individual planned transfer."""

    player_out_id: int
    player_out_name: str
    player_out_pos: str
    player_out_price: float
    player_in_id: int
    player_in_name: str
    player_in_pos: str
    player_in_price: float


@dataclass
class GameweekPlanStep:
    """Action and team performance breakdown for a single gameweek in the plan."""

    gameweek: int
    action_type: str  # "Roll Free Transfer", "1 Transfer", "2 Transfers (-4 pts)", "Wildcard", etc.
    transfers: List[PlannedTransfer]
    free_transfers_start: int
    free_transfers_used: int
    free_transfers_banked: int
    hits_incurred: int
    hit_penalty: int
    bank: float
    squad_value: float
    starting_xi_xp: float
    captain_name: str
    captain_xp: float
    vice_captain_name: str
    bench_xp: float
    gross_points: float
    net_points: float
    discounted_net_points: float
    formation: str = "3-5-2"
    active_chip: Optional[str] = None
    rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MultiGWPlan:
    """Comprehensive multi-gameweek transfer plan across 5 or 10 gameweeks."""

    strategy_name: str
    strategy_badge: str
    description: str
    horizon_gameweeks: int
    start_gw: int
    end_gw: int
    steps: List[GameweekPlanStep]
    total_gross_points: float
    total_net_points: float
    total_discounted_points: float
    total_hits_taken: int
    total_hit_penalty: int
    final_bank: float
    final_free_transfers: int
    key_moves_summary: str
    why_recommended: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["steps"] = [s.to_dict() if hasattr(s, "to_dict") else s for s in self.steps]
        return d


# --------------------------------------------------------------------------- #
# Multi-Gameweek State Representation for Beam Search
# --------------------------------------------------------------------------- #

@dataclass
class _PlannerState:
    squad: List[Dict[str, Any]]
    bank: float
    free_transfers: int
    cumulative_net_points: float = 0.0
    cumulative_discounted_points: float = 0.0
    total_hits: int = 0
    total_hit_penalty: int = 0
    steps: List[GameweekPlanStep] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Multi-Gameweek Transfer Planner Engine
# --------------------------------------------------------------------------- #

class MultiGWTransferPlanner:
    """Non-greedy multi-period transfer planner using beam search across rolling horizons.
    
    Optimized for high execution speed:
    - Pre-builds fast fixture indexes and team mappings once.
    - Pre-filters and ranks candidate replacement pools by position upfront.
    - Avoids repeated pandas DataFrame scanning inside search loops.
    - Caches Starting XI and squad evaluation states.
    - Prunes suboptimal branches with an intelligent beam search.
    """

    def __init__(
        self,
        current_squad: List[Dict[str, Any]],
        bank: float = 0.0,
        free_transfers: int = 1,
        start_gw: int = 11,
        horizon: int = 5,  # 5 or 10 gameweeks
        predictions_by_gw: Optional[Dict[int, pd.DataFrame]] = None,
        fixtures_df: Optional[pd.DataFrame] = None,
        teams_df: Optional[pd.DataFrame] = None,
        discount_gamma: float = 0.96,
        beam_width: int = 6,
    ):
        self.initial_squad = copy.deepcopy(current_squad)
        self.initial_bank = round(float(bank), 1)
        self.initial_ft = max(1, min(5, int(free_transfers)))
        self.start_gw = int(start_gw)
        self.horizon = int(horizon)
        self.end_gw = self.start_gw + self.horizon - 1
        self.predictions_by_gw = predictions_by_gw or {}
        self.fixtures_df = fixtures_df
        self.teams_df = teams_df
        self.gamma = float(discount_gamma)
        self.beam_width = max(3, int(beam_width))

        # Fast lookup indexes built once
        from fpl_analyst.optimization.transfers import build_fixture_index, compute_multi_gw_projection
        self.fixture_index, self.team_name_map, self.team_id_map = build_fixture_index(fixtures_df, teams_df)
        self._compute_multi_gw_proj_fn = compute_multi_gw_projection

        # Precompute player lookups and ranked candidate pools per gameweek
        self.preds_map_by_gw: Dict[int, Dict[int, Dict[str, Any]]] = {}
        self.candidate_pools_by_gw: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}
        self.player_gw_projections: Dict[int, Dict[int, Dict[str, Any]]] = {}
        self._eval_cache: Dict[Tuple[Tuple[int, ...], int], Dict[str, Any]] = {}

        self._precompute_horizon_indexes()

    def _get_gw_predictions(self, gw: int) -> pd.DataFrame:
        """Get predictions for specific gameweek, falling back to base GW if not loaded."""
        if gw in self.predictions_by_gw and not self.predictions_by_gw[gw].empty:
            return self.predictions_by_gw[gw]
        if self.start_gw in self.predictions_by_gw and not self.predictions_by_gw[self.start_gw].empty:
            return self.predictions_by_gw[self.start_gw]
        return pd.DataFrame()

    def _precompute_horizon_indexes(self) -> None:
        """Precompute player maps, projections, and position candidate pools for all gameweeks in horizon."""
        for gw in range(self.start_gw, self.end_gw + 1):
            df = self._get_gw_predictions(gw)
            if df.empty:
                self.preds_map_by_gw[gw] = {}
                self.candidate_pools_by_gw[gw] = {"GKP": [], "DEF": [], "MID": [], "FWD": []}
                self.player_gw_projections[gw] = {}
                continue

            records = df.to_dict("records")
            self.preds_map_by_gw[gw] = {int(r["player_id"]): r for r in records}
            self.player_gw_projections[gw] = {}

            pos_pools: Dict[str, List[Dict[str, Any]]] = {"GKP": [], "DEF": [], "MID": [], "FWD": []}
            for r in records:
                pid = int(r["player_id"])
                pos = str(r.get("position", "MID"))

                proj = self._compute_multi_gw_proj_fn(
                    r,
                    target_gw=gw,
                    fixtures_df=self.fixtures_df,
                    teams_df=self.teams_df,
                    fixture_index=self.fixture_index,
                    team_name_map=self.team_name_map,
                    team_id_map=self.team_id_map,
                )
                self.player_gw_projections[gw][pid] = proj

                if pos not in pos_pools:
                    continue

                status = str(r.get("status", "a")).lower()
                chance = r.get("chance_of_playing")
                # Filter out ruled out or doubtful players from candidate pools
                if status in ("i", "s", "u"):
                    continue
                if chance is not None and pd.notna(chance) and float(chance) < 75:
                    continue

                price = round(float(r.get("price", 5.0)), 1)
                xp_3gw = proj["xp_3gw"]
                val = round(xp_3gw / max(4.0, price), 2)
                form = round(float(r.get("form_3gw", 0.0) or 0.0), 1)

                pos_pools[pos].append({
                    "player_id": pid,
                    "web_name": str(r.get("web_name", f"Player {pid}")),
                    "position": pos,
                    "team": str(r.get("team", "")),
                    "price": price,
                    "predicted_points": proj["xp_1gw"],
                    "xp_1gw": proj["xp_1gw"],
                    "xp_3gw": proj["xp_3gw"],
                    "xp_5gw": proj["xp_5gw"],
                    "value_metric": val,
                    "form": form,
                    "fdr_1": proj["fdr_1"],
                    "fdr_3": proj["fdr_3"],
                    "status": "a",
                    "chance_of_playing": 100,
                })

            # Keep top candidates per position sorted by xP and value
            for pos, limit in [("GKP", 6), ("DEF", 14), ("MID", 16), ("FWD", 12)]:
                pos_pools[pos].sort(key=lambda x: (x["xp_3gw"], x["value_metric"], x["xp_1gw"]), reverse=True)
                pos_pools[pos] = pos_pools[pos][:limit]

            self.candidate_pools_by_gw[gw] = pos_pools

    def _sync_squad_predictions(self, squad: List[Dict[str, Any]], gw: int) -> List[Dict[str, Any]]:
        """Update predicted points and fixtures for current squad players in gameweek gw."""
        preds_map = self.preds_map_by_gw.get(gw, {})
        gw_projs = self.player_gw_projections.get(gw, {})
        synced = []
        for p in squad:
            pid = int(p["player_id"])
            p_copy = dict(p)
            if pid in preds_map:
                row = preds_map[pid]
                p_copy["form"] = float(row.get("form_3gw", p_copy.get("form", 0.0)))
                p_copy["status"] = str(row.get("status", p_copy.get("status", "a")))
                p_copy["chance_of_playing"] = row.get("chance_of_playing", p_copy.get("chance_of_playing", 100))
            if pid in gw_projs:
                proj = gw_projs[pid]
                p_copy["predicted_points"] = proj["xp_1gw"]
                p_copy["xp_1gw"] = proj["xp_1gw"]
                p_copy["xp_3gw"] = proj["xp_3gw"]
                p_copy["xp_5gw"] = proj["xp_5gw"]
                p_copy["fdr_1"] = proj["fdr_1"]
                p_copy["is_blank"] = proj.get("is_blank_next", False)
                p_copy["is_double"] = proj.get("is_double_next", False)
            elif "predicted_points" not in p_copy:
                p_copy["predicted_points"] = 3.0
            synced.append(p_copy)
        return synced

    def _generate_candidate_actions(
        self,
        state: _PlannerState,
        gw: int,
        allow_hits: bool = True,
        max_transfers_per_gw: int = 2,
    ) -> List[Dict[str, Any]]:
        """Generate legal candidate transfer moves (Roll FT, 1 Transfer, 2 Transfers)."""
        actions: List[Dict[str, Any]] = [{
            "action_type": "Roll Free Transfer",
            "transfers_out": [],
            "transfers_in": [],
            "hits": 0,
            "hit_penalty": 0,
            "ft_used": 0,
        }]

        cand_pools = self.candidate_pools_by_gw.get(gw, {})
        if not cand_pools:
            return actions

        # Find problem players in squad: flagged, lowest predicted points, or underperforming
        current_pids = {int(p["player_id"]) for p in state.squad}
        club_counts: Dict[str, int] = {}
        for p in state.squad:
            t = p.get("team", "")
            if t:
                club_counts[t] = club_counts.get(t, 0) + 1

        # Score outgoing urgency: injured/doubtful first, then lowest predicted points
        def _out_urgency(p: Dict[str, Any]) -> float:
            score = 0.0
            st = str(p.get("status", "a")).lower()
            ch = p.get("chance_of_playing", 100)
            if st in ("i", "s") or (ch is not None and float(ch) == 0):
                score += 10.0
            elif st == "d" or (ch is not None and float(ch) < 75):
                score += 5.0
            score += max(0.0, 5.0 - float(p.get("predicted_points", 3.0) or 0.0))
            return score

        sorted_outs = sorted(state.squad, key=_out_urgency, reverse=True)
        top_problem_outs = sorted_outs[:3]

        # ── 1. Single Transfer Actions (1 transfer) ────────────────────────
        hits_1t = max(0, 1 - state.free_transfers)
        if hits_1t == 0 or allow_hits:
            hit_pen_1t = hits_1t * TRANSFER_HIT_COST
            for out_p in top_problem_outs:
                pos = out_p["position"]
                sell_p = float(out_p.get("selling_price") or out_p["price"])
                out_team = out_p.get("team", "")
                max_b = round(sell_p + state.bank, 1)

                pool = cand_pools.get(pos, [])
                eligible = [
                    c for c in pool
                    if c["player_id"] not in current_pids
                    and c["price"] <= max_b
                    and (club_counts.get(c["team"], 0) - (1 if c["team"] == out_team else 0)) < MAX_PER_TEAM
                ]

                for rep in eligible[:3]:
                    gain_1gw = round(rep["xp_1gw"] - float(out_p.get("predicted_points", 3.0)), 1)
                    # Discard replacements with negative immediate gain under hits
                    if hits_1t > 0 and gain_1gw < 0.5:
                        continue

                    actions.append({
                        "action_type": f"1 Transfer ({'-4 pts hit' if hits_1t > 0 else 'Free'})",
                        "transfers_out": [out_p],
                        "transfers_in": [rep],
                        "hits": hits_1t,
                        "hit_penalty": hit_pen_1t,
                        "ft_used": min(1, state.free_transfers),
                    })

        # ── 2. Dual Transfer Actions (2 transfers) ─────────────────────────
        if max_transfers_per_gw >= 2:
            hits_2t = max(0, 2 - state.free_transfers)
            if hits_2t == 0 or (allow_hits and hits_2t <= 1):
                if len(top_problem_outs) >= 2:
                    out1 = top_problem_outs[0]
                    out2 = top_problem_outs[1]
                    s1 = float(out1.get("selling_price") or out1["price"])
                    s2 = float(out2.get("selling_price") or out2["price"])
                    comb_budget = round(s1 + s2 + state.bank, 1)

                    pool1 = [
                        c for c in cand_pools.get(out1["position"], [])
                        if c["player_id"] not in current_pids
                    ][:3]

                    for r1 in pool1:
                        leftover = round(comb_budget - r1["price"], 1)
                        if leftover >= 4.0:
                            pool2 = [
                                c for c in cand_pools.get(out2["position"], [])
                                if c["player_id"] not in current_pids
                                and c["player_id"] != r1["player_id"]
                                and c["price"] <= leftover
                            ][:3]

                            for r2 in pool2:
                                # Validate club counts for dual arrivals
                                t1, t2 = r1["team"], r2["team"]
                                c_delta = dict(club_counts)
                                if out1.get("team") in c_delta:
                                    c_delta[out1["team"]] -= 1
                                if out2.get("team") in c_delta:
                                    c_delta[out2["team"]] -= 1
                                if (c_delta.get(t1, 0) + 1 > MAX_PER_TEAM) or (c_delta.get(t2, 0) + (2 if t1 == t2 else 1) > MAX_PER_TEAM):
                                    continue

                                out1_xp3 = float(out1.get("xp_3gw") or (float(out1.get("predicted_points", 3.0)) * 3.0))
                                out2_xp3 = float(out2.get("xp_3gw") or (float(out2.get("predicted_points", 3.0)) * 3.0))
                                gain_3 = round((r1["xp_3gw"] - out1_xp3) + (r2["xp_3gw"] - out2_xp3), 1)
                                if gain_3 >= (hits_2t * 3.5):
                                    actions.append({
                                        "action_type": f"2 Transfers ({'-4 pts hit' if hits_2t > 0 else 'Free'})",
                                        "transfers_out": [out1, out2],
                                        "transfers_in": [r1, r2],
                                        "hits": hits_2t,
                                        "hit_penalty": hits_2t * TRANSFER_HIT_COST,
                                        "ft_used": min(2, state.free_transfers),
                                    })
                                    break

        return actions

    def _apply_action(
        self,
        state: _PlannerState,
        action: Dict[str, Any],
        gw: int,
        gw_index: int,
        custom_gamma: Optional[float] = None,
    ) -> _PlannerState:
        """Apply a transfer action to state and compute GameweekPlanStep performance."""
        new_squad = copy.deepcopy(state.squad)
        out_pids = {int(p["player_id"]) for p in action["transfers_out"]}
        in_players = action["transfers_in"]

        # Calculate financial delta using selling price
        sell_proceeds = sum(float(p.get("selling_price") or p["price"]) for p in action["transfers_out"])
        buy_cost = sum(float(p["price"]) for p in in_players)
        new_bank = round(state.bank + sell_proceeds - buy_cost, 1)

        # Build new squad list
        if out_pids:
            new_squad = [p for p in new_squad if int(p["player_id"]) not in out_pids]
            for rep in in_players:
                new_squad.append({
                    "player_id": int(rep["player_id"]),
                    "web_name": str(rep["web_name"]),
                    "position": str(rep["position"]),
                    "team": str(rep["team"]),
                    "price": float(rep["price"]),
                    "selling_price": float(rep["price"]),
                    "purchase_price": float(rep["price"]),
                    "predicted_points": float(rep.get("predicted_points") or rep.get("xp_1gw", 4.0)),
                    "xp_1gw": float(rep.get("xp_1gw", rep.get("predicted_points", 4.0))),
                    "xp_3gw": float(rep.get("xp_3gw", 12.0)),
                    "xp_5gw": float(rep.get("xp_5gw", 20.0)),
                    "form": float(rep.get("form", 0.0)),
                    "status": "a",
                    "chance_of_playing": 100,
                })

        # Sync predictions for gameweek gw
        new_squad = self._sync_squad_predictions(new_squad, gw)

        # Optimize Starting XI & Captain for this gameweek (with cache)
        cache_key = (tuple(sorted(int(p["player_id"]) for p in new_squad)), gw)
        if cache_key in self._eval_cache:
            eval_res = self._eval_cache[cache_key]
        else:
            eval_res = fast_evaluate_squad_xi(new_squad)
            self._eval_cache[cache_key] = eval_res

        hits = action["hits"]
        hit_pen = action["hit_penalty"]
        gross_pts = eval_res["total_expected_points"]
        net_pts = round(gross_pts - hit_pen, 2)

        # Discount future points by gamma^(gw_index) to account for uncertainty
        active_gamma = custom_gamma if custom_gamma is not None else self.gamma
        discount_factor = active_gamma ** gw_index
        discounted_net = round(net_pts * discount_factor, 2)

        # Transfer calculations
        ft_start = state.free_transfers
        ft_used = action["ft_used"]
        # FPL Rule: Leftover FTs roll + 1 next week, capped at 5
        ft_next = min(5, max(0, ft_start - ft_used) + 1)

        planned_transfers = []
        for o, i in zip(action["transfers_out"], in_players):
            planned_transfers.append(PlannedTransfer(
                player_out_id=int(o["player_id"]),
                player_out_name=str(o["web_name"]),
                player_out_pos=str(o["position"]),
                player_out_price=float(o.get("selling_price") or o["price"]),
                player_in_id=int(i["player_id"]),
                player_in_name=str(i["web_name"]),
                player_in_pos=str(i["position"]),
                player_in_price=float(i["price"]),
            ))

        # Synthesis of tactical rationale
        if not planned_transfers:
            rationale = f"Rolled free transfer to bank {ft_next} FTs for GW{gw + 1}. Current squad XI offers solid projected returns without taking unnecessary hits."
        elif len(planned_transfers) == 1:
            t = planned_transfers[0]
            rationale = f"Transferred OUT {t.player_out_name} (£{t.player_out_price:.1f}m) for {t.player_in_name} (£{t.player_in_price:.1f}m)."
        else:
            names_out = " & ".join(t.player_out_name for t in planned_transfers)
            names_in = " & ".join(t.player_in_name for t in planned_transfers)
            rationale = f"Dual move: Replaced {names_out} with {names_in} ({'-' + str(hit_pen) + ' pts hit' if hit_pen > 0 else 'Free'})."

        step = GameweekPlanStep(
            gameweek=gw,
            action_type=action["action_type"],
            transfers=planned_transfers,
            free_transfers_start=ft_start,
            free_transfers_used=ft_used,
            free_transfers_banked=ft_next,
            hits_incurred=hits,
            hit_penalty=hit_pen,
            bank=new_bank,
            squad_value=round(sum(float(p.get("selling_price") or p["price"]) for p in new_squad), 1),
            starting_xi_xp=eval_res["xi_points"],
            captain_name=str(eval_res["captain"].get("web_name", "Captain")),
            captain_xp=eval_res["captain_points"],
            vice_captain_name=str(eval_res["vice_captain"].get("web_name", "Vice Captain")),
            bench_xp=eval_res["bench_points"],
            gross_points=gross_pts,
            net_points=net_pts,
            discounted_net_points=discounted_net,
            formation=eval_res["formation"],
            rationale=rationale,
        )

        return _PlannerState(
            squad=new_squad,
            bank=new_bank,
            free_transfers=ft_next,
            cumulative_net_points=round(state.cumulative_net_points + net_pts, 2),
            cumulative_discounted_points=round(state.cumulative_discounted_points + discounted_net, 2),
            total_hits=state.total_hits + hits,
            total_hit_penalty=state.total_hit_penalty + hit_pen,
            steps=state.steps + [step],
        )

    def _run_beam_search(
        self,
        allow_hits: bool = True,
        max_transfers_per_gw: int = 2,
        force_patient_zero_hits: bool = False,
        custom_gamma: Optional[float] = None,
        ft_value: float = 0.8,
    ) -> _PlannerState:
        """Execute multi-period beam search across the rolling horizon."""
        initial_state = _PlannerState(
            squad=copy.deepcopy(self.initial_squad),
            bank=self.initial_bank,
            free_transfers=self.initial_ft,
        )

        beam: List[_PlannerState] = [initial_state]

        for gw_idx, gw in enumerate(range(self.start_gw, self.end_gw + 1)):
            next_beam_candidates: List[_PlannerState] = []

            for current_state in beam:
                actions = self._generate_candidate_actions(
                    state=current_state,
                    gw=gw,
                    allow_hits=(allow_hits and not force_patient_zero_hits),
                    max_transfers_per_gw=max_transfers_per_gw,
                )

                for act in actions:
                    if force_patient_zero_hits and act["hits"] > 0:
                        continue
                    new_st = self._apply_action(
                        current_state,
                        act,
                        gw=gw,
                        gw_index=gw_idx,
                        custom_gamma=custom_gamma,
                    )
                    next_beam_candidates.append(new_st)

            if not next_beam_candidates:
                break

            # Sort by cumulative discounted points + flexibility bonus for banked FTs
            next_beam_candidates.sort(
                key=lambda s: s.cumulative_discounted_points + (ft_value * s.free_transfers),
                reverse=True,
            )

            # Prune beam
            beam = next_beam_candidates[: self.beam_width]

        return beam[0] if beam else initial_state

    # ----------------------------------------------------------------------- #
    # Strategy Profile Generators
    # ----------------------------------------------------------------------- #

    def generate_optimal_plan(self) -> MultiGWPlan:
        """Primary Recommended Optimal Strategy (Balanced Multi-Period)."""
        best_state = self._run_beam_search(allow_hits=True, max_transfers_per_gw=2, ft_value=0.8)
        total_gross = round(sum(s.gross_points for s in best_state.steps), 1)

        key_moves = []
        for s in best_state.steps:
            if s.transfers:
                t_names = " + ".join(f"{t.player_in_name} (in for {t.player_out_name})" for t in s.transfers)
                key_moves.append(f"GW{s.gameweek}: {t_names}")

        summary = "; ".join(key_moves) if key_moves else "Hold & roll strategy across all gameweeks."

        return MultiGWPlan(
            strategy_name="Optimal Multi-Period Strategy",
            strategy_badge="🏆 RECOMMENDED OPTIMAL",
            description=(
                f"Balanced {self.horizon}-Gameweek path maximizing cumulative expected points. "
                "Intelligently rolls free transfers to accumulate 2+ FTs for high-impact double upgrades while avoiding unnecessary -4 hits."
            ),
            horizon_gameweeks=self.horizon,
            start_gw=self.start_gw,
            end_gw=self.end_gw,
            steps=best_state.steps,
            total_gross_points=total_gross,
            total_net_points=best_state.cumulative_net_points,
            total_discounted_points=best_state.cumulative_discounted_points,
            total_hits_taken=best_state.total_hits,
            total_hit_penalty=best_state.total_hit_penalty,
            final_bank=best_state.bank,
            final_free_transfers=best_state.free_transfers,
            key_moves_summary=summary,
            why_recommended=(
                f"Achieves highest risk-adjusted return ({best_state.cumulative_net_points:.1f} net pts) by timing transfers "
                "to align with fixture swings and keeping free-transfer flexibility."
            ),
        )

    def generate_patient_plan(self) -> MultiGWPlan:
        """Patient Zero-Hit Strategy (Strictly no hits, rolls to bank 2+ FTs)."""
        best_state = self._run_beam_search(
            allow_hits=False,
            force_patient_zero_hits=True,
            ft_value=1.2,
        )
        total_gross = round(sum(s.gross_points for s in best_state.steps), 1)

        key_moves = [
            f"GW{s.gameweek}: " + " + ".join(f"{t.player_in_name} for {t.player_out_name}" for t in s.transfers)
            for s in best_state.steps if s.transfers
        ]

        return MultiGWPlan(
            strategy_name="Patient Zero-Hit Path",
            strategy_badge="🛡️ ZERO-HIT PATIENCE",
            description="Strict risk-averse strategy that never incurs -4 hit penalties. Prioritizes rolling free transfers to execute double moves for free.",
            horizon_gameweeks=self.horizon,
            start_gw=self.start_gw,
            end_gw=self.end_gw,
            steps=best_state.steps,
            total_gross_points=total_gross,
            total_net_points=best_state.cumulative_net_points,
            total_discounted_points=best_state.cumulative_discounted_points,
            total_hits_taken=0,
            total_hit_penalty=0,
            final_bank=best_state.bank,
            final_free_transfers=best_state.free_transfers,
            key_moves_summary="; ".join(key_moves) if key_moves else "No transfers committed.",
            why_recommended="Safest strategy for mini-league leaders defending a lead without bleeding hit deductions.",
        )

    def generate_aggressive_plan(self) -> MultiGWPlan:
        """Aggressive Strategy (Exploits immediate fixture swings with calculated hits)."""
        # Beam search with lower discount factor (weighting near-term heavily) and low FT hoarding incentive
        best_state = self._run_beam_search(
            allow_hits=True,
            max_transfers_per_gw=2,
            custom_gamma=0.88,
            ft_value=0.2,
        )
        total_gross = round(sum(s.gross_points for s in best_state.steps), 1)

        key_moves = [
            f"GW{s.gameweek}: " + " + ".join(f"{t.player_in_name} for {t.player_out_name}" for t in s.transfers)
            for s in best_state.steps if s.transfers
        ]

        return MultiGWPlan(
            strategy_name="Aggressive Impact Path",
            strategy_badge="🚀 AGGRESSIVE CHASE",
            description="High-upside strategy willing to take calculated -4 hits to attack immediate short-term fixture swings and Double Gameweeks.",
            horizon_gameweeks=self.horizon,
            start_gw=self.start_gw,
            end_gw=self.end_gw,
            steps=best_state.steps,
            total_gross_points=total_gross,
            total_net_points=best_state.cumulative_net_points,
            total_discounted_points=best_state.cumulative_discounted_points,
            total_hits_taken=best_state.total_hits,
            total_hit_penalty=best_state.total_hit_penalty,
            final_bank=best_state.bank,
            final_free_transfers=best_state.free_transfers,
            key_moves_summary="; ".join(key_moves) if key_moves else "No transfers committed.",
            why_recommended="Targeted for managers chasing large rank deficits who need high variance and explosive differentials.",
        )

    def generate_hold_benchmark(self) -> MultiGWPlan:
        """Hold / Roll Benchmark (Baseline squad with 0 transfers made)."""
        initial_state = _PlannerState(
            squad=copy.deepcopy(self.initial_squad),
            bank=self.initial_bank,
            free_transfers=self.initial_ft,
        )
        current_state = initial_state
        for gw_idx, gw in enumerate(range(self.start_gw, self.end_gw + 1)):
            act = {
                "action_type": "Roll Free Transfer",
                "transfers_out": [],
                "transfers_in": [],
                "hits": 0,
                "hit_penalty": 0,
                "ft_used": 0,
            }
            current_state = self._apply_action(current_state, act, gw=gw, gw_index=gw_idx)

        total_gross = round(sum(s.gross_points for s in current_state.steps), 1)
        return MultiGWPlan(
            strategy_name="Hold / Roll Baseline",
            strategy_badge="⏸️ NO TRANSFERS",
            description="Baseline reference strategy keeping the current squad unchanged across all gameweeks.",
            horizon_gameweeks=self.horizon,
            start_gw=self.start_gw,
            end_gw=self.end_gw,
            steps=current_state.steps,
            total_gross_points=total_gross,
            total_net_points=current_state.cumulative_net_points,
            total_discounted_points=current_state.cumulative_discounted_points,
            total_hits_taken=0,
            total_hit_penalty=0,
            final_bank=current_state.bank,
            final_free_transfers=current_state.free_transfers,
            key_moves_summary="Zero transfers made across horizon.",
            why_recommended="Serves as the objective baseline to quantify exactly how many points your transfer strategy adds.",
        )

    def evaluate_all_strategies(self) -> Dict[str, Any]:
        """Run and compare all strategic multi-gameweek transfer plans."""
        optimal = self.generate_optimal_plan()
        patient = self.generate_patient_plan()
        aggressive = self.generate_aggressive_plan()
        hold = self.generate_hold_benchmark()

        pts_gained_over_hold = round(optimal.total_net_points - hold.total_net_points, 1)

        return {
            "start_gw": self.start_gw,
            "end_gw": self.end_gw,
            "horizon": self.horizon,
            "optimal_plan": optimal.to_dict(),
            "patient_plan": patient.to_dict(),
            "aggressive_plan": aggressive.to_dict(),
            "hold_benchmark": hold.to_dict(),
            "points_gained_over_hold": pts_gained_over_hold,
            "executive_summary": (
                f"Over the next {self.horizon} Gameweeks (GW{self.start_gw}–GW{self.end_gw}), the Optimal Plan is projected to yield "
                f"{optimal.total_net_points:.1f} net points (+{pts_gained_over_hold:.1f} pts advantage over rolling/holding). "
                f"Key strategic driver: {optimal.key_moves_summary}."
            ),
        }
