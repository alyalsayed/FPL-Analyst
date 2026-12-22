"""FPL Captaincy Decision Engine & Probabilistic Simulation Module.

Provides comprehensive captaincy evaluation:
- Primary ranking by projected expected points (xP) for the top 10 candidates.
- Monte Carlo outcome simulation (floor, ceiling, return probability, haul probability).
- Distinct recommendations: Best Overall, Safest Pick, Best Differential, Highest Upside.
- Context-rich metrics: expected minutes, set pieces, penalties, opponent defensive ratings.
- Reliable Vice-Captain selection.
- Historical strategy backtesting (Model xP vs Form vs Ownership vs Actual Best).
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Data Transfer Object
# --------------------------------------------------------------------------- #

@dataclass
class CaptainCandidate:
    """Rich evaluation metrics for an FPL captaincy candidate."""

    player_id: int
    web_name: str
    team: str
    position: str
    price: float
    predicted_points: float          # 1-GW xP
    captain_points_2x: float         # 2x multiplier
    expected_minutes: int
    start_probability_pct: float
    ownership_pct: float
    form_3gw: float
    fixture_difficulty: float
    is_home: bool
    opponent_name: str
    opponent_difficulty: float
    # Set pieces and underlying metrics
    is_penalty_taker: bool
    is_set_piece_taker: bool
    xG_per90: float
    xA_per90: float
    xGI_per90: float
    # Probabilistic Simulation Outcomes
    confidence_pct: float            # Confidence rating %
    floor_p10: float                 # 10th percentile points
    ceiling_p90: float               # 90th percentile points
    return_probability_pct: float    # P(points >= 6)
    haul_probability_pct: float      # P(points >= 10)
    blank_probability_pct: float     # P(points <= 3)
    risk_level: str                  # "Low", "Moderate", "High"
    # Categorization labels
    category_badges: List[str]       # ["Best Overall", "Safest Pick", etc.]
    reason: str                      # Concise data-backed rationale

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Ensure backward compatibility with legacy keys
        d["projected_xp"] = self.predicted_points
        d["confidence"] = self.confidence_pct
        return d


# --------------------------------------------------------------------------- #
# Outcome Simulation Engine
# --------------------------------------------------------------------------- #

def simulate_player_outcomes(
    predicted_points: float,
    expected_minutes: int,
    position: str,
    xG_per90: float,
    xA_per90: float,
    is_penalty_taker: bool,
    fdr: float,
    is_home: bool,
    n_simulations: int = 4000,
    random_seed: Optional[int] = 42,
) -> Dict[str, float]:
    """Simulate point distributions for a candidate using a Poisson/negative binomial model.

    Generates realistic outcomes without fabricating numbers by anchoring on:
    - Base appearance points from expected minutes
    - Goal expectancy derived from position-adjusted xG and penalty duties
    - Assist expectancy derived from xA
    - Clean sheet expectancy for DEF/GKP/MID derived from FDR and home status
    - Bonus point distribution correlated with attacking returns
    """
    rng = np.random.default_rng(random_seed)

    # 1. Minutes distribution
    # If expected minutes >= 80, high probability of playing 60+ (2 pts)
    # If sub risk, chance of appearance <= 59 mins (1 pt) or 0 mins
    mins_frac = max(0.0, min(1.0, expected_minutes / 90.0))
    p_60 = min(0.98, max(0.05, mins_frac * 1.05))
    played_60 = rng.binomial(1, p=p_60, size=n_simulations)
    p_sub = min(0.95, max(0.0, mins_frac * 0.8))
    played_sub = (1 - played_60) * rng.binomial(1, p=p_sub, size=n_simulations)
    appearance_pts = played_60 * 2 + played_sub * 1

    # 2. Goal scoring expectancy per match
    # Scale xG by expected playing time and opponent difficulty
    fdr_factor = 1.0 + (3.0 - fdr) * 0.08  # e.g. FDR 2 -> 1.08x, FDR 4 -> 0.92x
    home_factor = 1.08 if is_home else 0.94
    pen_boost = 0.12 if is_penalty_taker else 0.0

    eff_xg = max(0.02, (xG_per90 + pen_boost) * (expected_minutes / 90.0) * fdr_factor * home_factor)
    eff_xa = max(0.02, xA_per90 * (expected_minutes / 90.0) * fdr_factor * home_factor)

    # Goals and Assists via Poisson process
    goals = rng.poisson(lam=eff_xg, size=n_simulations)
    assists = rng.poisson(lam=eff_xa, size=n_simulations)

    # Goal points vary by position
    if position == "FWD":
        goal_pts = goals * 4
    elif position == "MID":
        goal_pts = goals * 5
    elif position in ("DEF", "GKP"):
        goal_pts = goals * 6
    else:
        goal_pts = goals * 4

    assist_pts = assists * 3

    # 3. Clean sheets
    if position in ("DEF", "GKP"):
        cs_prob = max(0.10, min(0.65, 0.40 + (3.0 - fdr) * 0.08 + (0.05 if is_home else -0.05)))
        clean_sheets = rng.binomial(1, p=cs_prob, size=n_simulations) * played_60
        cs_pts = clean_sheets * 4
    elif position == "MID":
        cs_prob = max(0.10, min(0.60, 0.35 + (3.0 - fdr) * 0.06 + (0.04 if is_home else -0.04)))
        clean_sheets = rng.binomial(1, p=cs_prob, size=n_simulations) * played_60
        cs_pts = clean_sheets * 1
    else:
        cs_pts = np.zeros(n_simulations)

    # 4. Bonus points (strongly correlated with goal + assist hauls)
    total_gi = goals + assists
    bonus = np.zeros(n_simulations, dtype=int)
    # Haulers (2+ GI) have very high bonus chance (2 or 3 pts)
    haul_mask = total_gi >= 2
    single_gi_mask = total_gi == 1
    zero_gi_mask = total_gi == 0

    bonus[haul_mask] = rng.choice([2, 3], size=np.sum(haul_mask), p=[0.35, 0.65]) if np.sum(haul_mask) > 0 else 0
    bonus[single_gi_mask] = rng.choice([0, 1, 2, 3], size=np.sum(single_gi_mask), p=[0.25, 0.30, 0.30, 0.15]) if np.sum(single_gi_mask) > 0 else 0
    bonus[zero_gi_mask] = rng.choice([0, 1], size=np.sum(zero_gi_mask), p=[0.92, 0.08]) if np.sum(zero_gi_mask) > 0 else 0

    # 5. Yellow / Red cards penalty
    cards = rng.binomial(1, p=0.14, size=n_simulations) * -1

    # Total simulated points (uncalibrated)
    sim_pts = appearance_pts + goal_pts + assist_pts + cs_pts + bonus + cards
    sim_pts = np.maximum(0, sim_pts)

    # Calibration scale: adjust simulated points slightly so simulated mean aligns with ML predicted_points
    sim_mean = float(np.mean(sim_pts))
    if sim_mean > 0.1 and predicted_points > 0.5:
        scale = predicted_points / sim_mean
        # Damp scale towards 1.0 to preserve variance characteristics
        damped_scale = 0.5 + 0.5 * scale
        sim_pts = sim_pts * damped_scale

    floor_10 = float(np.percentile(sim_pts, 10))
    ceiling_90 = float(np.percentile(sim_pts, 90))
    return_prob = float(np.mean(sim_pts >= 5.5) * 100.0)
    haul_prob = float(np.mean(sim_pts >= 9.5) * 100.0)
    blank_prob = float(np.mean(sim_pts <= 3.5) * 100.0)
    std_dev = float(np.std(sim_pts))

    # Determine risk category
    if mins_frac < 0.75:
        risk = "High"
    elif std_dev >= 4.2 or fdr >= 4.0:
        risk = "Moderate"
    else:
        risk = "Low"

    return {
        "floor_p10": round(floor_10, 1),
        "ceiling_p90": round(ceiling_90, 1),
        "return_probability_pct": round(return_prob, 1),
        "haul_probability_pct": round(haul_prob, 1),
        "blank_probability_pct": round(blank_prob, 1),
        "std_dev": round(std_dev, 2),
        "risk_level": risk,
    }


# --------------------------------------------------------------------------- #
# Captaincy Decision Engine
# --------------------------------------------------------------------------- #

class CaptaincyEngine:
    """Core evaluation engine ranking and categorizing captain candidates."""

    @staticmethod
    def rank_and_evaluate(
        predictions_df: pd.DataFrame,
        players_df: Optional[pd.DataFrame] = None,
        fixtures_df: Optional[pd.DataFrame] = None,
        teams_df: Optional[pd.DataFrame] = None,
        top_n: int = 10,
        target_gw: int = 11,
    ) -> Dict[str, Any]:
        """Rank top candidates by expected points and categorize recommendations.

        Parameters
        ----------
        predictions_df : pd.DataFrame
            Features and ML predicted points for all players.
        players_df : pd.DataFrame, optional
            Raw FPL players metadata.
        fixtures_df : pd.DataFrame, optional
            Fixtures schedule.
        teams_df : pd.DataFrame, optional
            Teams and strength ratings.
        top_n : int
            Number of candidates to rank (default 10).
        target_gw : int
            Gameweek being evaluated.

        Returns
        -------
        Dict[str, Any]
            Top 10 candidates with simulation outcomes, archetype picks, and vice-captain.
        """
        if predictions_df.empty:
            return {
                "gameweek": target_gw,
                "candidates": [],
                "best_overall": None,
                "safest_pick": None,
                "best_differential": None,
                "highest_upside": None,
                "recommended_vice_captain": None,
            }

        df = predictions_df.copy()

        # Build lookup mappings
        team_id_to_name: Dict[int, str] = {}
        if teams_df is not None and not teams_df.empty:
            for _, t in teams_df.iterrows():
                team_id_to_name[int(t["id"])] = str(t.get("name", t.get("short_name", "")))

        # Build raw player lookup for penalty / set piece attributes
        raw_player_map: Dict[int, Dict[str, Any]] = {}
        if players_df is not None and not players_df.empty:
            for _, p in players_df.iterrows():
                raw_player_map[int(p["id"])] = p.to_dict()

        # Build opponent lookup for target gameweek
        opp_lookup: Dict[int, Dict[str, Any]] = {}
        if fixtures_df is not None and not fixtures_df.empty and "event" in fixtures_df.columns:
            gw_fixtures = fixtures_df[fixtures_df["event"] == target_gw]
            for _, fix in gw_fixtures.iterrows():
                h_id = int(fix["team_h"])
                a_id = int(fix["team_a"])
                h_diff = float(fix.get("team_h_difficulty", 3))
                a_diff = float(fix.get("team_a_difficulty", 3))

                h_name = team_id_to_name.get(h_id, f"Team {h_id}")
                a_name = team_id_to_name.get(a_id, f"Team {a_id}")

                opp_lookup[h_id] = {"opponent": a_name, "difficulty": h_diff, "is_home": True}
                opp_lookup[a_id] = {"opponent": h_name, "difficulty": a_diff, "is_home": False}

        # Step 1: Pre-filter eligible players (available, healthy, with positive predicted points)
        # Avoid players definitively ruled out (availability == 0)
        eligible = df[df.get("availability", 1.0) > 0.1].copy() if "availability" in df.columns else df.copy()

        # Sort purely by predicted points (ML Expected Points)
        eligible = eligible.sort_values("predicted_points", ascending=False)
        top_candidates_df = eligible.head(max(top_n, 15)).copy()

        candidates: List[CaptainCandidate] = []

        for _, row in top_candidates_df.iterrows():
            pid = int(row["player_id"])
            p_raw = raw_player_map.get(pid, {})

            xp = float(row.get("predicted_points", 0.0))
            avail = float(row.get("availability", 1.0))
            expected_mins = int(round(avail * 90.0))
            start_prob = round(avail * 100.0, 1)

            # Fixture context
            team_str = str(row.get("team", ""))
            fdr = float(row.get("fixture_difficulty_next_1", 3.0))
            is_home = bool(row.get("is_home_next", 1))

            opp_info = opp_lookup.get(int(p_raw.get("team_id", p_raw.get("team", 0))), {})
            opp_name = opp_info.get("opponent", "Opponent")
            if opp_name == "Opponent" and "short_name" in row:
                opp_name = f"GW{target_gw} Fixture"

            # Set-piece / penalty role detection
            pen_order = p_raw.get("penalties_order")
            is_pen_taker = bool(pen_order is not None and pen_order == 1)
            fk_order = p_raw.get("direct_freekicks_order")
            corner_order = p_raw.get("corners_and_indirect_freekicks_order")
            is_set_piece = bool(
                (fk_order is not None and fk_order <= 2)
                or (corner_order is not None and corner_order <= 2)
            )

            # Underlying metrics
            xg_90 = float(row.get("xG_per90", 0.0))
            xa_90 = float(row.get("xA_per90", 0.0))
            xgi_90 = round(xg_90 + xa_90, 2)

            pos = str(row.get("position", "MID"))
            own = float(row.get("ownership_pct", 0.0))
            form = float(row.get("form_3gw", 0.0))

            # Run outcome simulation
            sim_stats = simulate_player_outcomes(
                predicted_points=xp,
                expected_minutes=expected_mins,
                position=pos,
                xG_per90=xg_90,
                xA_per90=xa_90,
                is_penalty_taker=is_pen_taker,
                fdr=fdr,
                is_home=is_home,
            )

            # Confidence score calculation
            conf_base = 70.0
            if is_home:
                conf_base += 10.0
            if fdr <= 2:
                conf_base += 10.0
            elif fdr >= 4:
                conf_base -= 10.0
            if avail >= 0.9:
                conf_base += 5.0
            confidence = min(98.0, max(50.0, conf_base))

            # Build tactical justification
            venue_str = "Home" if is_home else "Away"
            pen_str = " • Primary Penalty Taker" if is_pen_taker else (" • On Set-Pieces" if is_set_piece else "")
            fdr_desc = "Favourable" if fdr <= 2 else ("Tough" if fdr >= 4 else "Moderate")

            reason = (
                f"Projected {xp:.1f} xP ({xp * 2:.1f} pts captained). {fdr_desc} {venue_str} match vs {opp_name} (FDR {fdr:.0f}). "
                f"Underlying {xgi_90:.2f} xGI/90, form {form:.1f} pts/gm{pen_str}. "
                f"Ceiling: {sim_stats['ceiling_p90']:.1f} pts, Haul probability: {sim_stats['haul_probability_pct']:.0f}%."
            )

            cand = CaptainCandidate(
                player_id=pid,
                web_name=str(row.get("web_name", f"Player {pid}")),
                team=team_str,
                position=pos,
                price=float(row.get("price", 0.0)),
                predicted_points=round(xp, 2),
                captain_points_2x=round(xp * 2.0, 2),
                expected_minutes=expected_mins,
                start_probability_pct=start_prob,
                ownership_pct=round(own, 1),
                form_3gw=round(form, 1),
                fixture_difficulty=round(fdr, 1),
                is_home=is_home,
                opponent_name=opp_name,
                opponent_difficulty=round(fdr, 1),
                is_penalty_taker=is_pen_taker,
                is_set_piece_taker=is_set_piece,
                xG_per90=round(xg_90, 2),
                xA_per90=round(xa_90, 2),
                xGI_per90=xgi_90,
                confidence_pct=round(confidence, 1),
                floor_p10=sim_stats["floor_p10"],
                ceiling_p90=sim_stats["ceiling_p90"],
                return_probability_pct=sim_stats["return_probability_pct"],
                haul_probability_pct=sim_stats["haul_probability_pct"],
                blank_probability_pct=sim_stats["blank_probability_pct"],
                risk_level=sim_stats["risk_level"],
                category_badges=[],
                reason=reason,
            )
            candidates.append(cand)

        # Slice to top_n primary candidates
        candidates = candidates[:top_n]
        if not candidates:
            return {
                "gameweek": target_gw,
                "candidates": [],
                "best_overall": None,
                "safest_pick": None,
                "best_differential": None,
                "highest_upside": None,
                "recommended_vice_captain": None,
            }

        # Step 2: Assign Distinct Archetype Recommendations
        # 1. Best Overall: Top 1 by pure xP
        best_overall = candidates[0]
        best_overall.category_badges.append("Best Overall")

        # 2. Safest Pick: High start probability (>=85 mins), lowest risk, highest floor, strong FDR
        safe_candidates = [
            c for c in candidates
            if c.expected_minutes >= 80 and c.risk_level in ("Low", "Moderate")
        ]
        if safe_candidates:
            # Sort by floor and start probability
            safest_pick = max(safe_candidates, key=lambda c: (c.floor_p10, c.predicted_points))
        else:
            safest_pick = best_overall

        if "Safest Pick" not in safest_pick.category_badges:
            safest_pick.category_badges.append("Safest Pick")

        # 3. Best Differential: Ownership < 15.0% with highest xP among differentials
        diff_candidates = [c for c in candidates if c.ownership_pct < 15.0]
        if not diff_candidates:
            # Check beyond top 10 if none in top 10
            more_diffs = eligible[eligible.get("ownership_pct", 0) < 15.0]
            if not more_diffs.empty:
                diff_row = more_diffs.iloc[0]
                # Look for them in candidates or allow the lowest ownership in top 10
                lowest_own = min(candidates, key=lambda c: c.ownership_pct)
                best_diff = lowest_own
            else:
                best_diff = min(candidates, key=lambda c: c.ownership_pct)
        else:
            best_diff = max(diff_candidates, key=lambda c: c.predicted_points)

        if "Best Differential" not in best_diff.category_badges:
            best_diff.category_badges.append("Best Differential")

        # 4. Highest Upside: Highest 90th percentile ceiling and haul probability
        upside_candidates = sorted(candidates, key=lambda c: (c.ceiling_p90, c.haul_probability_pct), reverse=True)
        highest_upside = upside_candidates[0]
        if "Highest Upside" not in highest_upside.category_badges:
            highest_upside.category_badges.append("Highest Upside")

        # Step 3: Select Reliable Vice-Captain
        # Vice-captain should be high floor and ideally from a different team or reliable starter
        # If possible, different team than captain so if a match is called off or postponed, vice-captain plays
        vc_candidates = [
            c for c in candidates
            if c.player_id != best_overall.player_id and c.expected_minutes >= 80
        ]
        # Prefer different club than captain for fixture insurance
        diff_club_vc = [c for c in vc_candidates if c.team != best_overall.team]
        if diff_club_vc:
            vice_captain = diff_club_vc[0]
        elif vc_candidates:
            vice_captain = vc_candidates[0]
        elif len(candidates) > 1:
            vice_captain = candidates[1]
        else:
            vice_captain = best_overall

        vice_captain.category_badges.append("Vice-Captain")

        return {
            "gameweek": target_gw,
            "candidates": [c.to_dict() for c in candidates],
            "best_overall": best_overall.to_dict(),
            "safest_pick": safest_pick.to_dict(),
            "best_differential": best_diff.to_dict(),
            "highest_upside": highest_upside.to_dict(),
            "recommended_vice_captain": vice_captain.to_dict(),
        }


# --------------------------------------------------------------------------- #
# Historical Backtesting Engine
# --------------------------------------------------------------------------- #

def backtest_captaincy_strategies(
    historical_gws: List[int],
    history_dict: Dict[int, pd.DataFrame],
    players_df: pd.DataFrame,
    features_per_gw: Dict[int, pd.DataFrame],
) -> Dict[str, Any]:
    """Evaluate performance of different captaincy selection strategies across past gameweeks.

    Strategies compared:
    - Model xP Captain: Selected based on ML model expected points
    - Form Captain: Selected based on recent rolling form (form_3gw)
    - Ownership Captain: Selected based on popularity / overall ownership %
    - Perfect Captain: Retrospective optimal pick (theoretical maximum points)
    """
    results: List[Dict[str, Any]] = []

    model_points = []
    form_points = []
    own_points = []
    perfect_points = []

    for gw in historical_gws:
        feat_df = features_per_gw.get(gw)
        if feat_df is None or feat_df.empty:
            continue

        # Map actual points scored in that gameweek
        actual_pts_map: Dict[int, float] = {}
        for pid, hist in history_dict.items():
            if hist is not None and not hist.empty:
                gw_row = hist[hist.get("round", hist.get("gameweek", 0)) == gw]
                if not gw_row.empty:
                    actual_pts_map[int(pid)] = float(gw_row["total_points"].iloc[0])

        if not actual_pts_map:
            continue

        # Strategy 1: Model xP
        model_pick_row = feat_df.sort_values("predicted_points", ascending=False).iloc[0]
        model_pid = int(model_pick_row["player_id"])
        model_actual = actual_pts_map.get(model_pid, 0.0) * 2.0  # Captain gets 2x

        # Strategy 2: Form Captain
        form_pick_row = feat_df.sort_values("form_3gw", ascending=False).iloc[0]
        form_pid = int(form_pick_row["player_id"])
        form_actual = actual_pts_map.get(form_pid, 0.0) * 2.0

        # Strategy 3: Ownership Captain
        own_pick_row = feat_df.sort_values("ownership_pct", ascending=False).iloc[0]
        own_pid = int(own_pick_row["player_id"])
        own_actual = actual_pts_map.get(own_pid, 0.0) * 2.0

        # Perfect Captain
        top_scorer_pid = max(actual_pts_map.keys(), key=lambda p: actual_pts_map[p])
        perfect_actual = actual_pts_map[top_scorer_pid] * 2.0

        model_points.append(model_actual)
        form_points.append(form_actual)
        own_points.append(own_actual)
        perfect_points.append(perfect_actual)

        results.append({
            "gameweek": gw,
            "model_captain": str(model_pick_row.get("web_name", f"P{model_pid}")),
            "model_points": model_actual,
            "form_captain": str(form_pick_row.get("web_name", f"P{form_pid}")),
            "form_points": form_actual,
            "ownership_captain": str(own_pick_row.get("web_name", f"P{own_pid}")),
            "ownership_points": own_actual,
            "perfect_points": perfect_actual,
        })

    def _stats(pts_list: List[float]) -> Dict[str, float]:
        if not pts_list:
            return {"total_points": 0.0, "avg_points_per_gw": 0.0, "haul_rate_pct": 0.0}
        arr = np.array(pts_list)
        return {
            "total_points": round(float(np.sum(arr)), 1),
            "avg_points_per_gw": round(float(np.mean(arr)), 2),
            "haul_rate_pct": round(float(np.mean(arr >= 16.0)) * 100.0, 1),  # 8+ base = 16+ captain
        }

    return {
        "gameweeks_evaluated": len(results),
        "history": results,
        "summary": {
            "model_xp_strategy": _stats(model_points),
            "form_strategy": _stats(form_points),
            "ownership_strategy": _stats(own_points),
            "theoretical_max": _stats(perfect_points),
        },
    }
