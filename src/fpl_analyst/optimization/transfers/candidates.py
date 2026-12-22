"""Single-player replacement matching engine with multi-horizon projections."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from fpl_analyst.config import MAX_PER_TEAM, TRANSFER_HIT_COST
from fpl_analyst.optimization.transfers.projections import build_fixture_index, compute_multi_gw_projection

logger = logging.getLogger(__name__)


def find_replacement_candidates(
    outgoing_player: Dict[str, Any],
    current_squad: List[Dict[str, Any]],
    bank: float,
    predictions_df: pd.DataFrame,
    target_gw: int = 11,
    sort_strategy: str = "expected_points",
    max_results: int = 8,
    free_transfers: int = 1,
    fixtures_df: Optional[pd.DataFrame] = None,
    teams_df: Optional[pd.DataFrame] = None,
    fixture_index: Optional[Dict[Tuple[int, int], List[Dict[str, Any]]]] = None,
    team_name_map: Optional[Dict[int, str]] = None,
    team_id_map: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Identify and rank the best replacement players for a specific outgoing player."""
    if predictions_df.empty:
        return []

    out_pid = int(outgoing_player.get("player_id", 0))
    out_pos = str(outgoing_player.get("position", "MID"))
    out_price = float(outgoing_player.get("price", 5.0))
    out_selling_price = float(outgoing_player.get("selling_price") or out_price)
    out_team = str(outgoing_player.get("team", ""))
    max_budget = round(out_selling_price + bank, 1)

    if fixture_index is None and fixtures_df is not None and not fixtures_df.empty:
        fixture_index, team_name_map, team_id_map = build_fixture_index(fixtures_df, teams_df)

    current_pids = {int(p["player_id"]) for p in current_squad}
    club_counts: Dict[str, int] = {}
    for p in current_squad:
        t = p.get("team", "")
        if t:
            club_counts[t] = club_counts.get(t, 0) + 1

    if out_team in club_counts:
        club_counts[out_team] = max(0, club_counts[out_team] - 1)

    out_proj = compute_multi_gw_projection(
        outgoing_player,
        target_gw=target_gw,
        fixtures_df=fixtures_df,
        teams_df=teams_df,
        fixture_index=fixture_index,
        team_name_map=team_name_map,
        team_id_map=team_id_map,
    )

    mask = (
        (predictions_df["position"] == out_pos)
        & (predictions_df["price"] <= max_budget)
        & (~predictions_df["player_id"].isin(current_pids))
    )
    if "status" in predictions_df.columns:
        mask = mask & (~predictions_df["status"].isin(["i", "s"]))

    filtered_df = predictions_df[mask]
    if filtered_df.empty:
        return []

    candidates = []
    for row in filtered_df.to_dict("records"):
        pid = int(row["player_id"])
        pos = str(row["position"])
        price = round(float(row.get("price", 5.0)), 1)
        team = str(row.get("team", ""))
        status = str(row.get("status", "a")).lower()
        chance = row.get("chance_of_playing")

        if club_counts.get(team, 0) >= MAX_PER_TEAM:
            continue

        if status in ("i", "s") or (chance is not None and pd.notna(chance) and float(chance) < 75):
            continue

        cand_proj = compute_multi_gw_projection(
            row,
            target_gw=target_gw,
            fixtures_df=fixtures_df,
            teams_df=teams_df,
            fixture_index=fixture_index,
            team_name_map=team_name_map,
            team_id_map=team_id_map,
        )

        gain_1gw = round(cand_proj["xp_1gw"] - out_proj["xp_1gw"], 2)
        gain_3gw = round(cand_proj["xp_3gw"] - out_proj["xp_3gw"], 1)
        gain_5gw = round(cand_proj["xp_5gw"] - out_proj["xp_5gw"], 1)

        price_diff = round(price - out_selling_price, 1)
        rem_bank = round(bank - price_diff, 1)

        hit_penalty = 0 if free_transfers > 0 else TRANSFER_HIT_COST
        net_gain_1gw = round(gain_1gw - hit_penalty, 2)
        net_gain_3gw = round(gain_3gw - hit_penalty, 2)
        net_gain_5gw = round(gain_5gw - hit_penalty, 2)

        if hit_penalty == 0:
            payback_classification = "Free Transfer (No hit required)"
        elif net_gain_1gw > 0:
            payback_classification = f"Instant Payback (-4 hit recouped in GW{target_gw})"
        elif net_gain_3gw > 0:
            payback_classification = "Medium-Term Payback (Recouped over 3 GWs)"
        elif net_gain_5gw > 0:
            payback_classification = "Long-Term Strategic Move (Recouped over 5 GWs)"
        else:
            payback_classification = "Speculative Hit (Negative expected value)"

        form = round(float(row.get("form_3gw", 0.0) or 0.0), 1)
        xg90 = round(float(row.get("xG_per90", 0.0) or 0.0), 2)
        xa90 = round(float(row.get("xA_per90", 0.0) or 0.0), 2)
        xgi90 = round(xg90 + xa90, 2)
        own_pct = round(float(row.get("ownership_pct", 0.0) or 0.0), 1)
        is_diff = own_pct < 15.0

        fdr_swing = round(out_proj["fdr_3"] - cand_proj["fdr_3"], 2)

        reasons = []
        if gain_1gw > 1.5:
            reasons.append(f"+{gain_1gw:.1f} immediate xP upgrade in GW{target_gw}")
        if cand_proj.get("is_double_next"):
            reasons.append(f"Double Gameweek fixture advantage in GW{target_gw}")
        if cand_proj["fdr_3"] <= 2.7:
            reasons.append(f"favorable 3-match fixture run (FDR: {cand_proj['fdr_3']:.1f})")
        if xgi90 >= 0.40:
            reasons.append(f"potent goal/assist involvement ({xgi90:.2f} xGI/90)")
        if form >= 5.0:
            reasons.append(f"outstanding recent form ({form:.1f} pts/game)")
        if price_diff < 0:
            reasons.append(f"frees up £{abs(price_diff):.1f}m for your bank")
        if is_diff and cand_proj["xp_1gw"] >= 4.0:
            reasons.append(f"elite differential ({own_pct:.1f}% ownership)")

        rationale = "; ".join(reasons) if reasons else "Consistent expected points and reliable starting minutes."

        value_metric = round((cand_proj["xp_3gw"] / price) if price > 0 else 0.0, 2)
        diff_metric = round(cand_proj["xp_3gw"] * (1.0 + (15.0 - min(own_pct, 15.0)) / 30.0), 2)

        candidates.append({
            "player_id": pid,
            "web_name": str(row.get("web_name", f"Player {pid}")),
            "position": pos,
            "team": team,
            "price": price,
            "price_diff": price_diff,
            "remaining_bank": rem_bank,
            "xp_1gw": cand_proj["xp_1gw"],
            "xp_3gw": cand_proj["xp_3gw"],
            "xp_5gw": cand_proj["xp_5gw"],
            "gain_1gw": gain_1gw,
            "gain_3gw": gain_3gw,
            "gain_5gw": gain_5gw,
            "hit_penalty": hit_penalty,
            "net_gain_1gw": net_gain_1gw,
            "net_gain_3gw": net_gain_3gw,
            "net_gain_5gw": net_gain_5gw,
            "payback_classification": payback_classification,
            "fdr_1": cand_proj["fdr_1"],
            "fdr_3": cand_proj["fdr_3"],
            "fdr_5": cand_proj["fdr_5"],
            "fdr_swing": fdr_swing,
            "next_fixtures": cand_proj.get("next_fixtures", []),
            "is_blank_next": cand_proj.get("is_blank_next", False),
            "is_double_next": cand_proj.get("is_double_next", False),
            "form": form,
            "xG_per90": xg90,
            "xA_per90": xa90,
            "xGI_per90": xgi90,
            "ownership_pct": own_pct,
            "is_differential": is_diff,
            "value_metric": value_metric,
            "diff_metric": diff_metric,
            "rationale": rationale,
        })

    if sort_strategy == "value":
        candidates.sort(key=lambda x: (x["value_metric"], x["gain_3gw"]), reverse=True)
    elif sort_strategy == "differential":
        candidates.sort(key=lambda x: (x["is_differential"], x["diff_metric"], x["gain_1gw"]), reverse=True)
    elif sort_strategy == "long_term":
        candidates.sort(key=lambda x: (x["gain_5gw"], x["gain_3gw"]), reverse=True)
    elif sort_strategy == "short_term":
        candidates.sort(key=lambda x: (x["gain_1gw"], x["gain_3gw"]), reverse=True)
    else:
        candidates.sort(key=lambda x: (x["gain_3gw"], x["gain_1gw"]), reverse=True)

    return candidates[:max_results]
