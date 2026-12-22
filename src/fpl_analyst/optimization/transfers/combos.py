"""Dual-transfer combination optimizer for upgrade and enabler pairs."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import pandas as pd

from fpl_analyst.config import MAX_PER_TEAM, SQUAD_SIZE, TRANSFER_HIT_COST
from fpl_analyst.optimization.transfers.projections import build_fixture_index, compute_multi_gw_projection
from fpl_analyst.optimization.transfers.diagnostics import diagnose_squad_problems

logger = logging.getLogger(__name__)


def find_dual_transfer_combos(
    current_squad: List[Dict[str, Any]],
    bank: float,
    free_transfers: int,
    predictions_df: pd.DataFrame,
    target_gw: int = 11,
    fixtures_df: Optional[pd.DataFrame] = None,
    teams_df: Optional[pd.DataFrame] = None,
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """Identify optimal 2-player transfer moves (e.g., Downgrade Enabler + Premium Upgrade)."""
    if len(current_squad) < SQUAD_SIZE or predictions_df.empty:
        return []

    fixture_index, team_name_map, team_id_map = None, {}, {}
    if fixtures_df is not None and not fixtures_df.empty:
        fixture_index, team_name_map, team_id_map = build_fixture_index(fixtures_df, teams_df)

    diagnosed = diagnose_squad_problems(
        current_squad,
        predictions_df,
        target_gw=target_gw,
        fixtures_df=fixtures_df,
        teams_df=teams_df,
        fixture_index=fixture_index,
        team_name_map=team_name_map,
        team_id_map=team_id_map,
    )
    current_pids = {int(p["player_id"]) for p in current_squad}

    club_counts: Dict[str, int] = {}
    for p in current_squad:
        t = p.get("team", "")
        if t:
            club_counts[t] = club_counts.get(t, 0) + 1

    potential_outs = diagnosed[:6]

    status_col = predictions_df["status"].astype(str).str.lower() if "status" in predictions_df.columns else pd.Series("a", index=predictions_df.index)
    chance_col = predictions_df["chance_of_playing"] if "chance_of_playing" in predictions_df.columns else pd.Series(100.0, index=predictions_df.index)
    chance_filled = pd.to_numeric(chance_col, errors="coerce").fillna(100.0)

    avail_mask = (~status_col.isin(["i", "s", "u"])) & (chance_filled >= 75.0)
    preds_avail = predictions_df[avail_mask].copy()

    combos: List[Dict[str, Any]] = []

    for i in range(len(potential_outs)):
        for j in range(i + 1, len(potential_outs)):
            out1 = potential_outs[i]
            out2 = potential_outs[j]

            p1_pos = out1["position"]
            p2_pos = out2["position"]

            p1_sell = float(out1.get("selling_price") if out1.get("selling_price") is not None else out1["price"])
            p2_sell = float(out2.get("selling_price") if out2.get("selling_price") is not None else out2["price"])
            total_budget = round(p1_sell + p2_sell + bank, 1)

            pool1 = preds_avail[
                (preds_avail["position"] == p1_pos) &
                (~preds_avail["player_id"].isin(current_pids))
            ]
            pool2 = preds_avail[
                (preds_avail["position"] == p2_pos) &
                (~preds_avail["player_id"].isin(current_pids))
            ]

            if pool1.empty or pool2.empty:
                continue

            top_in1 = pool1.sort_values("predicted_points", ascending=False).head(4)
            top_in2 = pool2.sort_values("predicted_points", ascending=False).head(4)

            enablers1 = pool1.sort_values("price", ascending=True).head(3)
            enablers2 = pool2.sort_values("price", ascending=True).head(3)

            candidates1 = pd.concat([top_in1, enablers1]).drop_duplicates(subset=["player_id"])
            candidates2 = pd.concat([top_in2, enablers2]).drop_duplicates(subset=["player_id"])

            for _, in1 in candidates1.iterrows():
                in1_pid = int(in1["player_id"])
                in1_price = float(in1["price"])
                in1_team = str(in1.get("team", ""))

                for _, in2 in candidates2.iterrows():
                    in2_pid = int(in2["player_id"])
                    if in1_pid == in2_pid:
                        continue
                    in2_price = float(in2["price"])
                    in2_team = str(in2.get("team", ""))

                    if in1_price + in2_price > total_budget:
                        continue

                    sim_club = dict(club_counts)
                    sim_club[out1["team"]] = max(0, sim_club.get(out1["team"], 0) - 1)
                    sim_club[out2["team"]] = max(0, sim_club.get(out2["team"], 0) - 1)
                    sim_club[in1_team] = sim_club.get(in1_team, 0) + 1
                    sim_club[in2_team] = sim_club.get(in2_team, 0) + 1

                    if any(cnt > MAX_PER_TEAM for cnt in sim_club.values()):
                        continue

                    in1_proj = compute_multi_gw_projection(
                        in1.to_dict(),
                        target_gw=target_gw,
                        fixtures_df=fixtures_df,
                        teams_df=teams_df,
                        fixture_index=fixture_index,
                        team_name_map=team_name_map,
                        team_id_map=team_id_map,
                    )
                    in2_proj = compute_multi_gw_projection(
                        in2.to_dict(),
                        target_gw=target_gw,
                        fixtures_df=fixtures_df,
                        teams_df=teams_df,
                        fixture_index=fixture_index,
                        team_name_map=team_name_map,
                        team_id_map=team_id_map,
                    )

                    gain_1gw = round((in1_proj["xp_1gw"] + in2_proj["xp_1gw"]) - (out1["xp_1gw"] + out2["xp_1gw"]), 2)
                    gain_3gw = round((in1_proj["xp_3gw"] + in2_proj["xp_3gw"]) - (out1["xp_3gw"] + out2["xp_3gw"]), 1)
                    gain_5gw = round((in1_proj["xp_5gw"] + in2_proj["xp_5gw"]) - (out1["xp_5gw"] + out2["xp_5gw"]), 1)

                    hits = max(0, 2 - free_transfers)
                    hit_penalty = hits * TRANSFER_HIT_COST
                    net_gain_3gw = round(gain_3gw - hit_penalty, 2)
                    net_gain_1gw = round(gain_1gw - hit_penalty, 2)

                    if net_gain_3gw <= 0.5:
                        continue

                    is_enabler_combo = (out1["price"] > in1_price and in2_price > out2["price"]) or (out2["price"] > in2_price and in1_price > out1["price"])
                    combo_type = "Downgrade Enabler + Premium Upgrade" if is_enabler_combo else "Dual Fixture Swing Upgrades"

                    if hits == 0:
                        payback = "Free Move (0 hit pts)"
                    elif net_gain_1gw > 0:
                        payback = "Instant Payback (-4 covered in GW1)"
                    elif net_gain_3gw > 0:
                        payback = "3-GW Payback (Net positive over 3 GWs)"
                    else:
                        payback = "Speculative Hit"

                    combos.append({
                        "transfers_out": [
                            {"player_id": out1["player_id"], "web_name": out1["web_name"], "team": out1["team"], "position": out1["position"], "price": out1["price"]},
                            {"player_id": out2["player_id"], "web_name": out2["web_name"], "team": out2["team"], "position": out2["position"], "price": out2["price"]},
                        ],
                        "transfers_in": [
                            {"player_id": in1_pid, "web_name": str(in1["web_name"]), "team": in1_team, "position": p1_pos, "price": in1_price, "xp_1gw": in1_proj["xp_1gw"], "xp_3gw": in1_proj["xp_3gw"]},
                            {"player_id": in2_pid, "web_name": str(in2["web_name"]), "team": in2_team, "position": p2_pos, "price": in2_price, "xp_1gw": in2_proj["xp_1gw"], "xp_3gw": in2_proj["xp_3gw"]},
                        ],
                        "hits_incurred": hits,
                        "hit_penalty": hit_penalty,
                        "gain_1gw": gain_1gw,
                        "gain_3gw": gain_3gw,
                        "gain_5gw": gain_5gw,
                        "net_gain_1gw": net_gain_1gw,
                        "net_gain_3gw": net_gain_3gw,
                        "remaining_bank": round(total_budget - (in1_price + in2_price), 1),
                        "combo_type": combo_type,
                        "payback": payback,
                        "rationale": f"Replaces {out1['web_name']} & {out2['web_name']} with {in1['web_name']} & {in2['web_name']}, netting +{net_gain_3gw:.1f} pts over 3 GWs.",
                    })

    combos.sort(key=lambda x: (x["net_gain_3gw"], x["gain_1gw"]), reverse=True)
    seen = set()
    unique_combos = []
    for c in combos:
        key = (
            tuple(sorted(p["player_id"] for p in c["transfers_out"])),
            tuple(sorted(p["player_id"] for p in c["transfers_in"])),
        )
        if key not in seen:
            seen.add(key)
            unique_combos.append(c)
        if len(unique_combos) >= limit:
            break

    return unique_combos
