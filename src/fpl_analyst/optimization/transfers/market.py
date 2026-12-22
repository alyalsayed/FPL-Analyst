"""Global market transfer radar for top buys, sells, and budget enablers."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional
import pandas as pd

from fpl_analyst.optimization.transfers.projections import build_fixture_index, compute_multi_gw_projection

logger = logging.getLogger(__name__)


def get_market_transfer_targets(
    predictions_df: pd.DataFrame,
    fixtures_df: Optional[pd.DataFrame] = None,
    teams_df: Optional[pd.DataFrame] = None,
    target_gw: int = 11,
    limit: int = 10,
) -> Dict[str, Any]:
    """Identify game-wide best transfer-in and transfer-out candidates."""
    if predictions_df.empty:
        return {
            "gameweek": target_gw,
            "top_transfers_in": [],
            "by_position": {"GKP": [], "DEF": [], "MID": [], "FWD": []},
            "budget_enablers": [],
            "top_transfers_out": [],
        }

    in_candidates = []
    out_candidates = []

    fixture_index, team_name_map, team_id_map = None, {}, {}
    if fixtures_df is not None and not fixtures_df.empty:
        fixture_index, team_name_map, team_id_map = build_fixture_index(fixtures_df, teams_df)

    for _, row in predictions_df.iterrows():
        pid = int(row["player_id"])
        web_name = str(row.get("web_name", f"Player {pid}"))
        pos = str(row.get("position", "MID"))
        team = str(row.get("team", ""))
        price = round(float(row.get("price", 5.0)), 1)
        status = str(row.get("status", "a")).lower()
        news = str(row.get("news") or "")
        chance = row.get("chance_of_playing")
        eff_chance = 100.0 if (chance is None or pd.isna(chance)) else float(chance)
        own_pct = round(float(row.get("ownership_pct", 0.0) or 0.0), 1)
        form = round(float(row.get("form_3gw", 0.0) or 0.0), 1)
        xg90 = round(float(row.get("xG_per90", 0.0) or 0.0), 2)
        xa90 = round(float(row.get("xA_per90", 0.0) or 0.0), 2)
        xgi90 = round(xg90 + xa90, 2)

        proj = compute_multi_gw_projection(
            row.to_dict(),
            target_gw=target_gw,
            fixtures_df=fixtures_df,
            teams_df=teams_df,
            fixture_index=fixture_index,
            team_name_map=team_name_map,
            team_id_map=team_id_map,
        )

        is_available = (status not in ("i", "s", "u")) and (eff_chance >= 75.0)
        value_3gw = round((proj["xp_3gw"] / price) if price > 0 else 0.0, 2)
        value_5gw = round((proj["xp_5gw"] / price) if price > 0 else 0.0, 2)
        fdr_ease = round(max(0.0, 5.0 - proj["fdr_3"]), 2)

        in_score = round(proj["xp_3gw"] * 0.65 + (value_3gw * 2.2) + (xgi90 * 1.5) + (fdr_ease * 0.5), 2)

        in_reasons = []
        if proj["xp_1gw"] >= 5.0:
            in_reasons.append(f"{proj['xp_1gw']:.1f} xP in GW{target_gw}")
        if proj.get("is_double_next"):
            in_reasons.append(f"Double Gameweek fixture boost in GW{target_gw}")
        if proj["fdr_3"] <= 2.7:
            in_reasons.append(f"favorable 3-match run (FDR {proj['fdr_3']:.1f})")
        if xgi90 >= 0.40:
            in_reasons.append(f"{xgi90:.2f} xGI/90 attacking threat")
        if form >= 5.0:
            in_reasons.append(f"strong form ({form:.1f} pts/gm)")
        in_rationale = "; ".join(in_reasons) if in_reasons else "Consistent expected points and reliable starter."

        cand_data = {
            "player_id": pid,
            "web_name": web_name,
            "position": pos,
            "team": team,
            "price": price,
            "status": status,
            "ownership_pct": own_pct,
            "form": form,
            "xG_per90": xg90,
            "xA_per90": xa90,
            "xGI_per90": xgi90,
            "xp_1gw": proj["xp_1gw"],
            "xp_3gw": proj["xp_3gw"],
            "xp_5gw": proj["xp_5gw"],
            "fdr_1": proj["fdr_1"],
            "fdr_3": proj["fdr_3"],
            "fdr_5": proj["fdr_5"],
            "value_3gw": value_3gw,
            "value_5gw": value_5gw,
            "score": in_score,
            "is_differential": own_pct < 15.0,
            "is_blank_next": proj.get("is_blank_next", False),
            "is_double_next": proj.get("is_double_next", False),
            "next_fixtures": proj.get("next_fixtures", []),
            "rationale": in_rationale,
        }

        if is_available and proj["xp_3gw"] >= 4.0:
            in_candidates.append(cand_data)

        urgency_score = 0
        out_reasons = []
        if status in ("i", "s", "u") or eff_chance == 0.0:
            urgency_score += 4
            out_reasons.append("Ruled out / suspended")
        elif status == "d" or eff_chance < 75.0:
            urgency_score += 3
            out_reasons.append(f"Doubtful ({int(eff_chance)}% playing chance)")
        elif news:
            urgency_score += 1
            out_reasons.append(news[:45])

        if proj.get("is_blank_next"):
            urgency_score += 4
            out_reasons.append(f"Blank Gameweek (0 matches in GW{target_gw})")
        elif proj["fdr_3"] >= 3.8:
            urgency_score += 2
            out_reasons.append(f"Brutal 3-match fixture run (FDR {proj['fdr_3']:.1f})")

        if form < 2.5 and price >= 6.0:
            urgency_score += 2
            out_reasons.append(f"Premium underperformer (Form: {form:.1f} pts/gm)")
        elif proj["xp_1gw"] < 2.0 and price >= 5.0:
            urgency_score += 1
            out_reasons.append(f"Low projection ({proj['xp_1gw']:.1f} xP)")

        if urgency_score >= 2 and (own_pct >= 2.5 or price >= 5.5 or urgency_score >= 4):
            out_data = dict(cand_data)
            out_data["urgency_score"] = urgency_score
            out_data["sell_rationale"] = "; ".join(out_reasons)
            out_candidates.append(out_data)

    in_candidates.sort(key=lambda x: (x["score"], x["xp_3gw"]), reverse=True)
    top_transfers_in = in_candidates[:limit]

    by_position = {
        pos: [c for c in in_candidates if c["position"] == pos][:5]
        for pos in ("GKP", "DEF", "MID", "FWD")
    }

    enablers = [
        c for c in in_candidates
        if (c["position"] in ("DEF", "GKP") and c["price"] <= 4.7)
        or (c["position"] in ("MID", "FWD") and c["price"] <= 5.6)
    ]
    enablers.sort(key=lambda x: (x["value_3gw"], x["xp_3gw"]), reverse=True)
    budget_enablers = enablers[:8]

    out_candidates.sort(key=lambda x: (x["urgency_score"], -x["price"], x["fdr_3"]), reverse=True)
    top_transfers_out = out_candidates[:limit]

    return {
        "gameweek": target_gw,
        "top_transfers_in": top_transfers_in,
        "by_position": by_position,
        "budget_enablers": budget_enablers,
        "top_transfers_out": top_transfers_out,
    }
