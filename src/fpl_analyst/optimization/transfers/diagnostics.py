"""Squad problem player diagnostics and urgency scoring."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from fpl_analyst.optimization.transfers.projections import build_fixture_index, compute_multi_gw_projection

logger = logging.getLogger(__name__)


def diagnose_squad_problems(
    squad: List[Dict[str, Any]],
    predictions_df: pd.DataFrame,
    target_gw: int = 11,
    fixtures_df: Optional[pd.DataFrame] = None,
    teams_df: Optional[pd.DataFrame] = None,
    fixture_index: Optional[Dict[Tuple[int, int], List[Dict[str, Any]]]] = None,
    team_name_map: Optional[Dict[int, str]] = None,
    team_id_map: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Inspect all players in a manager's squad and categorize transfer urgency.

    Flags:
    - Red Flag: Ruled Out / Suspended / 0% chance of playing
    - Yellow Flag: Doubtful (<75% chance) or injury news
    - Blank Gameweek: 0 matches in upcoming gameweek
    - Double Gameweek: 2 matches in upcoming gameweek
    - Difficult Fixture Run: 3-GW FDR >= 3.8
    - Ice Cold Form: Form < 2.0 PPG or xP < 2.5
    - Premium Underperformer: Price >= £7.5m with low returns
    """
    if fixture_index is None and fixtures_df is not None and not fixtures_df.empty:
        fixture_index, team_name_map, team_id_map = build_fixture_index(fixtures_df, teams_df)

    preds_map = {int(r["player_id"]): r for r in predictions_df.to_dict("records")} if not predictions_df.empty else {}

    diagnosed = []
    for p in squad:
        pid = int(p.get("player_id", 0))
        pred_row = preds_map.get(pid, {})

        web_name = p.get("web_name") or pred_row.get("web_name", f"Player {pid}")
        pos = p.get("position") or pred_row.get("position", "MID")
        team = p.get("team") or pred_row.get("team", "")
        price = float(p.get("price") or pred_row.get("price", 5.0))
        selling_price = float(p.get("selling_price") or price)
        purchase_price = float(p.get("purchase_price") or price)
        status = str(p.get("status") or pred_row.get("status", "a")).lower()
        news = str(p.get("news") or pred_row.get("news", ""))
        raw_chance = p.get("chance_of_playing")
        if raw_chance is None or pd.isna(raw_chance):
            raw_chance = pred_row.get("chance_of_playing")
        if raw_chance is None or pd.isna(raw_chance):
            raw_chance = pred_row.get("chance_of_playing_next_round")

        chance = float(raw_chance) if raw_chance is not None and pd.notna(raw_chance) else (100.0 if status == "a" else 0.0)
        form = float(p.get("form") or pred_row.get("form_3gw", 0.0) or 0.0)

        merged_attrs = {**pred_row, **p}
        projections = compute_multi_gw_projection(
            merged_attrs,
            target_gw=target_gw,
            fixtures_df=fixtures_df,
            teams_df=teams_df,
            fixture_index=fixture_index,
            team_name_map=team_name_map,
            team_id_map=team_id_map,
        )

        flags = []
        urgency_score = 0

        if status in ("i", "s") or (chance == 0.0 and status != "a"):
            flags.append("🚨 Ruled Out / Suspended (0% Playing Chance)")
            urgency_score += 4
        elif status == "d" or chance < 75.0:
            flags.append(f"⚠️ Doubtful ({int(chance)}% Playing Chance)")
            urgency_score += 3
        elif news:
            flags.append(f"⚠️ Flagged News: {news[:45]}")
            urgency_score += 1

        if projections.get("is_blank_next"):
            flags.append(f"⛔ Blank Gameweek (0 matches in GW{target_gw})")
            urgency_score += 4
        elif projections.get("is_double_next"):
            flags.append(f"🔥 Double Gameweek (2 matches in GW{target_gw})")

        if projections["fdr_3"] >= 3.8:
            flags.append(f"📅 Brutal Fixtures (3-GW FDR: {projections['fdr_3']:.1f})")
            urgency_score += 2
        elif projections["fdr_1"] >= 4.0:
            flags.append(f"📅 Tough Match Next (FDR: {projections['fdr_1']:.0f})")
            urgency_score += 1

        if projections["xp_1gw"] < 2.5:
            flags.append(f"📉 Low Projection ({projections['xp_1gw']:.1f} xP)")
            urgency_score += 1
        if form < 2.0 and price >= 6.0:
            flags.append(f"🧊 Poor Form ({form:.1f} pts/gm)")
            urgency_score += 1

        if urgency_score >= 4:
            urgency_level = "High"
            urgency_badge = "🚨 CRITICAL"
        elif urgency_score >= 2:
            urgency_level = "Medium"
            urgency_badge = "⚠️ CONCERN"
        elif urgency_score >= 1:
            urgency_level = "Low"
            urgency_badge = "ℹ️ MONITOR"
        else:
            urgency_level = "None"
            urgency_badge = "🟢 SOLID"

        diagnosed.append({
            "player_id": pid,
            "web_name": web_name,
            "position": pos,
            "team": team,
            "price": price,
            "selling_price": selling_price,
            "purchase_price": purchase_price,
            "status": status,
            "news": news,
            "chance_of_playing": projections["chance_of_playing"],
            "form": round(form, 1),
            "xp_1gw": projections["xp_1gw"],
            "xp_3gw": projections["xp_3gw"],
            "xp_5gw": projections["xp_5gw"],
            "fdr_1": projections["fdr_1"],
            "fdr_3": projections["fdr_3"],
            "fdr_5": projections["fdr_5"],
            "next_fixtures": projections.get("next_fixtures", []),
            "is_blank_next": projections.get("is_blank_next", False),
            "is_double_next": projections.get("is_double_next", False),
            "urgency_score": urgency_score,
            "urgency_level": urgency_level,
            "urgency_badge": urgency_badge,
            "flags": flags,
            "is_starter": p.get("position_order", 1) <= 11,
        })

    return sorted(diagnosed, key=lambda x: (x["urgency_score"], -x["price"]), reverse=True)
