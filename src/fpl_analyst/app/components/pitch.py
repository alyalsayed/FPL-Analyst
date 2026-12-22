"""Pitch and player card visualization components for Streamlit."""

from __future__ import annotations

from typing import Any, Dict, List


def render_player_card(p: Dict[str, Any], detailed: bool = False) -> str:
    """Generate HTML string for a single player card on the pitch."""
    badge = ""
    if p.get("is_captain"):
        badge = '<span class="badge-c">C</span>'
    elif p.get("is_vice_captain"):
        badge = '<span class="badge-vc">VC</span>'
    elif p.get("bench_role"):
        b_role = p.get("bench_role")
        badge = f'<span style="background: #334155; color: #94a3b8; font-size: 0.62rem; padding: 2px 4px; border-radius: 4px; margin-left: 4px; font-weight: 700;">{b_role}</span>'

    status = p.get("status")
    flag = ""
    if status == "i":
        flag = " 🔴"
    elif status in ("d", "s"):
        flag = " 🟡"

    w_name = p.get("web_name", "")
    t_name = p.get("team", "")
    pr = float(p.get("price", 0.0))
    xp_val = float(p.get("predicted_points", 0.0))

    if detailed:
        pos_code = p.get("position", "")
        fdr_num = p.get("fixture_difficulty_next_1", 3)
        venue_code = "(H)" if p.get("is_home_next") else "(A)"
        return (
            f'<div class="pitch-player" style="width: 120px; padding: 10px 6px;">'
            f'<div style="font-size: 1.3rem;">👕</div>'
            f'<div class="pitch-name">{w_name}{badge}{flag}</div>'
            f'<div class="pitch-team-pos">{t_name} ({pos_code})</div>'
            f'<div style="font-size: 0.7rem; color: #cbd5e1;">FDR {fdr_num} {venue_code}</div>'
            f'<div class="pitch-xp" style="margin-top: 5px;">★ {xp_val:.1f} xP</div>'
            f'</div>'
        )

    return (
        f'<div class="pitch-player">'
        f'<div style="font-size: 1.1rem;">👕</div>'
        f'<div class="pitch-name">{w_name}{badge}{flag}</div>'
        f'<div class="pitch-team-pos">{t_name} • £{pr:.1f}m</div>'
        f'<div class="pitch-xp">{xp_val:.1f} xP</div>'
        f'</div>'
    )


def render_pitch_html(starters: List[Dict[str, Any]], bench: List[Dict[str, Any]], detailed: bool = False) -> str:
    """Construct complete football pitch HTML layout (Starting XI + Substitutes bench)."""
    gkp_row = [p for p in starters if p.get("position") == "GKP"]
    def_row = [p for p in starters if p.get("position") == "DEF"]
    mid_row = [p for p in starters if p.get("position") == "MID"]
    fwd_row = [p for p in starters if p.get("position") == "FWD"]

    gkp_cards = "".join(render_player_card(p, detailed=detailed) for p in gkp_row)
    def_cards = "".join(render_player_card(p, detailed=detailed) for p in def_row)
    mid_cards = "".join(render_player_card(p, detailed=detailed) for p in mid_row)
    fwd_cards = "".join(render_player_card(p, detailed=detailed) for p in fwd_row)
    bench_cards = "".join(render_player_card(p, detailed=detailed) for p in bench)

    container_style = ' style="padding: 30px 20px;"' if detailed else ""
    bench_label_style = ' style="font-weight: 800; color: #94a3b8; font-size: 0.9rem; margin-right: 12px;"' if detailed else ' style="font-weight: 700; color: #94a3b8; font-size: 0.8rem; margin-right: 8px;"'
    bench_label = "SUBSTITUTES:" if detailed else "BENCH:"

    return (
        f'<div class="pitch-container"{container_style}>'
        f'<div class="pitch-line-center"></div>'
        f'<div class="pitch-circle-center"></div>'
        f'<div class="pitch-row">{gkp_cards}</div>'
        f'<div class="pitch-row">{def_cards}</div>'
        f'<div class="pitch-row">{mid_cards}</div>'
        f'<div class="pitch-row">{fwd_cards}</div>'
        f'<div class="pitch-bench">'
        f'<div{bench_label_style}>{bench_label}</div>'
        f'{bench_cards}'
        f'</div>'
        f'</div>'
    )
