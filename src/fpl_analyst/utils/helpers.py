"""Type-safe conversions, sanitization, and normalization utilities."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

import dateutil.parser


def safe_float(val: Any, default: float = 0.0) -> float:
    """Safely cast value to float, handling None, NaN, inf, and strings."""
    if val is None:
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except (ValueError, TypeError):
        return default


def safe_int(val: Any, default: int = 0) -> int:
    """Safely cast value to integer, handling None, NaN, float strings, and out-of-bounds."""
    if val is None:
        return default
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return int(round(f))
    except (ValueError, TypeError):
        return default


def safe_str(val: Any, default: str = "") -> str:
    """Safely cast value to string, handling None and non-string types."""
    if val is None:
        return default
    s = str(val).strip()
    return s if s else default


def normalize_dict_keys(d: Dict[str, Any] | None) -> Tuple[Tuple[str, Any], ...]:
    """Convert dict to canonical sorted tuple representation for consistent hashing."""
    if not d:
        return ()
    return tuple(sorted((k, v) for k, v in d.items() if v is not None))


def _parse_gw_deadline(deadline_raw: Any) -> Optional[datetime]:
    """Parse an ISO-8601 gameweek deadline into a UTC-aware datetime."""
    if not deadline_raw:
        return None
    try:
        dt = dateutil.parser.isoparse(str(deadline_raw))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def resolve_current_gameweek(gameweeks: Any, now: Optional[datetime] = None) -> int:
    """Automatically resolve the active/upcoming Gameweek from FPL API events.

    Uses ``is_next``, ``is_current``, ``finished``, and ``deadline_time`` so that:
    - An upcoming ``is_next`` gameweek whose deadline has not passed is selected.
    - If cached flags are stale past a deadline, the next unfinished gameweek with a
      future deadline is selected automatically.
    - Falls back safely to ``1`` on empty/malformed inputs.
    """
    if gameweeks is None:
        return 1

    if hasattr(gameweeks, "to_dict"):
        records = gameweeks.to_dict(orient="records")
    elif isinstance(gameweeks, list):
        records = gameweeks
    else:
        return 1

    valid = []
    for gw in records:
        if isinstance(gw, dict) and gw.get("id") is not None:
            try:
                gw_id = int(gw["id"])
                valid.append((gw_id, gw))
            except (TypeError, ValueError):
                continue

    if not valid:
        return 1

    valid.sort(key=lambda item: item[0])
    max_gw_id = valid[-1][0]
    ref_now = now.astimezone(timezone.utc) if (now and now.tzinfo) else (
        now.replace(tzinfo=timezone.utc) if now else datetime.now(timezone.utc)
    )

    # 1. Prefer official is_next when its deadline has not already passed
    for gw_id, gw in valid:
        if gw.get("is_next"):
            deadline = _parse_gw_deadline(gw.get("deadline_time"))
            if deadline is None or deadline > ref_now:
                return gw_id

    # 2. Check is_current if unfinished and deadline is still ahead
    for gw_id, gw in valid:
        if gw.get("is_current"):
            deadline = _parse_gw_deadline(gw.get("deadline_time"))
            if not gw.get("finished") and (deadline is None or deadline > ref_now):
                return gw_id
            # Current GW is finished or past deadline: advance to next future-deadline GW
            for next_id, next_gw in valid:
                if next_id > gw_id and not next_gw.get("finished"):
                    next_deadline = _parse_gw_deadline(next_gw.get("deadline_time"))
                    if next_deadline is None or next_deadline > ref_now:
                        return next_id
            return min(gw_id + 1, max_gw_id)

    # 3. Deadline-based fallback for unfinished gameweeks
    for gw_id, gw in valid:
        if not gw.get("finished"):
            deadline = _parse_gw_deadline(gw.get("deadline_time"))
            if deadline is not None and deadline > ref_now:
                return gw_id

    for gw_id, gw in valid:
        if not gw.get("finished"):
            return gw_id

    # 4. End of season: all gameweeks finished
    return max_gw_id
