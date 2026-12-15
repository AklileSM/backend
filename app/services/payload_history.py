"""Which payloads a robot has had, and since when, so SiteScope can say "new payload".

The history is kept in the robot's presence JSON under ``payload_history`` (top level, beside
``heartbeat``, so a heartbeat never overwrites it):

    {"thermal": {"name": "Thermal camera", "first_seen_at": "2026-12-14T09:00:00+00:00",
                 "baseline": false}, ...}

The robot's first payload report seeds the history silently (``baseline``): what the robot had
when SiteScope first heard about it is not "new". After that, a payload id SiteScope has never
seen on this robot is new for ``NEW_FOR``. Only reported payloads count: a robot that sends no
report at all (old agent) adds nothing.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from app.models import RobotPresence

HISTORY_KEY = "payload_history"
# The ids come from the robot, so the stored set is capped.
MAX_HISTORY = 64
NEW_FOR = timedelta(days=7)


def _parse(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def history_of(presence: RobotPresence | None) -> dict[str, dict[str, Any]]:
    if presence is None or not isinstance(presence.payload_json, dict):
        return {}
    history = presence.payload_json.get(HISTORY_KEY)
    return {k: v for k, v in history.items() if isinstance(v, dict)} if isinstance(history, dict) else {}


def record_sightings(
    presence_payload: dict[str, Any], catalog: list[dict[str, Any]], now: datetime
) -> list[dict[str, Any]]:
    """Add the reported payloads to the history in ``presence_payload`` (changed in place).

    Returns the catalogue entries that are new on this robot (never for the first report).
    """
    reported = [entry for entry in catalog if entry.get("reported")]
    if not reported:
        return []
    existing = presence_payload.get(HISTORY_KEY)
    first_report = not isinstance(existing, dict)
    history = dict(existing) if isinstance(existing, dict) else {}
    stamp = (now if now.tzinfo else now.replace(tzinfo=timezone.utc)).isoformat()
    new: list[dict[str, Any]] = []
    for entry in reported:
        if entry["id"] in history:
            continue
        if len(history) >= MAX_HISTORY:
            break
        history[entry["id"]] = {"name": entry["name"], "first_seen_at": stamp, "baseline": first_report}
        if not first_report:
            new.append(entry)
    presence_payload[HISTORY_KEY] = history
    return new


def annotate(entries: list[dict[str, Any]], presence: RobotPresence | None, now: datetime) -> list[dict[str, Any]]:
    """Catalogue entries with ``first_seen_at`` and ``is_new`` added."""
    history = history_of(presence)
    now = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    out = []
    for entry in entries:
        seen = history.get(entry["id"]) or {}
        first_seen = _parse(seen.get("first_seen_at"))
        is_new = bool(first_seen and not seen.get("baseline") and now - first_seen < NEW_FOR)
        out.append({**entry, "first_seen_at": first_seen.isoformat() if first_seen else None, "is_new": is_new})
    return out
