"""Walkthrough videos: where each stop is in a video recorded along the whole route.

Flexible payload data, part B (PAYLOAD_DATA_PLAN.md, Phase 4 steps 3 and 9). The robot
sends the stop times with the video, inside the file's payload details:

    {"id": "camera", "kind": "camera_360", ...,
     "walkthrough": {"mission_id": "...",
                     "stops": [{"t": 12.4, "label": "boiler", "capture_id": "...", "step_index": 1}, ...]}}

``t`` is seconds from the start of the video. Nothing else is needed on the server: the
markers are kept with the file (no new table) and cleaned here before the page sees them.
"""

from __future__ import annotations

import math
from typing import Any

MAX_STOPS = 500
LABEL_MAX = 120


def clean_walkthrough(raw: Any) -> dict[str, Any] | None:
    """The stop markers, sorted by time; None when there are none worth showing."""
    if not isinstance(raw, dict) or not isinstance(raw.get("stops"), list):
        return None
    stops = []
    for item in raw["stops"][:MAX_STOPS]:
        if not isinstance(item, dict):
            continue
        try:
            t = float(item.get("t"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(t) or t < 0:
            continue
        label = str(item.get("label") or item.get("waypoint_name") or "").strip()[:LABEL_MAX]
        stop: dict[str, Any] = {"t": round(t, 2), "label": label or f"Stop {len(stops) + 1}"}
        if isinstance(item.get("capture_id"), str) and len(item["capture_id"]) <= 64:
            stop["capture_id"] = item["capture_id"]
        if isinstance(item.get("step_index"), int) and not isinstance(item.get("step_index"), bool):
            stop["step_index"] = item["step_index"]
        stops.append(stop)
    if not stops:
        return None
    out: dict[str, Any] = {"stops": sorted(stops, key=lambda s: s["t"])}
    if isinstance(raw.get("mission_id"), str) and len(raw["mission_id"]) <= 64:
        out["mission_id"] = raw["mission_id"]
    return out
