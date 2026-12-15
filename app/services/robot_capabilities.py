"""Which capture types a robot can do right now.

Built on the payload catalogue (app/services/payload_catalog.py): the robot's drivers describe
what they output, and SiteScope decides what it can show (app/services/shapes.py). A capture
type (an *output*, e.g. "image", "pointcloud", "thermal_image") is available when its payload
is installed and connected; an output with no viewer is still offered, kept for download.

Agents that predate payload reporting send no `payloads`, so nothing is known: the camera and
LiDAR outputs stay available, as before, rather than blocking captures until the robot is
updated. Agents that report today's per-output `payloads` get exactly today's answers.
"""

from __future__ import annotations

from typing import Any

from app.models import RobotPresence
from app.services.payload_catalog import OUTPUT_ALIASES, payload_catalog

# The two outputs every SiteScope robot has had, in the order they are offered. Kept for code
# and messages that name them; the full list now comes from the robot's manifests.
SUPPORTED_OUTPUTS: dict[str, str] = {
    "image": "360° image",
    "pointcloud": "point cloud",
}

_OUTPUT_ALIASES = OUTPUT_ALIASES


def reported_payloads(presence: RobotPresence | None) -> list[dict[str, Any]] | None:
    """The robot's last per-output payload report, or None when it has never sent one."""
    if presence is None or not isinstance(presence.payload_json, dict):
        return None
    heartbeat = presence.payload_json.get("heartbeat")
    payloads = heartbeat.get("payloads") if isinstance(heartbeat, dict) else None
    return [item for item in payloads if isinstance(item, dict)] if isinstance(payloads, list) else None


def capture_capabilities(presence: RobotPresence | None) -> list[dict[str, Any]]:
    """One entry per output the robot's payloads produce:
    {output, label, available, reported, payload_name, reason, payload_id, payload_kind,
     shape, has_viewer, download_only_note}."""
    capabilities = []
    for payload in payload_catalog(presence):
        # A driver that reuses another payload's output name is listed (unavailable, with the
        # reason) but never offers that output: the payload that has the name keeps it.
        if payload.get("clash"):
            continue
        for output in payload["outputs"]:
            capabilities.append({
                "output": output["id"],
                "label": output["label"],
                "available": payload["available"],
                "reported": payload["reported"],
                "payload_name": payload["name"] if payload["reported"] else None,
                "reason": payload["reason"],
                "payload_id": payload["id"],
                "payload_kind": payload["kind"],
                "shape": output["shape"],
                "has_viewer": output["has_viewer"],
                "download_only_note": None if output["has_viewer"] else (
                    "This is kept for download; SiteScope can't display it."
                ),
            })
    return capabilities


def available_outputs(presence: RobotPresence | None) -> list[str]:
    return [item["output"] for item in capture_capabilities(presence) if item["available"]]


def requested_outputs(robot_meta: dict[str, Any] | None, capture_mode: str | None) -> list[str]:
    """The capture types a mission or schedule asks for, read the way the robot agent reads them:
    ``payloads`` (manifest orders), else ``capture_outputs``, else ``capture_mode``."""
    meta = robot_meta or {}
    payloads = meta.get("payloads")
    if isinstance(payloads, list) and payloads:
        outputs: list[str] = []
        for item in payloads:
            if isinstance(item, dict) and isinstance(item.get("outputs"), list):
                for output in item["outputs"]:
                    output = _OUTPUT_ALIASES.get(str(output).strip().lower(), str(output).strip())
                    if output not in outputs:
                        outputs.append(output)
        return outputs
    raw = meta.get("capture_outputs")
    if isinstance(raw, str):
        raw = raw.split(",")
    if isinstance(raw, list):
        wanted = {_OUTPUT_ALIASES.get(str(item).strip().lower()) for item in raw}
        return [output for output in SUPPORTED_OUTPUTS if output in wanted]
    return ["pointcloud"] if (capture_mode or "").lower() == "pointcloud" else ["image"]


def unavailable_detail(presence: RobotPresence | None, outputs: list[str]) -> str | None:
    """Why the robot can't capture `outputs` right now, or None when it can."""
    by_output = {item["output"]: item for item in capture_capabilities(presence)}
    for output in outputs:
        capability = by_output.get(output)
        if capability is None and output not in SUPPORTED_OUTPUTS:
            return f"The robot has no payload that produces {output.replace('_', ' ')}."
        if capability is not None and not capability["available"]:
            return f"The robot can't take a {capability['label']} right now: {capability['reason']}"
    return None
