"""The payload catalogue: what each robot can capture, built from its drivers' manifests.

Flexible payload data, Phase 2 (PAYLOAD_DATA_PLAN.md). Each payload driver on the robot
describes itself in a *manifest*, much like an MCP server describing its tools:

    {
      "id": "thermal",                      # driver id, unique on the robot
      "kind": "thermal_camera",             # what sort of payload it is
      "name": "FLIR Lepton 3.5",            # display name
      "connected": false,                   # detection result right now
      "detail": "No UVC device 1e4e:0100",  # why not, or what was found
      "outputs": [                          # what it produces, by shape
        {"id": "thermal_image", "shape": "image", "label": "thermal image"},
        {"id": "radiometric", "shape": "other", "label": "radiometric frame"}
      ],
      "settings": [                         # what an order may choose
        {"key": "palette", "label": "Colour palette", "type": "enum",
         "options": ["iron", "rainbow", "grey"], "default": "iron"},
        {"key": "duration_s", "label": "Recording length", "type": "number",
         "min": 1, "max": 120, "unit": "s"}            # no default: must be asked
      ]
    }

The robot sends every installed driver's manifest in its heartbeat (``payload_drivers``).
SiteScope has no per-device code: menus, order forms, capability checks and the assistant all
read this catalogue.

Availability (agreed decision 5): a payload is offered when its driver is installed, the
payload is connected, and every output it produces has a viewer, or, when some output has no
viewer, it is still offered with the note "kept for download; SiteScope can't display it".

Robots fall into three generations, all supported:

1. No payload report at all (oldest agents): camera and LiDAR are assumed available.
2. Today's report (``payloads``: one entry per output with ``detected``): camera and LiDAR,
   available when detected.
3. Manifests (``payload_drivers``): whatever drivers are installed.

Driver ids ``camera`` and ``lidar`` are the same in all three, so saved orders and schedules
keep working when a robot is upgraded.
"""

from __future__ import annotations

import math
import re
from typing import Any

from app.models import RobotPresence
from app.services.shapes import SHAPES, shape_for

# The two payloads every SiteScope robot has had, as manifests. Used for robots that send no
# manifests (generations 1 and 2) and as the shape of the robot's own camera/LiDAR drivers.
LEGACY_DRIVERS: list[dict[str, Any]] = [
    {
        "id": "camera",
        "kind": "camera_360",
        "name": "360° camera",
        "outputs": [{"id": "image", "shape": "image", "label": "360° image"}],
        "settings": [],
    },
    {
        "id": "lidar",
        "kind": "lidar",
        "name": "LiDAR",
        "outputs": [{"id": "pointcloud", "shape": "pointcloud", "label": "point cloud"}],
        "settings": [],
    },
]

# Old order spellings of the two legacy outputs (robot/robot_agent.py accepts the same).
OUTPUT_ALIASES = {
    "image": "image", "panorama": "image",
    "pointcloud": "pointcloud", "point_cloud": "pointcloud", "pcd": "pointcloud", "lidar": "pointcloud",
}

SETTING_TYPES = ("enum", "number", "integer", "boolean", "string")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,47}$")
MAX_DRIVERS = 32
MAX_OUTPUTS = 16
MAX_SETTINGS = 32


class OrderError(ValueError):
    """A capture order that doesn't fit the robot's manifests (turned into HTTP 422)."""


# ---------------------------------------------------------------------------
# Reading manifests (lenient: a broken manifest is dropped, never fatal)
# ---------------------------------------------------------------------------


def _text(value: Any, limit: int) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text[:limit] if text else None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(float(value)) else None


def clean_setting(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    key = _text(raw.get("key"), 48)
    kind = _text(raw.get("type"), 16)
    if not key or not _ID_RE.match(key) or kind not in SETTING_TYPES:
        return None
    setting: dict[str, Any] = {
        "key": key,
        "label": _text(raw.get("label"), 80) or key.replace("_", " "),
        "type": kind,
        "help": _text(raw.get("help"), 300),
        "unit": _text(raw.get("unit"), 16),
        # The question the assistant asks for it, when the manifest wants its own wording
        # ("You have a 360 camera available. Which direction do you want the video from?").
        "question": _text(raw.get("question"), 200),
    }
    if kind == "enum":
        options = raw.get("options")
        if not isinstance(options, list):
            return None
        cleaned = []
        for option in options[:50]:
            if isinstance(option, dict):
                value = _text(option.get("value"), 64)
                label = _text(option.get("label"), 80) or value
            else:
                value = _text(option, 64)
                label = value
            if value and value not in [o["value"] for o in cleaned]:
                cleaned.append({"value": value, "label": label})
        if not cleaned:
            return None
        setting["options"] = cleaned
    if kind in ("number", "integer"):
        setting["min"] = _number(raw.get("min"))
        setting["max"] = _number(raw.get("max"))
        setting["step"] = _number(raw.get("step"))
    if kind == "string":
        setting["max_length"] = int(_number(raw.get("max_length")) or 200)
    # Which outputs the setting applies to (empty = all of the driver's outputs).
    applies = raw.get("outputs")
    setting["outputs"] = [o for o in (_text(x, 48) for x in applies) if o] if isinstance(applies, list) else []
    if "default" in raw and raw.get("default") is not None:
        try:
            setting["default"] = coerce_setting(setting, raw.get("default"))
        except OrderError:
            return None  # a manifest whose own default is invalid is broken
    return setting


def clean_mount(raw: Any) -> dict[str, float] | None:
    """Where a payload points relative to the 360 camera, so its images can be laid over the
    360 photo (Phase 3 layers). Degrees: yaw (+ = to the left of the camera's front, the same
    sense as the panorama's heading), pitch (+ = up), and the field of view. Manual calibration
    values to start with; anything out of range is dropped."""
    if not isinstance(raw, dict):
        return None
    limits = {"yaw_deg": (-360.0, 360.0), "pitch_deg": (-90.0, 90.0), "hfov_deg": (1.0, 360.0), "vfov_deg": (1.0, 180.0)}
    mount: dict[str, float] = {}
    for key, (low, high) in limits.items():
        value = _number(raw.get(key))
        if value is not None and low <= value <= high:
            mount[key] = value
    if "hfov_deg" not in mount or "vfov_deg" not in mount:
        return None  # without a field of view an image can't be placed
    mount.setdefault("yaw_deg", 0.0)
    mount.setdefault("pitch_deg", 0.0)
    return mount


def clean_manifest(raw: Any) -> dict[str, Any] | None:
    """One driver manifest, normalised; None when it is unusable."""
    if not isinstance(raw, dict):
        return None
    driver_id = _text(raw.get("id"), 48)
    if not driver_id or not _ID_RE.match(driver_id):
        return None
    outputs = []
    for item in (raw.get("outputs") or [])[:MAX_OUTPUTS] if isinstance(raw.get("outputs"), list) else []:
        if not isinstance(item, dict):
            continue
        output_id = _text(item.get("id"), 48)
        if not output_id or not _ID_RE.match(output_id) or output_id in [o["id"] for o in outputs]:
            continue
        shape_key = _text(item.get("shape"), 30) or "other"
        shape = shape_for(shape_key)
        outputs.append({
            "id": output_id,
            "shape": shape.key if shape_key in SHAPES else "other",
            "declared_shape": shape_key if shape_key not in SHAPES else None,
            "label": _text(item.get("label"), 80) or output_id.replace("_", " "),
            "has_viewer": shape.has_viewer and shape_key in SHAPES,
        })
    if not outputs:
        return None
    settings = []
    for item in (raw.get("settings") or [])[:MAX_SETTINGS] if isinstance(raw.get("settings"), list) else []:
        setting = clean_setting(item)
        if setting and setting["key"] not in [s["key"] for s in settings]:
            settings.append(setting)
    connected = raw.get("connected")
    return {
        "id": driver_id,
        "kind": _text(raw.get("kind"), 48) or "payload",
        "name": _text(raw.get("name"), 120) or driver_id,
        "version": _text(raw.get("version"), 32),
        "connected": connected if isinstance(connected, bool) else None,
        "detail": _text(raw.get("detail"), 300),
        "outputs": outputs,
        "settings": settings,
        "mount": clean_mount(raw.get("mount")),
        # Added with the "Add payload" form, so it can be changed and removed there too.
        "added_from_website": raw.get("added_from") == "website",
    }


def _heartbeat(presence: RobotPresence | None) -> dict[str, Any] | None:
    if presence is None or not isinstance(presence.payload_json, dict):
        return None
    heartbeat = presence.payload_json.get("heartbeat")
    return heartbeat if isinstance(heartbeat, dict) else None


def reported_manifests(presence: RobotPresence | None) -> list[dict[str, Any]] | None:
    """Generation 3: the drivers the robot reported, or None when it sends no manifests."""
    heartbeat = _heartbeat(presence)
    raw = heartbeat.get("payload_drivers") if heartbeat else None
    if not isinstance(raw, list):
        return None
    manifests = []
    for item in raw[:MAX_DRIVERS]:
        manifest = clean_manifest(item)
        if manifest and manifest["id"] not in [m["id"] for m in manifests]:
            manifests.append(manifest)
    return _mark_output_clashes(manifests)


BUILT_IN_IDS = ("camera", "lidar")


def _mark_output_clashes(manifests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Output names must be unique on a robot (orders and old agents name outputs, not payloads).

    The built-in camera and LiDAR come first and always keep their outputs; any later driver that
    reuses an output name is marked with ``clash`` (shown as unavailable, never ordered). The
    robot refuses to load such a driver too; this covers agents that don't.
    """
    # Claim in this order (built-ins first), but keep the robot's own order for the list.
    ordered = sorted(manifests, key=lambda m: (m["id"] not in BUILT_IN_IDS, manifests.index(m)))
    owners: dict[str, str] = {}
    marked: dict[str, dict[str, Any]] = {}
    for manifest in ordered:
        clash = next((o for o in manifest["outputs"] if o["id"] in owners), None)
        if clash is not None:
            owner = owners[clash["id"]]
            manifest = {
                **manifest,
                "clash": (
                    f"Not used: its output “{clash['id']}” has the same name as one of the {owner}’s. "
                    "Output names must be unique on a robot; rename it in the driver."
                ),
            }
        else:
            for output in manifest["outputs"]:
                owners[output["id"]] = manifest["name"]
        marked[manifest["id"]] = manifest
    return [marked[m["id"]] for m in manifests]


def reported_legacy_payloads(presence: RobotPresence | None) -> list[dict[str, Any]] | None:
    """Generation 2: today's per-output report, or None when the robot never sent one."""
    heartbeat = _heartbeat(presence)
    payloads = heartbeat.get("payloads") if heartbeat else None
    return [item for item in payloads if isinstance(item, dict)] if isinstance(payloads, list) else None


# ---------------------------------------------------------------------------
# The catalogue
# ---------------------------------------------------------------------------


def _entry(manifest: dict[str, Any], *, connected: bool, reported: bool, detail: str | None) -> dict[str, Any]:
    outputs = manifest["outputs"]
    viewable = all(o["has_viewer"] for o in outputs)
    some_viewable = any(o["has_viewer"] for o in outputs)
    if not connected:
        status = "unavailable"
        reason = detail or f"The {manifest['name']} is not connected."
    else:
        status = "available" if viewable else "download_only"
        reason = None
    note = None
    if connected and not viewable:
        names = ", ".join(o["label"] for o in outputs if not o["has_viewer"])
        note = (
            f"{names[0].upper() + names[1:]} is kept for download; SiteScope can't display it."
            if some_viewable or len(outputs) == 1
            else "This is kept for download; SiteScope can't display it."
        )
    return {
        **manifest,
        "connected": connected,
        "detail": detail,
        "reported": reported,
        "status": status,
        "available": status != "unavailable",
        "reason": reason,
        "download_only_note": note,
        "required_settings": [s["key"] for s in manifest["settings"] if "default" not in s],
    }


def payload_catalog(presence: RobotPresence | None) -> list[dict[str, Any]]:
    """Every payload the robot has a driver for, with what it outputs and accepts, and whether
    it can be ordered right now."""
    manifests = reported_manifests(presence)
    if manifests is not None:
        return [
            _entry(
                m,
                connected=bool(m["connected"]) and not m.get("clash"),
                reported=True,
                detail=m.get("clash") or m["detail"],
            )
            for m in manifests
        ]
    legacy = reported_legacy_payloads(presence)
    entries = []
    for base in LEGACY_DRIVERS:
        manifest = clean_manifest(base)
        if legacy is None:
            entries.append(_entry(manifest, connected=True, reported=False, detail=None))
            continue
        output_id = manifest["outputs"][0]["id"]
        matching = [item for item in legacy if item.get("output") == output_id]
        detected = next((item for item in matching if item.get("detected")), None)
        if detected is not None:
            manifest["name"] = _text(detected.get("name"), 120) or manifest["name"]
            entries.append(_entry(manifest, connected=True, reported=True, detail=_text(detected.get("detail"), 300)))
            continue
        missing = matching[0] if matching else None
        if missing is not None:
            manifest["name"] = _text(missing.get("name"), 120) or manifest["name"]
        detail = _text(missing.get("detail"), 300) if missing else None
        entry = _entry(manifest, connected=False, reported=True, detail=detail)
        if missing is None:
            entry["reason"] = f"The robot has no payload for a {manifest['outputs'][0]['label']}."
        entries.append(entry)
    return entries


def find_payload(catalog: list[dict[str, Any]], payload_id: str) -> dict[str, Any] | None:
    return next((p for p in catalog if p["id"] == payload_id), None)


def output_owner(catalog: list[dict[str, Any]], output_id: str) -> dict[str, Any] | None:
    """The payload that produces an output id (output ids are unique across a robot's drivers
    in practice; the first one wins otherwise)."""
    output_id = OUTPUT_ALIASES.get(output_id, output_id)
    return next(
        (p for p in catalog if not p.get("clash") and any(o["id"] == output_id for o in p["outputs"])), None
    )


# ---------------------------------------------------------------------------
# Orders: robot_meta.payloads = [{"id", "outputs", "settings"}]
# ---------------------------------------------------------------------------


def coerce_setting(setting: dict[str, Any], value: Any) -> Any:
    """Check one setting value against its manifest entry; return it in its proper type."""
    label = setting.get("label") or setting["key"]
    kind = setting["type"]
    if kind == "enum":
        text = str(value).strip() if value is not None else ""
        allowed = [o["value"] for o in setting["options"]]
        if text not in allowed:
            raise OrderError(f"{label} must be one of: {', '.join(allowed)}.")
        return text
    if kind in ("number", "integer"):
        if isinstance(value, bool):
            raise OrderError(f"{label} must be a number.")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise OrderError(f"{label} must be a number.") from None
        if not math.isfinite(number):
            raise OrderError(f"{label} must be a number.")
        if kind == "integer":
            if number != int(number):
                raise OrderError(f"{label} must be a whole number.")
            number = int(number)
        low, high = setting.get("min"), setting.get("max")
        unit = f" {setting['unit']}" if setting.get("unit") else ""
        if low is not None and number < low:
            raise OrderError(f"{label} must be at least {low:g}{unit}.")
        if high is not None and number > high:
            raise OrderError(f"{label} must be at most {high:g}{unit}.")
        return number
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("true", "yes", "on", "1"):
            return True
        if isinstance(value, str) and value.strip().lower() in ("false", "no", "off", "0"):
            return False
        raise OrderError(f"{label} must be yes or no.")
    text = str(value) if value is not None else ""
    if len(text) > setting.get("max_length", 200):
        raise OrderError(f"{label} is too long.")
    return text


def normalize_payload_order(
    catalog: list[dict[str, Any]],
    requested: Any,
    *,
    check_available: bool = True,
) -> list[dict[str, Any]]:
    """Validate ``robot_meta.payloads`` against the manifests and fill in defaults.

    Each item: {"id": payload id, "outputs": [output ids] (default: all), "settings": {...}}.
    Raises OrderError with a plain-English reason. Unknown settings are refused (a typo would
    otherwise be silently ignored); settings without a default must be given.
    """
    if not isinstance(requested, list) or not requested:
        raise OrderError("Choose at least one payload to capture with.")
    normalized: list[dict[str, Any]] = []
    for item in requested:
        if not isinstance(item, dict):
            raise OrderError("Each payload in the order must be an object.")
        payload_id = _text(item.get("id"), 48) or ""
        payload = find_payload(catalog, payload_id)
        if payload is None:
            raise OrderError(f"The robot has no payload called '{payload_id}'.")
        if any(p["id"] == payload_id for p in normalized):
            raise OrderError(f"The {payload['name']} is listed twice.")
        if check_available and not payload["available"]:
            raise OrderError(f"The {payload['name']} can't capture right now: {payload['reason']}")
        known_outputs = [o["id"] for o in payload["outputs"]]
        outputs = item.get("outputs")
        if outputs is None:
            outputs = known_outputs
        if not isinstance(outputs, list) or not outputs:
            raise OrderError(f"Choose what the {payload['name']} should capture.")
        outputs = [OUTPUT_ALIASES.get(str(o).strip().lower(), str(o).strip()) for o in outputs]
        unknown = [o for o in outputs if o not in known_outputs]
        if unknown:
            raise OrderError(f"The {payload['name']} can't produce: {', '.join(unknown)}.")
        outputs = [o for o in known_outputs if o in outputs]  # manifest order, no duplicates
        raw_settings = item.get("settings") or {}
        if not isinstance(raw_settings, dict):
            raise OrderError(f"Settings for the {payload['name']} must be an object.")
        by_key = {s["key"]: s for s in payload["settings"]}
        unknown_settings = [k for k in raw_settings if k not in by_key]
        if unknown_settings:
            raise OrderError(f"The {payload['name']} has no setting called: {', '.join(unknown_settings)}.")
        settings: dict[str, Any] = {}
        for key, setting in by_key.items():
            if setting["outputs"] and not any(o in setting["outputs"] for o in outputs):
                continue  # the setting belongs to an output that wasn't ordered
            if raw_settings.get(key) is not None:
                settings[key] = coerce_setting(setting, raw_settings[key])
            elif "default" in setting:
                settings[key] = setting["default"]
            else:
                raise OrderError(f"Choose {setting['label'].lower()} for the {payload['name']}.")
        normalized.append({"id": payload_id, "outputs": outputs, "settings": settings})
    return normalized


def legacy_outputs_for(order: list[dict[str, Any]]) -> list[str]:
    """The ``capture_outputs`` an agent without drivers understands, for the same order."""
    outputs = []
    for item in order:
        for output in item["outputs"]:
            if output in ("image", "pointcloud") and output not in outputs:
                outputs.append(output)
    return outputs


def order_from_legacy(catalog: list[dict[str, Any]], outputs: list[str]) -> list[dict[str, Any]]:
    """An old-style order (capture_outputs) expressed as a payload order."""
    order: list[dict[str, Any]] = []
    for output in outputs:
        owner = output_owner(catalog, output)
        if owner is None:
            continue
        output_id = OUTPUT_ALIASES.get(output, output)
        existing = next((p for p in order if p["id"] == owner["id"]), None)
        if existing is None:
            order.append({"id": owner["id"], "outputs": [output_id], "settings": {}})
        elif output_id not in existing["outputs"]:
            existing["outputs"].append(output_id)
    return order
