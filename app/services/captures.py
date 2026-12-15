"""Capture records and measurements (flexible payload data, Phase 1).

A capture record (``Capture``) is everything collected at one robot stop: the files, the
numbers (``Measurement``), the robot pose and which payloads were present. The robot opens one
when it arrives at a waypoint (POST /api/robot/captures) and then tags each upload from that
stop with its id.

Everything robots send goes through the cleaning helpers here, so the rules are the same for
every route: names and units are clamped to their column sizes, values must be finite numbers
(``True`` and ``None`` are refused), and times are stored as naive UTC like the rest of the
database. Uploads are never refused because of a bad capture link: the file is stored, the link
is dropped and the reason is written into the file's payload details ("nothing is thrown away").
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Capture, FileAsset, Measurement, Room

logger = logging.getLogger(__name__)

NAME_MAX = 100
UNIT_MAX = 32
PAYLOAD_ID_MAX = 100
PAYLOAD_KIND_MAX = 64
WAYPOINT_MAX = 255
MAX_MEASUREMENTS_PER_REQUEST = 500


class CaptureInputError(ValueError):
    """Robot-supplied capture data that cannot be used (turned into HTTP 400 by the API)."""


# ---------------------------------------------------------------------------
# Small cleaners
# ---------------------------------------------------------------------------


def clamp(value: Any, limit: int) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:limit]


def finite_number(value: Any) -> float | None:
    """A finite float, or None. Booleans and strings are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def parse_timestamp(value: Any) -> datetime | None:
    """Parse an ISO time (or epoch seconds) into naive UTC, the convention of this database."""
    if value is None or isinstance(value, bool):
        return None
    try:
        if isinstance(value, (int, float)):
            if not math.isfinite(float(value)):
                return None
            parsed = datetime.fromtimestamp(float(value), tz=timezone.utc)
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            parsed = datetime.fromisoformat(text)
        else:
            return None
    except (ValueError, OverflowError, OSError):
        return None
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


def parse_json_field(raw: str | None, *, field_name: str, expect: type) -> Any:
    """Parse an optional JSON form field; raise CaptureInputError when it is malformed."""
    if raw is None or raw == "":
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        raise CaptureInputError(f"{field_name} must be valid JSON") from None
    if not isinstance(parsed, expect):
        kind = "object" if expect is dict else "list"
        raise CaptureInputError(f"{field_name} must be a JSON {kind}")
    return parsed


def waypoint_key_for(capture_point_id: str | None, waypoint_name: str | None) -> str | None:
    """How a waypoint is identified across visits: its capture point id, else its name."""
    return clamp(capture_point_id, WAYPOINT_MAX) or clamp(waypoint_name, WAYPOINT_MAX)


def clean_pose(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    pose: dict[str, Any] = {}
    for key, value in raw.items():
        number = finite_number(value)
        if number is not None:
            pose[str(key)[:32]] = number
        elif isinstance(value, str) and len(value) <= 100:
            pose[str(key)[:32]] = value
    return pose or None


def clean_payload(raw: Any) -> dict[str, Any] | None:
    """A payload description ({id, kind, model, serial, settings, ...}); keeps it small."""
    if not isinstance(raw, dict):
        return None
    try:
        encoded = json.dumps(raw, default=str)
    except (TypeError, ValueError):
        return None
    if len(encoded) > 20_000:
        return {k: raw[k] for k in ("id", "kind", "model", "serial") if k in raw} or None
    return json.loads(encoded)


# ---------------------------------------------------------------------------
# Capture records
# ---------------------------------------------------------------------------


def create_capture(
    db: Session,
    *,
    project_id: str,
    room: Room | None,
    robot_user_id: str | None,
    robot_username: str | None,
    waypoint_name: str | None,
    capture_point_id: str | None,
    mission_id: str | None,
    step_index: int | None,
    captured_at: datetime | None,
    pose: Any,
    map_version: str | None,
    payloads: Any,
    metadata: Any,
    source: str = "robot",
) -> Capture:
    when = captured_at or datetime.utcnow()
    payload_list = payloads if isinstance(payloads, list) else None
    if payload_list is not None:
        payload_list = [p for p in (clean_payload(item) for item in payload_list[:50]) if p]
    capture = Capture(
        project_id=project_id,
        room_id=room.id if room is not None else None,
        waypoint_key=waypoint_key_for(capture_point_id, waypoint_name),
        waypoint_name=clamp(waypoint_name, WAYPOINT_MAX),
        capture_point_id=clamp(capture_point_id, 36),
        mission_id=clamp(mission_id, 36),
        step_index=step_index,
        robot_user_id=robot_user_id,
        robot_username=clamp(robot_username, 64),
        source=source,
        captured_at=when,
        capture_date=when.date(),
        pose_json=clean_pose(pose),
        map_version=clamp(map_version, 64),
        payloads_json=payload_list,
        metadata_json=clean_payload(metadata) if isinstance(metadata, dict) else None,
    )
    db.add(capture)
    return capture


def clean_measurements(raw: Any, *, default_time: datetime | None = None) -> tuple[list[dict], list[str]]:
    """Validate a list of measurement dicts. Returns (good rows, reasons for skipped rows).

    A row needs a name and a finite number value. Bad rows are skipped and reported, not fatal:
    one broken number must not lose the rest of a stop's data.
    """
    if raw is None:
        return [], []
    if not isinstance(raw, list):
        raise CaptureInputError("measurements must be a JSON list")
    if len(raw) > MAX_MEASUREMENTS_PER_REQUEST:
        raise CaptureInputError(f"At most {MAX_MEASUREMENTS_PER_REQUEST} measurements per request")
    rows: list[dict] = []
    skipped: list[str] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            skipped.append(f"#{index}: not an object")
            continue
        name = clamp(item.get("name"), NAME_MAX)
        if not name:
            skipped.append(f"#{index}: missing name")
            continue
        value = finite_number(item.get("value"))
        if value is None:
            skipped.append(f"{name}: value is not a finite number")
            continue
        payload = item.get("payload")
        payload_id = item.get("payload_id")
        payload_kind = item.get("payload_kind")
        if isinstance(payload, dict):
            payload_id = payload_id or payload.get("id")
            payload_kind = payload_kind or payload.get("kind")
        elif isinstance(payload, str):
            payload_id = payload_id or payload
        image_x = finite_number(item.get("x", item.get("image_x")))
        image_y = finite_number(item.get("y", item.get("image_y")))
        rows.append(
            {
                "name": name,
                "value": value,
                "unit": clamp(item.get("unit"), UNIT_MAX),
                "payload_id": clamp(payload_id, PAYLOAD_ID_MAX),
                "payload_kind": clamp(payload_kind, PAYLOAD_KIND_MAX),
                "captured_at": parse_timestamp(item.get("captured_at")) or default_time,
                "image_x": image_x,
                "image_y": image_y,
                "file_id": clamp(item.get("file_id"), 36),
                "metadata_json": clean_payload(item.get("metadata")) if isinstance(item.get("metadata"), dict) else None,
            }
        )
    return rows, skipped


def add_measurements(
    db: Session,
    *,
    capture: Capture,
    rows: list[dict],
    file_id: str | None = None,
    default_payload: dict | None = None,
) -> list[Measurement]:
    """Store cleaned measurement rows on a capture record."""
    created: list[Measurement] = []
    valid_file_ids: set[str] = set()
    wanted = {row["file_id"] for row in rows if row.get("file_id")} - {file_id}
    if wanted:
        valid_file_ids = set(
            db.scalars(select(FileAsset.id).where(FileAsset.id.in_(wanted), FileAsset.capture_id == capture.id))
        )
    for row in rows:
        row_file_id = row.get("file_id")
        if row_file_id and row_file_id != file_id and row_file_id not in valid_file_ids:
            row_file_id = None
        measurement = Measurement(
            project_id=capture.project_id,
            capture_id=capture.id,
            waypoint_key=capture.waypoint_key,
            waypoint_name=capture.waypoint_name,
            name=row["name"],
            value=row["value"],
            unit=row["unit"],
            payload_id=row["payload_id"] or clamp((default_payload or {}).get("id"), PAYLOAD_ID_MAX),
            payload_kind=row["payload_kind"] or clamp((default_payload or {}).get("kind"), PAYLOAD_KIND_MAX),
            captured_at=row["captured_at"] or capture.captured_at,
            image_x=row["image_x"],
            image_y=row["image_y"],
            file_id=row_file_id or file_id,
            metadata_json=row["metadata_json"],
        )
        db.add(measurement)
        created.append(measurement)
    return created


# ---------------------------------------------------------------------------
# Linking uploads to capture records
# ---------------------------------------------------------------------------


@dataclass
class CaptureLink:
    """What a robot upload says about its capture record, resolved before the file is stored.

    Built by ``resolve_capture_link`` and applied by ``apply_capture_link`` in every place a
    robot upload creates a FileAsset (single upload, small point cloud, chunked point cloud).
    """

    capture: Capture | None = None
    payload: dict | None = None
    measurements: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    requested_media_type: str | None = None


def resolve_capture_link(
    db: Session,
    *,
    project_id: str,
    capture_id: str | None = None,
    payload: Any = None,
    measurements: Any = None,
    robot_meta: dict | None = None,
    requested_media_type: str | None = None,
) -> CaptureLink:
    """Work out the capture record and payload for a robot upload.

    ``capture_id`` and ``payload`` may come from their own form fields or from ``robot_meta``
    (the robot puts them there so the chunked point cloud upload carries them too). A capture
    id that doesn't exist, or belongs to another project, is dropped with a note; the upload
    still goes ahead.
    """
    link = CaptureLink(requested_media_type=requested_media_type)
    meta = robot_meta if isinstance(robot_meta, dict) else {}
    capture_id = clamp(capture_id or meta.get("capture_id"), 36)
    if capture_id:
        capture = db.get(Capture, capture_id)
        if capture is None:
            link.notes.append(f"capture {capture_id} not found; file stored without a capture record")
        elif capture.project_id != project_id:
            link.notes.append(f"capture {capture_id} belongs to another project; link dropped")
        else:
            link.capture = capture
    link.payload = clean_payload(payload if payload is not None else meta.get("payload"))
    rows, skipped = clean_measurements(measurements)
    link.measurements = rows
    if skipped:
        link.notes.append("skipped measurements: " + "; ".join(skipped[:20]))
    if rows and link.capture is None:
        link.notes.append(f"{len(rows)} measurement(s) not stored: no capture record")
    return link


def apply_capture_link(db: Session, asset: FileAsset, link: CaptureLink | None) -> None:
    """Attach payload details, capture id and measurements to a new (unflushed) FileAsset."""
    if link is None:
        return
    payload = dict(link.payload or {})
    if link.requested_media_type and link.requested_media_type != asset.media_type:
        payload["requested_media_type"] = link.requested_media_type
    if link.notes:
        payload["capture_link_notes"] = list(link.notes)
    asset.payload_json = payload or None
    if link.capture is not None:
        asset.capture_id = link.capture.id
        if link.measurements:
            db.flush()  # the measurements need the file's id
            add_measurements(
                db,
                capture=link.capture,
                rows=link.measurements,
                file_id=asset.id,
                default_payload=link.payload,
            )
