"""Streaming mission and waypoint outcome CSV export.

Unlike the capture-attempt export, this dataset starts from mission steps, not
uploaded files. It therefore retains planned waypoints that were never reached
or never produced an asset, which is essential for measuring route coverage
and operational reliability.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Protocol

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import Select, select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import get_current_user
from app.database import SessionLocal, get_db
from app.models import Project, RobotMission, RobotMissionStep, User
from app.schemas import MissionSummaryEstimateResponse

from .quality_export import _iter_csv, _record, _require_project, _string_list

router = APIRouter()


CSV_COLUMNS = (
    "project_id",
    "project_slug",
    "project_name",
    "mission_id",
    "robot_username",
    "mission_status",
    "capture_mode",
    "capture_date",
    "scheduled_for_utc",
    "mission_started_at_utc",
    "mission_completed_at_utc",
    "mission_duration_seconds",
    "mission_planned_waypoints",
    "mission_attempted_waypoints",
    "mission_visited_waypoints",
    "mission_successful_waypoints",
    "mission_failed_waypoints",
    "mission_cancelled_waypoints",
    "mission_unvisited_waypoints",
    "mission_recovered_after_retry_waypoints",
    "mission_quality_warning_waypoints",
    "all_waypoints_visited",
    "all_waypoints_successful",
    "waypoint_index",
    "waypoint_name",
    "room_slug",
    "waypoint_status",
    "waypoint_attempted",
    "waypoint_visited",
    "waypoint_successful",
    "waypoint_failed",
    "visit_outcome",
    "engineering_outcome",
    "navigation_goal_id",
    "navigation_result",
    "capture_outputs_requested",
    "image_asset_id",
    "pointcloud_asset_id",
    "image_uploaded",
    "pointcloud_uploaded",
    "image_gate_mode",
    "image_quality_outcome",
    "image_attempt_count",
    "image_max_attempts",
    "image_selected_attempt",
    "quality_issue_flags",
    "issue_summary",
    "waypoint_started_at_utc",
    "waypoint_completed_at_utc",
)


class _ProjectInfo(Protocol):
    id: str
    slug: str
    name: str


@dataclass(frozen=True)
class _ProjectSnapshot:
    id: str
    slug: str
    name: str


@dataclass(frozen=True)
class _WaypointFacts:
    step: RobotMissionStep
    result: dict[str, Any]
    status: str
    attempted: bool
    visited: bool
    successful: bool
    failed: bool
    visit_outcome: str
    engineering_outcome: str
    capture_outputs: tuple[str, ...]
    image_asset_id: str | None
    pointcloud_asset_id: str | None
    image_uploaded: bool
    pointcloud_uploaded: bool
    quality_mode: str | None
    quality_outcome: str
    attempt_count: int | None
    max_attempts: int | None
    selected_attempt: int | None
    quality_flags: tuple[str, ...]
    issue_summary: str | None


def _iso_utc(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat() if value.tzinfo is not None else f"{value.isoformat()}Z"


def _duration_seconds(started_at: datetime | None, completed_at: datetime | None) -> float | None:
    if started_at is None or completed_at is None:
        return None
    return max(0.0, round((completed_at - started_at).total_seconds(), 3))


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _normalize_outputs(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        raw = value.split(",")
    elif isinstance(value, list):
        raw = value
    else:
        return ()
    aliases = {
        "panorama": "image",
        "point_cloud": "pointcloud",
        "pcd": "pointcloud",
        "lidar": "pointcloud",
    }
    normalized: list[str] = []
    for item in raw:
        key = str(item).strip().lower()
        output = aliases.get(key, key)
        if output in {"image", "pointcloud"} and output not in normalized:
            normalized.append(output)
    return tuple(normalized)


def _mission_outputs(mission: RobotMission) -> tuple[str, ...]:
    meta = _record(mission.robot_meta_json)
    outputs = _normalize_outputs(meta.get("capture_outputs"))
    # Other payloads (robot_meta.payloads, flexible payload data) are listed by output id too.
    extra = tuple(
        str(output)
        for item in (meta.get("payloads") if isinstance(meta.get("payloads"), list) else [])
        if isinstance(item, dict) and item.get("id") not in ("camera", "lidar")
        for output in (item.get("outputs") if isinstance(item.get("outputs"), list) else [])
    )
    if outputs or extra:
        return outputs + tuple(o for o in extra if o not in outputs)
    mode = str(mission.capture_mode or "").strip().lower()
    if mode in {"both", "image_and_pointcloud", "panorama_and_pointcloud"}:
        return ("image", "pointcloud")
    if mode in {"pointcloud", "point_cloud", "pcd", "lidar"}:
        return ("pointcloud",)
    return ("image",)


def _going_events(mission: RobotMission) -> dict[int, dict[str, Any]]:
    by_index: dict[int, dict[str, Any]] = {}
    events = _record(mission.result_json).get("progress_events")
    if not isinstance(events, list):
        return by_index
    for event in events:
        if not isinstance(event, dict) or str(event.get("phase") or "").lower() != "going_to":
            continue
        index = event.get("waypoint_index")
        if isinstance(index, int):
            by_index[index] = event
    return by_index


def _pointcloud_upload(result: dict[str, Any]) -> dict[str, Any]:
    return _record(_record(result.get("pointcloud_upload")).get("upload"))


def _pointcloud_asset_id(result: dict[str, Any]) -> str | None:
    upload = _pointcloud_upload(result)
    asset_id = upload.get("id")
    return str(asset_id) if asset_id else None


def _selected_quality_flags(gate: dict[str, Any]) -> tuple[str, ...]:
    selected = gate.get("selected_attempt")
    attempts = gate.get("attempts")
    if not isinstance(attempts, list):
        return ()
    for attempt in attempts:
        if not isinstance(attempt, dict):
            continue
        if attempt.get("selected") is True or (
            selected is not None and str(attempt.get("attempt")) == str(selected)
        ):
            return tuple(_string_list(_record(attempt.get("gate")).get("flags")))
    return ()


def _image_quality_outcome(
    *,
    image_requested: bool,
    image_uploaded: bool,
    gate: dict[str, Any],
) -> tuple[str, int | None, int | None, int | None, tuple[str, ...]]:
    if not image_requested:
        return "not_applicable", None, None, None, ()
    if not image_uploaded:
        return "image_not_uploaded", None, None, None, ()
    if not gate:
        return "no_quality_data", None, None, None, ()

    mode = str(gate.get("mode") or "").strip().lower()
    outcome = str(gate.get("outcome") or "").strip().lower()
    attempts = _positive_int(gate.get("attempt_count"))
    maximum = _positive_int(gate.get("max_attempts"))
    selected = _positive_int(gate.get("selected_attempt"))
    flags = _selected_quality_flags(gate)

    if mode == "observe":
        quality_outcome = "observed_within_limits" if gate.get("passed") is True else "observed_outside_limits"
    elif outcome == "passed_first_attempt" or (gate.get("passed") is True and selected == 1):
        quality_outcome = "passed_first_attempt"
    elif outcome == "passed_after_retry" or (gate.get("passed") is True and selected and selected > 1):
        quality_outcome = f"passed_on_attempt_{selected or attempts or 2}"
    elif outcome == "failed_after_retries" or gate.get("passed") is False:
        quality_outcome = f"failed_after_{attempts or maximum or 1}_attempts"
    else:
        quality_outcome = outcome or "quality_status_unknown"
    return quality_outcome, attempts, maximum, selected, flags


def _waypoint_facts(
    mission: RobotMission,
    step: RobotMissionStep,
    going_event: dict[str, Any] | None,
) -> _WaypointFacts:
    result = _record(step.result_json)
    status = str(step.status or "pending").strip().lower()
    event_status = str(_record(going_event).get("status") or "").strip().lower()
    navigation_result = str(
        step.navigation_result
        or result.get("navigation_result")
        or _record(going_event).get("navigation_result")
        or ""
    ).strip().upper()

    attempted = bool(going_event) or bool(result) or status in {"running", "succeeded", "failed"}
    visited = navigation_result == "SUCCEEDED" or event_status == "succeeded" or status == "succeeded"
    successful = status == "succeeded"
    failed = status in {"failed", "cancel_failed"}

    if visited:
        visit_outcome = "visited"
    elif event_status == "failed" or failed:
        visit_outcome = "navigation_failed"
    elif attempted and (status == "cancelled" or event_status == "cancelled"):
        visit_outcome = "cancelled_en_route"
    elif attempted:
        visit_outcome = "attempted_not_confirmed"
    else:
        visit_outcome = "unvisited"

    capture_outputs = _normalize_outputs(result.get("capture_outputs")) or _mission_outputs(mission)
    image_asset_value = step.uploaded_file_id or result.get("id")
    image_asset_id = str(image_asset_value) if image_asset_value and "image" in capture_outputs else None
    pointcloud_asset_id = _pointcloud_asset_id(result)
    image_uploaded = image_asset_id is not None or result.get("duplicate") is True
    pointcloud_uploaded = (
        pointcloud_asset_id is not None or _pointcloud_upload(result).get("duplicate") is True
    )
    gate = _record(result.get("quality_gate"))
    quality_outcome, attempts, maximum, selected, quality_flags = _image_quality_outcome(
        image_requested="image" in capture_outputs,
        image_uploaded=image_uploaded,
        gate=gate,
    )
    quality_warning = quality_outcome.startswith("failed_after_") or quality_outcome == "observed_outside_limits"
    recovered = quality_outcome.startswith("passed_on_attempt_")

    if not attempted:
        engineering_outcome = "unvisited"
    elif failed and not visited:
        engineering_outcome = "navigation_failed"
    elif status == "cancelled" and not visited:
        engineering_outcome = "cancelled_en_route"
    elif failed:
        engineering_outcome = "capture_failed"
    elif status == "cancelled":
        engineering_outcome = "cancelled_after_arrival"
    elif successful and quality_warning:
        engineering_outcome = "review_required"
    elif successful and recovered:
        engineering_outcome = "recovered_after_retry"
    elif successful:
        engineering_outcome = "successful"
    else:
        engineering_outcome = "in_progress_or_unknown"

    issue = step.error_message or result.get("error")
    if not issue and quality_flags:
        issue = "Quality limits exceeded: " + ", ".join(flag.replace("_", " ") for flag in quality_flags)
    if not issue and quality_outcome == "image_not_uploaded":
        issue = "Requested image was not uploaded"
    if not issue and "pointcloud" in capture_outputs and not pointcloud_uploaded and successful:
        issue = "Requested point cloud was not uploaded"

    return _WaypointFacts(
        step=step,
        result=result,
        status=status,
        attempted=attempted,
        visited=visited,
        successful=successful,
        failed=failed,
        visit_outcome=visit_outcome,
        engineering_outcome=engineering_outcome,
        capture_outputs=capture_outputs,
        image_asset_id=image_asset_id,
        pointcloud_asset_id=pointcloud_asset_id,
        image_uploaded=image_uploaded,
        pointcloud_uploaded=pointcloud_uploaded,
        quality_mode=str(gate.get("mode")) if gate.get("mode") is not None else None,
        quality_outcome=quality_outcome,
        attempt_count=attempts,
        max_attempts=maximum,
        selected_attempt=selected,
        quality_flags=quality_flags,
        issue_summary=str(issue) if issue else None,
    )


def _mission_statement(
    *,
    project_id: str,
    date_from: date | None,
    date_to: date | None,
) -> Select:
    if date_from is not None and date_to is not None and date_from > date_to:
        raise HTTPException(status_code=400, detail="date_from must be on or before date_to")
    stmt = (
        select(RobotMission)
        .options(selectinload(RobotMission.steps))
        .where(RobotMission.project_id == project_id)
    )
    if date_from is not None:
        stmt = stmt.where(RobotMission.capture_date >= date_from)
    if date_to is not None:
        stmt = stmt.where(RobotMission.capture_date <= date_to)
    return stmt.order_by(
        RobotMission.capture_date.asc(),
        RobotMission.created_at.asc(),
        RobotMission.id.asc(),
    )


def _mission_rows(
    *,
    project: _ProjectInfo,
    mission: RobotMission,
    room_slugs: frozenset[str],
) -> list[dict[str, Any]]:
    events = _going_events(mission)
    facts = [
        _waypoint_facts(mission, step, events.get(step.sequence_index))
        for step in sorted(mission.steps, key=lambda item: item.sequence_index)
    ]
    planned = len(facts)
    attempted = sum(item.attempted for item in facts)
    visited = sum(item.visited for item in facts)
    successful = sum(item.successful for item in facts)
    failed = sum(item.failed for item in facts)
    cancelled = sum(item.status == "cancelled" for item in facts)
    recovered = sum(item.quality_outcome.startswith("passed_on_attempt_") for item in facts)
    quality_warnings = sum(
        item.quality_outcome.startswith("failed_after_")
        or item.quality_outcome == "observed_outside_limits"
        for item in facts
    )
    full_summary = {
        "project_id": project.id,
        "project_slug": project.slug,
        "project_name": project.name,
        "mission_id": mission.id,
        "robot_username": mission.robot_username,
        "mission_status": mission.status,
        "capture_mode": mission.capture_mode,
        "capture_date": mission.capture_date.isoformat(),
        "scheduled_for_utc": _iso_utc(mission.scheduled_for),
        "mission_started_at_utc": _iso_utc(mission.started_at),
        "mission_completed_at_utc": _iso_utc(mission.completed_at),
        "mission_duration_seconds": _duration_seconds(mission.started_at, mission.completed_at),
        "mission_planned_waypoints": planned,
        "mission_attempted_waypoints": attempted,
        "mission_visited_waypoints": visited,
        "mission_successful_waypoints": successful,
        "mission_failed_waypoints": failed,
        "mission_cancelled_waypoints": cancelled,
        "mission_unvisited_waypoints": planned - visited,
        "mission_recovered_after_retry_waypoints": recovered,
        "mission_quality_warning_waypoints": quality_warnings,
        "all_waypoints_visited": planned > 0 and visited == planned,
        "all_waypoints_successful": planned > 0 and successful == planned,
    }

    rows: list[dict[str, Any]] = []
    for item in facts:
        step = item.step
        if room_slugs and (step.room_slug or "") not in room_slugs:
            continue
        rows.append(
            {
                **full_summary,
                "waypoint_index": step.sequence_index,
                "waypoint_name": step.waypoint_name,
                "room_slug": step.room_slug,
                "waypoint_status": item.status,
                "waypoint_attempted": item.attempted,
                "waypoint_visited": item.visited,
                "waypoint_successful": item.successful,
                "waypoint_failed": item.failed,
                "visit_outcome": item.visit_outcome,
                "engineering_outcome": item.engineering_outcome,
                "navigation_goal_id": step.navigation_goal_id or item.result.get("navigation_goal_id"),
                "navigation_result": step.navigation_result or item.result.get("navigation_result"),
                "capture_outputs_requested": "|".join(item.capture_outputs),
                "image_asset_id": item.image_asset_id,
                "pointcloud_asset_id": item.pointcloud_asset_id,
                "image_uploaded": item.image_uploaded,
                "pointcloud_uploaded": item.pointcloud_uploaded,
                "image_gate_mode": item.quality_mode,
                "image_quality_outcome": item.quality_outcome,
                "image_attempt_count": item.attempt_count,
                "image_max_attempts": item.max_attempts,
                "image_selected_attempt": item.selected_attempt,
                "quality_issue_flags": "|".join(item.quality_flags),
                "issue_summary": item.issue_summary,
                "waypoint_started_at_utc": _iso_utc(step.started_at),
                "waypoint_completed_at_utc": _iso_utc(step.completed_at),
            }
        )
    return rows


def _iter_summary_missions(
    *,
    db: Session,
    stmt: Select,
    project: _ProjectInfo,
    room_slugs: Iterable[str],
) -> Iterator[list[dict[str, Any]]]:
    selected_rooms = frozenset(slug for slug in room_slugs if slug)
    for mission in db.scalars(stmt).yield_per(200):
        rows = _mission_rows(project=project, mission=mission, room_slugs=selected_rooms)
        if rows:
            yield rows


def _iter_summary_rows(
    *,
    db: Session,
    stmt: Select,
    project: _ProjectInfo,
    room_slugs: Iterable[str],
) -> Iterator[dict[str, Any]]:
    for mission_rows in _iter_summary_missions(
        db=db,
        stmt=stmt,
        project=project,
        room_slugs=room_slugs,
    ):
        yield from mission_rows


def _stream_summary_csv(
    *,
    stmt: Select,
    project: _ProjectInfo,
    room_slugs: tuple[str, ...],
) -> Iterator[str]:
    with SessionLocal() as export_db:
        rows = _iter_summary_rows(
            db=export_db,
            stmt=stmt,
            project=project,
            room_slugs=room_slugs,
        )
        yield from _iter_csv(rows, CSV_COLUMNS)


def _export_filename(project_slug: str, date_from: date | None, date_to: date | None) -> str:
    if date_from is None and date_to is None:
        scope = "all-dates"
    elif date_from == date_to:
        scope = date_from.isoformat() if date_from is not None else "date-filtered"
    else:
        scope = f"{date_from.isoformat() if date_from else 'start'}-to-{date_to.isoformat() if date_to else 'latest'}"
    return f"{project_slug}-mission-waypoint-summary-{scope}.csv"


@router.get("/mission-summary-export/estimate", response_model=MissionSummaryEstimateResponse)
def estimate_mission_summary_export(
    project_slug: str,
    date_from: date | None = None,
    date_to: date | None = None,
    room_slug: list[str] = Query(default=[]),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> MissionSummaryEstimateResponse:
    project = _require_project(project_slug, current_user, db)
    stmt = _mission_statement(
        project_id=project.id,
        date_from=date_from,
        date_to=date_to,
    )
    mission_count = 0
    waypoint_count = 0
    for rows in _iter_summary_missions(
        db=db,
        stmt=stmt,
        project=project,
        room_slugs=room_slug,
    ):
        mission_count += 1
        waypoint_count += len(rows)
    return MissionSummaryEstimateResponse(
        mission_count=mission_count,
        waypoint_count=waypoint_count,
        filename=_export_filename(project.slug, date_from, date_to),
    )


@router.get("/mission-summary-export.csv")
def export_mission_summary_csv(
    project_slug: str,
    date_from: date | None = None,
    date_to: date | None = None,
    room_slug: list[str] = Query(default=[]),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> StreamingResponse:
    project: Project = _require_project(project_slug, current_user, db)
    stmt = _mission_statement(
        project_id=project.id,
        date_from=date_from,
        date_to=date_to,
    )
    project_snapshot = _ProjectSnapshot(id=project.id, slug=project.slug, name=project.name)
    rooms = tuple(dict.fromkeys(slug for slug in room_slug if slug))
    filename = _export_filename(project.slug, date_from, date_to)
    return StreamingResponse(
        _stream_summary_csv(stmt=stmt, project=project_snapshot, room_slugs=rooms),
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )
