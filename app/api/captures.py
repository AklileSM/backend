"""Capture records, measurements and the shape registry (flexible payload data, Phase 1).

Robot side (robot service accounts only):

* ``POST /robot/captures``: the robot arrived at a stop; open its capture record. Returns
  the id the robot then sends with every upload from that stop.
* ``POST /robot/captures/{id}/measurements``: numbers taken at the stop, without a file.

Reading (project members):

* ``GET /captures/{id}``: files, measurements, pose and payloads of one stop.
* ``GET /projects/{project}/measurements/waypoints``: which waypoints have measurements.
* ``GET /projects/{project}/waypoints/{point}/measurements?name=``: one waypoint's history.
* ``PUT /projects/{project}/waypoints/{point}/measurement-thresholds/{name}``: the alert
  line on that chart (owners and editors).
* ``GET /shapes``: the shape registry, used by the explorer to build its tabs.

``{project}`` is a project id or slug. ``{point}`` is the waypoint key: the capture point id,
or the waypoint name for stops that weren't saved capture points.
"""

from __future__ import annotations

import logging
from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import get_current_user, require_robot
from app.api.files.common import _serialize_asset
from app.database import get_db
from app.models import (
    Capture,
    FileAsset,
    Measurement,
    MeasurementThreshold,
    Project,
    ProjectMember,
    RobotCapturePoint,
    RobotMission,
    RobotMissionStep,
    Room,
    User,
)
from app.schemas import (
    CaptureCreateRequest,
    CaptureResponse,
    MeasurementBatchRequest,
    MeasurementBatchResponse,
    MeasurementNameSummary,
    MeasurementPoint,
    MeasurementResponse,
    MeasurementSeriesResponse,
    MeasurementThresholdRequest,
    MeasurementThresholdResponse,
    WaypointMeasurementsSummary,
    WaypointVisit,
)
from app.services.captures import (
    NAME_MAX,
    CaptureInputError,
    add_measurements,
    clamp,
    clean_measurements,
    clean_payload,
    create_capture,
    finite_number,
    parse_timestamp,
)
from app.services.shapes import registry_payload

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Access helpers
# ---------------------------------------------------------------------------


def _project_by_ref(db: Session, project_ref: str) -> Project:
    project = db.scalar(select(Project).where(or_(Project.id == project_ref, Project.slug == project_ref)))
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


def _membership(db: Session, project_id: str, user: User) -> ProjectMember | None:
    return db.scalar(
        select(ProjectMember).where(
            ProjectMember.project_id == project_id,
            ProjectMember.user_id == user.id,
        )
    )


def _require_member(db: Session, project_id: str, user: User) -> ProjectMember | None:
    if user.is_admin:
        return None
    member = _membership(db, project_id, user)
    if member is None:
        raise HTTPException(status_code=403, detail="Not a member of this project")
    return member


def _can_edit(db: Session, project_id: str, user: User) -> bool:
    if user.is_admin:
        return True
    member = _membership(db, project_id, user)
    return member is not None and member.role in ("owner", "editor")


def _require_editor(db: Session, project_id: str, user: User) -> None:
    """Same rule as uploads: admins, or owner/editor members (robots are editor members)."""
    if not _can_edit(db, project_id, user):
        raise HTTPException(status_code=403, detail="Only project owners and editors can do this")


# ---------------------------------------------------------------------------
# Serialisers
# ---------------------------------------------------------------------------


def _measurement_out(m: Measurement) -> MeasurementResponse:
    return MeasurementResponse(
        id=m.id,
        capture_id=m.capture_id,
        waypoint_key=m.waypoint_key,
        waypoint_name=m.waypoint_name,
        name=m.name,
        value=m.value,
        unit=m.unit,
        payload_id=m.payload_id,
        payload_kind=m.payload_kind,
        captured_at=m.captured_at,
        image_x=m.image_x,
        image_y=m.image_y,
        file_id=m.file_id,
    )


def _capture_out(db: Session, capture: Capture) -> CaptureResponse:
    project = db.get(Project, capture.project_id)
    files = db.scalars(
        select(FileAsset).where(FileAsset.capture_id == capture.id).order_by(FileAsset.created_at.asc())
    ).all()
    return CaptureResponse(
        id=capture.id,
        project_id=capture.project_id,
        project_slug=project.slug if project else None,
        room_id=capture.room_id,
        room_name=capture.room.name if capture.room else None,
        room_slug=capture.room.slug if capture.room else None,
        waypoint_key=capture.waypoint_key,
        waypoint_name=capture.waypoint_name,
        capture_point_id=capture.capture_point_id,
        mission_id=capture.mission_id,
        step_index=capture.step_index,
        robot_username=capture.robot_username,
        source=capture.source,
        captured_at=capture.captured_at,
        capture_date=capture.capture_date,
        pose=capture.pose_json,
        map_version=capture.map_version,
        payloads=list(capture.payloads_json or []),
        files=[_serialize_asset(f) for f in files],
        measurements=[_measurement_out(m) for m in capture.measurements],
    )


# ---------------------------------------------------------------------------
# Robot: open a capture record, add measurements
# ---------------------------------------------------------------------------


@router.post("/robot/captures", response_model=CaptureResponse, status_code=201)
def create_robot_capture(
    body: CaptureCreateRequest,
    current_user: User = Depends(require_robot),
    db: Session = Depends(get_db),
) -> CaptureResponse:
    project = db.scalar(select(Project).where(Project.slug == body.project_slug))
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    _require_editor(db, project.id, current_user)

    room = None
    if body.room_slug:
        room = db.scalar(select(Room).where(Room.project_id == project.id, Room.slug == body.room_slug))
        # An unknown room is not fatal: the stop is still recorded, without a room.

    # Only link a mission (and its step) that is this robot's and in this project; anything
    # else is kept as text in metadata so nothing the robot reported is lost.
    metadata = clean_payload(body.metadata) or {}
    mission_id = None
    step: RobotMissionStep | None = None
    if body.mission_id:
        mission = db.get(RobotMission, body.mission_id)
        if mission is not None and mission.project_id == project.id and (
            current_user.is_admin or mission.robot_user_id == current_user.id
        ):
            mission_id = mission.id
            if body.step_index is not None:
                step = db.scalar(
                    select(RobotMissionStep).where(
                        RobotMissionStep.mission_id == mission.id,
                        RobotMissionStep.sequence_index == body.step_index,
                    )
                )
        else:
            metadata["reported_mission_id"] = body.mission_id

    capture_point_id = body.capture_point_id
    if capture_point_id:
        point = db.get(RobotCapturePoint, capture_point_id)
        if point is None or point.project_id != project.id:
            metadata["reported_capture_point_id"] = capture_point_id
            # Keep the id as the waypoint key so the history still lines up across visits.
            waypoint_key_source = capture_point_id
            capture_point_id = None
        else:
            waypoint_key_source = None
    else:
        waypoint_key_source = None

    capture = create_capture(
        db,
        project_id=project.id,
        room=room,
        robot_user_id=current_user.id,
        robot_username=current_user.username,
        waypoint_name=body.waypoint_name,
        capture_point_id=capture_point_id,
        mission_id=mission_id,
        step_index=body.step_index,
        captured_at=parse_timestamp(body.captured_at),
        pose=body.pose,
        map_version=body.map_version,
        payloads=body.payloads,
        metadata=metadata or None,
    )
    if waypoint_key_source:
        capture.waypoint_key = clamp(waypoint_key_source, 255)
    db.flush()
    if step is not None:
        step.capture_id = capture.id
    db.commit()
    db.refresh(capture)
    return _capture_out(db, capture)


@router.post(
    "/robot/captures/{capture_id}/measurements",
    response_model=MeasurementBatchResponse,
    status_code=201,
)
def add_robot_measurements(
    capture_id: str,
    body: MeasurementBatchRequest,
    current_user: User = Depends(require_robot),
    db: Session = Depends(get_db),
) -> MeasurementBatchResponse:
    capture = db.get(Capture, capture_id)
    if capture is None:
        raise HTTPException(status_code=404, detail="Capture not found")
    _require_editor(db, capture.project_id, current_user)
    try:
        rows, skipped = clean_measurements(body.measurements)
    except CaptureInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None

    file_id = clamp(body.file_id, 36)
    if file_id:
        owned = db.scalar(
            select(FileAsset.id).where(FileAsset.id == file_id, FileAsset.capture_id == capture.id)
        )
        if owned is None:
            skipped.append(f"file {file_id} is not part of this capture; measurements kept without it")
            file_id = None
    created = add_measurements(
        db, capture=capture, rows=rows, file_id=file_id, default_payload=clean_payload(body.payload)
    )
    db.commit()
    for m in created:
        db.refresh(m)
    return MeasurementBatchResponse(
        stored=len(created), skipped=skipped, measurements=[_measurement_out(m) for m in created]
    )


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


@router.get("/shapes")
def get_shapes(_: User = Depends(get_current_user)) -> dict:
    return registry_payload()


@router.get("/captures/{capture_id}", response_model=CaptureResponse)
def get_capture(
    capture_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CaptureResponse:
    capture = db.scalar(
        select(Capture)
        .options(selectinload(Capture.measurements), selectinload(Capture.room))
        .where(Capture.id == capture_id)
    )
    if capture is None:
        raise HTTPException(status_code=404, detail="Capture not found")
    _require_member(db, capture.project_id, current_user)
    return _capture_out(db, capture)


def _name_summaries(db: Session, project_id: str, waypoint_key: str) -> list[MeasurementNameSummary]:
    rows = db.execute(
        select(Measurement.name, func.count(Measurement.id), func.max(Measurement.captured_at))
        .where(Measurement.project_id == project_id, Measurement.waypoint_key == waypoint_key)
        .group_by(Measurement.name)
        .order_by(Measurement.name.asc())
    ).all()
    summaries: list[MeasurementNameSummary] = []
    for name, count, last_at in rows:
        last = db.scalar(
            select(Measurement)
            .where(
                Measurement.project_id == project_id,
                Measurement.waypoint_key == waypoint_key,
                Measurement.name == name,
            )
            .order_by(Measurement.captured_at.desc())
            .limit(1)
        )
        summaries.append(
            MeasurementNameSummary(
                name=name,
                unit=last.unit if last else None,
                count=int(count or 0),
                last_value=last.value if last else None,
                last_at=last_at,
            )
        )
    return summaries


@router.get(
    "/projects/{project_ref}/measurements/waypoints",
    response_model=list[WaypointMeasurementsSummary],
)
def list_measured_waypoints(
    project_ref: str,
    capture_date: date | None = None,
    room_id: list[str] | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[WaypointMeasurementsSummary]:
    """Waypoints with at least one measurement, optionally only those measured on a date
    or in given rooms. Each lists its measurement names with the latest value."""
    project = _project_by_ref(db, project_ref)
    _require_member(db, project.id, current_user)

    stmt = (
        select(Measurement.waypoint_key, func.max(Measurement.waypoint_name), func.max(Measurement.captured_at))
        .where(Measurement.project_id == project.id, Measurement.waypoint_key.is_not(None))
        .group_by(Measurement.waypoint_key)
    )
    if capture_date is not None or room_id:
        capture_filter = select(Capture.waypoint_key).where(Capture.project_id == project.id)
        if capture_date is not None:
            capture_filter = capture_filter.where(Capture.capture_date == capture_date)
        if room_id:
            capture_filter = capture_filter.where(Capture.room_id.in_(room_id))
        stmt = stmt.where(Measurement.waypoint_key.in_(capture_filter))

    room_names: dict[str, str] = {}
    for key, room_name in db.execute(
        select(Capture.waypoint_key, Room.name)
        .join(Room, Room.id == Capture.room_id)
        .where(Capture.project_id == project.id, Capture.waypoint_key.is_not(None))
        .order_by(Capture.captured_at.asc())
    ):
        room_names[key] = room_name  # latest visit wins

    result = []
    for key, name, last_at in db.execute(stmt.order_by(func.max(Measurement.waypoint_name).asc())):
        result.append(
            WaypointMeasurementsSummary(
                waypoint_key=key,
                waypoint_name=name,
                room_name=room_names.get(key),
                last_at=last_at,
                names=_name_summaries(db, project.id, key),
            )
        )
    return result


def _threshold_out(t: MeasurementThreshold | None) -> MeasurementThresholdResponse | None:
    if t is None:
        return None
    return MeasurementThresholdResponse(name=t.name, min_value=t.min_value, max_value=t.max_value)


@router.get(
    "/projects/{project_ref}/waypoints/{point:path}/measurements",
    response_model=MeasurementSeriesResponse,
)
def get_waypoint_measurements(
    project_ref: str,
    point: str,
    name: str | None = None,
    limit: int = Query(default=500, ge=1, le=5000),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MeasurementSeriesResponse:
    """One waypoint's measurements over time, oldest first. Without ``name`` the measurement
    with the most visits is returned (ties: alphabetical), plus the list of all names."""
    project = _project_by_ref(db, project_ref)
    _require_member(db, project.id, current_user)
    names = _name_summaries(db, project.id, point)
    if not names:
        raise HTTPException(status_code=404, detail="No measurements for this waypoint")
    chosen = clamp(name, NAME_MAX) or sorted(names, key=lambda n: (-n.count, n.name))[0].name

    rows = db.execute(
        select(Measurement, Capture.mission_id)
        .outerjoin(Capture, Capture.id == Measurement.capture_id)
        .where(
            Measurement.project_id == project.id,
            Measurement.waypoint_key == point,
            Measurement.name == chosen,
        )
        .order_by(Measurement.captured_at.desc())
        .limit(limit)
    ).all()
    points = [
        MeasurementPoint(
            id=m.id,
            captured_at=m.captured_at,
            value=m.value,
            unit=m.unit,
            capture_id=m.capture_id,
            file_id=m.file_id,
            payload_id=m.payload_id,
            mission_id=mission_id,
        )
        for m, mission_id in reversed(rows)
    ]
    waypoint_name = next((m.waypoint_name for m, _ in rows if m.waypoint_name), None)
    threshold = db.scalar(
        select(MeasurementThreshold).where(
            MeasurementThreshold.project_id == project.id,
            MeasurementThreshold.waypoint_key == point,
            MeasurementThreshold.name == chosen,
        )
    )
    return MeasurementSeriesResponse(
        waypoint_key=point,
        waypoint_name=waypoint_name,
        name=chosen,
        names=names,
        points=points,
        threshold=_threshold_out(threshold),
        can_edit_threshold=_can_edit(db, project.id, current_user),
    )


@router.put(
    "/projects/{project_ref}/waypoints/{point:path}/measurement-thresholds/{name}",
    response_model=MeasurementThresholdResponse | None,
)
def set_measurement_threshold(
    project_ref: str,
    point: str,
    name: str,
    body: MeasurementThresholdRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> MeasurementThresholdResponse | None:
    """Set the alert line(s) for one waypoint and measurement. Both values empty clears it."""
    project = _project_by_ref(db, project_ref)
    _require_member(db, project.id, current_user)
    _require_editor(db, project.id, current_user)
    name = clamp(name, NAME_MAX)
    key = clamp(point, 255)
    if not name or not key:
        raise HTTPException(status_code=400, detail="Waypoint and measurement name are required")
    low = finite_number(body.min_value) if body.min_value is not None else None
    high = finite_number(body.max_value) if body.max_value is not None else None
    if (body.min_value is not None and low is None) or (body.max_value is not None and high is None):
        raise HTTPException(status_code=400, detail="Thresholds must be finite numbers")
    if low is not None and high is not None and low > high:
        raise HTTPException(status_code=400, detail="The lower alert line is above the upper one")

    existing = db.scalar(
        select(MeasurementThreshold).where(
            MeasurementThreshold.project_id == project.id,
            MeasurementThreshold.waypoint_key == key,
            MeasurementThreshold.name == name,
        )
    )
    if low is None and high is None:
        if existing is not None:
            db.delete(existing)
            db.commit()
        return None
    if existing is None:
        existing = MeasurementThreshold(project_id=project.id, waypoint_key=key, name=name)
        db.add(existing)
    existing.min_value = low
    existing.max_value = high
    existing.updated_by_user_id = current_user.id
    db.commit()
    db.refresh(existing)
    return _threshold_out(existing)


@router.get(
    "/projects/{project_ref}/waypoints/{point:path}/captures",
    response_model=list[WaypointVisit],
)
def list_waypoint_visits(
    project_ref: str,
    point: str,
    limit: int = Query(default=200, ge=1, le=1000),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[WaypointVisit]:
    """Every visit to one waypoint (newest first): when, which mission, what was captured."""
    project = _project_by_ref(db, project_ref)
    _require_member(db, project.id, current_user)
    captures = db.scalars(
        select(Capture)
        .options(selectinload(Capture.room))
        .where(Capture.project_id == project.id, Capture.waypoint_key == point)
        .order_by(Capture.captured_at.desc())
        .limit(limit)
    ).all()
    visits = []
    for capture in captures:
        files = db.scalars(
            select(FileAsset).where(FileAsset.capture_id == capture.id).order_by(FileAsset.created_at.asc())
        ).all()
        count = db.scalar(select(func.count(Measurement.id)).where(Measurement.capture_id == capture.id)) or 0
        # Prefer the 360 photo (camera payload, or a robot photo without payload details).
        with_thumbs = [f for f in files if f.thumbnail_object_name]
        photo = next(
            (f for f in with_thumbs
             if (f.payload_json or {}).get("id") in (None, "camera") and f.media_type in ("image", "image360")),
            with_thumbs[0] if with_thumbs else None,
        )
        thumb = f"/api/files/{photo.id}/thumbnail" if photo else None
        names: list[str] = []
        for f in files:
            payload = f.payload_json if isinstance(f.payload_json, dict) else {}
            name = payload.get("name") or payload.get("id")
            if name and name not in names:
                names.append(str(name))
        visits.append(WaypointVisit(
            capture_id=capture.id,
            waypoint_name=capture.waypoint_name,
            captured_at=capture.captured_at,
            capture_date=capture.capture_date,
            mission_id=capture.mission_id,
            step_index=capture.step_index,
            room_name=capture.room.name if capture.room else None,
            robot_username=capture.robot_username,
            file_count=len(files),
            measurement_count=int(count),
            thumbnail=thumb,
            payload_names=names,
        ))
    return visits
