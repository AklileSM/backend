"""Project safety dashboard, in-app alert and per-mission compliance (BPMN 11: "Alert supervisor in
the app", "Review the safety dashboard", "Close mission and compute PPE compliance per room").

Read-only views over the safety check rows (api/safety.py): no new tables. Numbers come from the
latest finished check of each panorama, so re-running a check never counts a worker twice.

Nothing is reported as clear unless a person or the AI decided it: compliance counts only decided
people (compliant vs confirmed violation). People awaiting review, not judgeable, missed by the AI,
views the AI could not read, and checks that failed or are still running are shown apart, and a
room with any of them is "incomplete".

Per mission: the panoramas a robot trip uploaded (robot metadata mission_id) are summed per room the
same way. It is computed when asked, never frozen when the trip ends: the checks of the last stops
are still running then, and reviews come later. "final" says the trip is over and nothing is left to
run or review; gaps that can't be closed (not judgeable, missed, unreadable views) stay visible.
"""
from __future__ import annotations

from datetime import date, datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import get_current_user
from app.api.files.common import _serialize_asset
from app.api.safety import AccuracyRow, _is_stale, _require_member, accuracy_rows
from app.database import get_db
from app.models import FileAsset, Project, RobotMission, RobotMissionSchedule, Room, SafetyCheck, SafetyFinding, User
from app.schemas import MediaFileResponse

router = APIRouter()

# Reviewer reasons that say the box was not a (separate) person at all.
NOT_A_PERSON = {"not_a_person", "duplicate"}
AWAITING_LIMIT = 50


class SafetyCounts(BaseModel):
    panoramas_checked: int = 0
    people: int = 0
    compliant: int = 0
    violations: int = 0
    awaiting_review: int = 0
    not_judgeable: int = 0
    missed_by_ai: int = 0
    views_unchecked: int = 0
    checks_failed: int = 0
    checks_running: int = 0
    # compliant / (compliant + violations); None when nobody is decided yet
    compliance: float | None = None
    incomplete: bool = False


class RoomSafety(SafetyCounts):
    room_id: str
    room_name: str
    room_slug: str
    last_capture_date: date | None = None


class DateSafety(SafetyCounts):
    capture_date: date


class AwaitingFinding(BaseModel):
    finding_id: str
    check_id: str
    ai_status: str
    hard_hat: str | None
    vest: str | None
    reason: str | None
    evidence_url: str | None
    lon: float   # where the person is in the panorama, to turn the viewer to them
    lat: float
    activity: str | None = None   # what the AI says they are doing (when the rulebook lists activities)
    room_name: str
    room_slug: str
    capture_date: date
    checked_at: datetime
    file: MediaFileResponse


class SafetySummary(BaseModel):
    project_id: str
    project_slug: str
    totals: SafetyCounts
    rooms: list[RoomSafety]
    by_date: list[DateSafety]
    awaiting: list[AwaitingFinding]
    accuracy: list[AccuracyRow]


class MissionSafety(BaseModel):
    mission_id: str
    status: str                       # the trip's own status (running, succeeded, failed, ...)
    name: str | None                  # the schedule's name, when a schedule started it
    capture_date: date
    started_at: datetime | None
    finished_at: datetime | None
    trip_over: bool
    panoramas: int                    # 360° photos the trip uploaded
    panoramas_without_check: int      # uploaded but never checked (counted as incomplete)
    totals: SafetyCounts
    rooms: list[RoomSafety]
    final: bool                       # trip over, photos uploaded, every one checked, nobody awaiting review


class SafetyAlerts(BaseModel):
    project_id: str
    awaiting_review: int
    suspected: int
    latest_at: datetime | None


def person_outcome(f: SafetyFinding) -> str | None:
    """What one finding means for the dashboard; None when it is not a person.

    violation: a reviewer confirmed missing PPE. compliant: the AI said so and nobody objected,
    or a reviewer dismissed the flag (other than "not a person"). awaiting: still open.
    not_judgeable: too small or hidden (also after a reviewer agrees). missed: a person the AI did not find (PPE not judged)."""
    if f.kind != "person":
        return None
    if f.ai_status == "missed_by_ai":
        return "missed"
    if f.review_status == "confirmed":
        return "violation"
    if f.review_status == "open":
        return "awaiting"
    if f.review_status == "dismissed":
        if f.ai_status == "dismissed_by_ai" or f.review_reason in NOT_A_PERSON:
            return None
        # "the AI is right" on a person too small or hidden to judge agrees it can't be judged;
        # it says nothing about their PPE, so it never turns into compliant
        return "not_judgeable" if f.ai_status == "not_judgeable" else "compliant"
    # not reviewed
    if f.ai_status == "compliant":
        return "compliant"
    if f.ai_status == "not_judgeable":
        return "not_judgeable"
    if f.ai_status in ("suspected", "uncertain"):
        return "awaiting"   # an unreviewed flag is never clear
    return None   # dismissed_by_ai: the AI itself said "not a person"


def _add(counts: SafetyCounts, check: SafetyCheck) -> None:
    counts.panoramas_checked += 1
    counts.views_unchecked += len(check.views_unchecked_json or [])
    for f in check.findings:
        outcome = person_outcome(f)
        if outcome is None:
            continue
        if outcome == "missed":
            counts.missed_by_ai += 1
            counts.people += 1
            continue
        counts.people += 1
        if outcome == "violation":
            counts.violations += 1
        elif outcome == "compliant":
            counts.compliant += 1
        elif outcome == "awaiting":
            counts.awaiting_review += 1
        elif outcome == "not_judgeable":
            counts.not_judgeable += 1


def _finish(counts: SafetyCounts) -> None:
    decided = counts.compliant + counts.violations
    counts.compliance = counts.compliant / decided if decided else None
    counts.incomplete = bool(counts.awaiting_review or counts.views_unchecked or counts.checks_failed
                             or counts.checks_running or counts.missed_by_ai or counts.not_judgeable)


def _project_checks(db: Session, project_id: str) -> list[tuple[SafetyCheck, FileAsset, Room]]:
    rows = db.execute(
        select(SafetyCheck, FileAsset, Room)
        .join(FileAsset, FileAsset.id == SafetyCheck.file_id)
        .join(Room, Room.id == FileAsset.room_id)
        .where(Room.project_id == project_id)
        .options(selectinload(SafetyCheck.findings))
        .order_by(SafetyCheck.started_at.desc())
    ).all()
    return [(c, a, r) for c, a, r in rows]


def _latest_per_panorama(rows: list[tuple[SafetyCheck, FileAsset, Room]]):
    """Per panorama: (newest check of any status, newest finished check or None, asset, room)."""
    newest: dict[str, tuple[SafetyCheck, SafetyCheck | None, FileAsset, Room]] = {}
    for check, asset, room in rows:   # newest first
        if asset.id not in newest:
            newest[asset.id] = (check, check if check.status == "done" else None, asset, room)
        elif newest[asset.id][1] is None and check.status == "done":
            first = newest[asset.id]
            newest[asset.id] = (first[0], check, asset, room)
    return list(newest.values())


def _status(check: SafetyCheck) -> str:
    return "failed" if (check.status == "failed" or _is_stale(check)) else check.status


def _require_project(db: Session, project_id: str, user: User) -> Project:
    project = db.get(Project, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    _require_member(db, project_id, user, write=False)
    return project


@router.get("/projects/{project_id}/summary", response_model=SafetySummary)
def project_safety_summary(project_id: str, db: Session = Depends(get_db),
                           current_user: User = Depends(get_current_user)) -> SafetySummary:
    """The safety dashboard: totals, per room, per capture date, the findings awaiting review
    (newest first) and the AI's accuracy, from the latest finished check of each panorama."""
    project = _require_project(db, project_id, current_user)
    totals = SafetyCounts()
    rooms: dict[str, RoomSafety] = {}
    dates: dict[date, DateSafety] = {}
    awaiting: list[AwaitingFinding] = []
    used: list[SafetyCheck] = []

    for newest, done, asset, room in _latest_per_panorama(_project_checks(db, project_id)):
        r = rooms.setdefault(room.id, RoomSafety(room_id=room.id, room_name=room.name, room_slug=room.slug))
        d = dates.setdefault(asset.capture_date, DateSafety(capture_date=asset.capture_date))
        status = _status(newest)
        for counts in (totals, r, d):
            counts.checks_failed += status == "failed"
            counts.checks_running += status == "running"
        if r.last_capture_date is None or asset.capture_date > r.last_capture_date:
            r.last_capture_date = asset.capture_date
        if done is None:
            continue
        used.append(done)
        for counts in (totals, r, d):
            _add(counts, done)
        for f in done.findings:
            if person_outcome(f) == "awaiting":
                awaiting.append(AwaitingFinding(
                    finding_id=f.id, check_id=done.id, ai_status=f.ai_status, hard_hat=f.hard_hat, vest=f.vest,
                    reason=f.reason,
                    evidence_url=f"/api/safety/findings/{f.id}/evidence" if f.evidence_object_name else None,
                    lon=f.lon, lat=f.lat, activity=f.activity,
                    room_name=room.name, room_slug=room.slug, capture_date=asset.capture_date,
                    checked_at=done.finished_at or done.started_at, file=_serialize_asset(asset)))

    for counts in (totals, *rooms.values(), *dates.values()):
        _finish(counts)
    # Suspected first, then uncertain; newest check first within each.
    awaiting.sort(key=lambda a: (a.ai_status != "suspected", -a.checked_at.timestamp()))
    return SafetySummary(
        project_id=project.id, project_slug=project.slug, totals=totals,
        rooms=sorted(rooms.values(), key=lambda r: r.room_name.lower()),
        by_date=sorted(dates.values(), key=lambda d: d.capture_date),
        awaiting=awaiting[:AWAITING_LIMIT], accuracy=accuracy_rows(used),
    )


TERMINAL = ("succeeded", "failed", "cancelled", "cancel_failed")
MISSION_LIMIT = 20


def _mission_id(asset: FileAsset) -> str | None:
    robot = (asset.metadata_json or {}).get("robot")
    value = robot.get("mission_id") if isinstance(robot, dict) else None
    return value if isinstance(value, str) and value else None


def _mission_panoramas(db: Session, project_id: str, missions: list[RobotMission]) -> dict[str, list[tuple[FileAsset, Room]]]:
    """The images each trip uploaded, by mission id (the robot puts the id in the upload's metadata)."""
    if not missions:
        return {}
    wanted = {m.id for m in missions}
    since = min(m.created_at for m in missions)
    rows = db.execute(
        select(FileAsset, Room).join(Room, Room.id == FileAsset.room_id)
        .where(Room.project_id == project_id, FileAsset.media_type == "image", FileAsset.created_at >= since)
    ).all()
    out: dict[str, list[tuple[FileAsset, Room]]] = {}
    for asset, room in rows:
        mid = _mission_id(asset)
        if mid in wanted:
            out.setdefault(mid, []).append((asset, room))
    return out


def _mission_safety(db: Session, mission: RobotMission, uploads: list[tuple[FileAsset, Room]],
                    checks_by_file: dict[str, list[SafetyCheck]], name: str | None) -> MissionSafety:
    totals = SafetyCounts()
    rooms: dict[str, RoomSafety] = {}
    without_check = 0
    for asset, room in uploads:
        r = rooms.setdefault(room.id, RoomSafety(room_id=room.id, room_name=room.name, room_slug=room.slug))
        if r.last_capture_date is None or asset.capture_date > r.last_capture_date:
            r.last_capture_date = asset.capture_date
        checks = checks_by_file.get(asset.id) or []   # newest first
        if not checks:
            without_check += 1
            r.incomplete = totals.incomplete = True   # never checked: the room can't be called clear
            continue
        newest = checks[0]
        done = next((c for c in checks if c.status == "done"), None)
        status = _status(newest)
        for counts in (totals, r):
            counts.checks_failed += status == "failed"
            counts.checks_running += status == "running"
        if done is not None:
            for counts in (totals, r):
                _add(counts, done)
    for counts in (totals, *rooms.values()):
        flagged = counts.incomplete
        _finish(counts)
        counts.incomplete = counts.incomplete or flagged
    trip_over = mission.status in TERMINAL
    return MissionSafety(
        mission_id=mission.id, status=mission.status, name=name, capture_date=mission.capture_date,
        started_at=mission.started_at or mission.dispatched_at, finished_at=mission.completed_at or mission.cancelled_at,
        trip_over=trip_over, panoramas=len(uploads), panoramas_without_check=without_check,
        totals=totals, rooms=sorted(rooms.values(), key=lambda r: r.room_name.lower()),
        # final: nothing left to run or review. Gaps that stay (not judgeable, missed by the AI, a view
        # not readable) don't block it; they are in the counts and shown next to it.
        final=(trip_over and bool(uploads) and not without_check and not totals.checks_running
               and not totals.checks_failed and not totals.awaiting_review),
    )


def _missions_safety(db: Session, project_id: str, missions: list[RobotMission]) -> list[MissionSafety]:
    uploads = _mission_panoramas(db, project_id, missions)
    file_ids = [a.id for rows in uploads.values() for a, _ in rows]
    checks_by_file: dict[str, list[SafetyCheck]] = {}
    if file_ids:
        for check in db.scalars(select(SafetyCheck).where(SafetyCheck.file_id.in_(file_ids))
                                .options(selectinload(SafetyCheck.findings))
                                .order_by(SafetyCheck.started_at.desc())):
            checks_by_file.setdefault(check.file_id, []).append(check)
    schedule_ids = {m.schedule_id for m in missions if m.schedule_id}
    names = ({s.id: s.name for s in db.scalars(select(RobotMissionSchedule).where(RobotMissionSchedule.id.in_(schedule_ids)))}
             if schedule_ids else {})
    return [_mission_safety(db, m, uploads.get(m.id, []), checks_by_file, names.get(m.schedule_id)) for m in missions]


@router.get("/projects/{project_id}/missions", response_model=list[MissionSafety])
def project_mission_safety(project_id: str, limit: int = MISSION_LIMIT, db: Session = Depends(get_db),
                           current_user: User = Depends(get_current_user)) -> list[MissionSafety]:
    """PPE compliance per room for the project's latest robot trips that had the safety check on."""
    _require_project(db, project_id, current_user)
    limit = max(1, min(limit, 100))
    missions = [m for m in db.scalars(select(RobotMission).where(RobotMission.project_id == project_id)
                                      .order_by(RobotMission.created_at.desc()).limit(limit * 5))
                if (m.robot_meta_json or {}).get("safety_check") is True][:limit]
    return _missions_safety(db, project_id, missions)


@router.get("/missions/{mission_id}", response_model=MissionSafety)
def mission_safety(mission_id: str, db: Session = Depends(get_db),
                   current_user: User = Depends(get_current_user)) -> MissionSafety:
    """PPE compliance per room for one robot trip, whether or not its safety check was on."""
    mission = db.get(RobotMission, mission_id)
    if mission is None:
        raise HTTPException(status_code=404, detail="Mission not found")
    _require_project(db, mission.project_id, current_user)
    return _missions_safety(db, mission.project_id, [mission])[0]


@router.get("/projects/{project_id}/alerts", response_model=SafetyAlerts)
def project_safety_alerts(project_id: str, db: Session = Depends(get_db),
                          current_user: User = Depends(get_current_user)) -> SafetyAlerts:
    """Small and cheap, for the sidebar badge: people awaiting review in the latest finished check
    of each panorama, how many of them the AI flagged as missing PPE, and when the newest one came."""
    _require_project(db, project_id, current_user)
    waiting = suspected = 0
    latest: datetime | None = None
    for _newest, done, _asset, _room in _latest_per_panorama(_project_checks(db, project_id)):
        if done is None:
            continue
        for f in done.findings:
            if person_outcome(f) != "awaiting":
                continue
            waiting += 1
            suspected += f.ai_status == "suspected"
            at = done.finished_at or done.started_at
            latest = at if latest is None or at > latest else latest
    return SafetyAlerts(project_id=project_id, awaiting_review=waiting, suspected=suspected, latest_at=latest)
