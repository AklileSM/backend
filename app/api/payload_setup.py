"""Routes for the "Add payload" form on the Robot page: find, try, save and remove a robot's devices.

Only a project's owner (for a robot that works in that project) or an admin may use them. The
answers list what is inside the robot, so they are only given to the same people.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.database import get_db
from app.models import Project, ProjectMember, RobotCommand, RobotMission, RobotMissionSchedule, RobotPresence, User
from app.schemas import PayloadSchedulesResponse, PayloadSetupAccess, PayloadSetupRequest, PayloadSetupResponse
from app.services.payload_setup import (
    ACTIVE,
    BUSY_WITH_PAYLOAD,
    PREFIX,
    expire_unanswered,
    forget_old_results,
    is_payload_setup,
    result_of,
)
from app.services.robot_schedules import _ACTIVE_MISSION_STATUSES, robot_can_upload_to_project

router = APIRouter()
ONLINE_WITHIN = timedelta(seconds=120)  # the same as the website's "online"
NOT_ALLOWED = "Only the project's owner or an admin can add or change payloads."


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _robot(robot_id: str, db: Session) -> User:
    robot = db.scalar(
        select(User).where(User.is_robot.is_(True), or_(User.id == robot_id, User.username == robot_id))
    )
    if robot is None:
        raise HTTPException(status_code=404, detail="Robot not found")
    return robot


def _allowed(project_id: str, robot: User, user: User, db: Session) -> bool:
    if user.is_robot or db.scalar(select(Project.id).where(Project.id == project_id)) is None:
        return False
    if not robot_can_upload_to_project(db, robot_user_id=robot.id, project_id=project_id):
        return False
    if user.is_admin:
        return True
    role = db.scalar(
        select(ProjectMember.role).where(ProjectMember.project_id == project_id, ProjectMember.user_id == user.id)
    )
    return role == "owner"


def _not_ready(robot: User, db: Session) -> str | None:
    """Why the robot can't do this right now, or None."""
    presence = db.scalar(select(RobotPresence).where(RobotPresence.robot_user_id == robot.id))
    if presence is None or _now() - presence.last_seen_at > ONLINE_WITHIN:
        return "The robot is offline."
    heartbeat = (presence.payload_json or {}).get("heartbeat") or {}
    # An agent without this would never answer, and the step would hold up the robot's queue.
    if heartbeat.get("payload_setup") is not True:
        return "This robot's software can't add payloads from SiteScope yet. It needs the newer robot agent with payload drivers on."
    active_mission = db.scalar(
        select(RobotMission.id).where(
            RobotMission.robot_user_id == robot.id, RobotMission.status.in_(_ACTIVE_MISSION_STATUSES)
        ).limit(1)
    )
    if active_mission is not None:
        return "The robot is running a capture. Try again when it has finished."
    return None


def _respond(command: RobotCommand) -> PayloadSetupResponse:
    return PayloadSetupResponse(
        id=command.id, action=command.kind[len(PREFIX):], status=command.status, detail=command.detail,
        result=result_of(command),
    )


def _command(robot_id: str, command_id: str, project_id: str, user: User, db: Session) -> RobotCommand:
    robot = _robot(robot_id, db)
    if not _allowed(project_id, robot, user, db):
        raise HTTPException(status_code=403, detail=NOT_ALLOWED)
    expire_unanswered(db, robot.id)
    command = db.scalar(
        select(RobotCommand).where(RobotCommand.id == command_id, RobotCommand.robot_user_id == robot.id)
    )
    if command is None or not is_payload_setup(command.kind):
        raise HTTPException(status_code=404, detail="Step not found")
    return command


@router.get("/robots/{robot_id}/payload-setup", response_model=PayloadSetupAccess)
def get_payload_setup_access(
    robot_id: str,
    project_id: str = Query(min_length=1, max_length=36),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PayloadSetupAccess:
    robot = _robot(robot_id, db)
    if not _allowed(project_id, robot, current_user, db):
        return PayloadSetupAccess(allowed=False, ready=False, reason=NOT_ALLOWED)
    reason = _not_ready(robot, db)
    return PayloadSetupAccess(allowed=True, ready=reason is None, reason=reason)


@router.post("/robots/{robot_id}/payload-setup", response_model=PayloadSetupResponse, status_code=201)
def start_payload_setup_step(
    robot_id: str,
    payload: PayloadSetupRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PayloadSetupResponse:
    robot = _robot(robot_id, db)
    if not _allowed(payload.project_id, robot, current_user, db):
        raise HTTPException(status_code=403, detail=NOT_ALLOWED)
    reason = _not_ready(robot, db)
    if reason is not None:
        raise HTTPException(status_code=409, detail=reason)
    expire_unanswered(db, robot.id)
    # Never hand back the running one, as connect does: its device is a different one.
    active = db.scalar(
        select(RobotCommand).where(RobotCommand.robot_user_id == robot.id, RobotCommand.status.in_(ACTIVE)).limit(1)
    )
    if active is not None:
        raise HTTPException(
            status_code=409,
            detail=BUSY_WITH_PAYLOAD if is_payload_setup(active.kind)
            else "The robot is busy connecting, disconnecting or mapping. Try again when it has finished.",
        )
    forget_old_results(db, robot.id)
    command = RobotCommand(
        robot_user_id=robot.id,
        robot_username=robot.username,
        requested_by_user_id=current_user.id,
        kind=PREFIX + payload.action,
        params_json={**payload.params, "project_id": payload.project_id},
        status="queued",
    )
    db.add(command)
    db.commit()
    db.refresh(command)
    return _respond(command)


@router.get("/robots/{robot_id}/payload-setup/{command_id}", response_model=PayloadSetupResponse)
def get_payload_setup_step(
    robot_id: str,
    command_id: str,
    project_id: str = Query(min_length=1, max_length=36),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PayloadSetupResponse:
    return _respond(_command(robot_id, command_id, project_id, current_user, db))


@router.post("/robots/{robot_id}/payload-setup/{command_id}/cancel", response_model=PayloadSetupResponse)
def cancel_payload_setup_step(
    robot_id: str,
    command_id: str,
    project_id: str = Query(min_length=1, max_length=36),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PayloadSetupResponse:
    command = _command(robot_id, command_id, project_id, current_user, db)
    if command.status in ACTIVE:
        command.status = "cancelled"
        command.detail = "Cancelled."
        command.completed_at = _now()
        db.commit()
        db.refresh(command)
    return _respond(command)


@router.get("/robots/{robot_id}/payloads/{payload_id}/schedules", response_model=PayloadSchedulesResponse)
def list_schedules_with_payload(
    robot_id: str,
    payload_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> PayloadSchedulesResponse:
    """Switched-on schedules that order this payload: asked before removing it."""
    robot = _robot(robot_id, db)
    mine = set(db.scalars(select(ProjectMember.project_id).where(ProjectMember.user_id == current_user.id)).all())
    names, hidden = [], 0
    for schedule in db.scalars(
        select(RobotMissionSchedule)
        .where(RobotMissionSchedule.robot_user_id == robot.id, RobotMissionSchedule.enabled.is_(True))
        .order_by(RobotMissionSchedule.name.asc())
    ).all():
        order = (schedule.robot_meta_json or {}).get("payloads")
        order = order if isinstance(order, list) else []
        if not any(isinstance(p, dict) and p.get("id") == payload_id for p in order):
            continue
        if current_user.is_admin or schedule.project_id in mine:
            names.append(schedule.name)
        else:
            hidden += 1
    return PayloadSchedulesResponse(names=names, hidden=hidden)
