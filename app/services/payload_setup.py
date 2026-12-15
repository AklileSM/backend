"""The "Add payload" form's steps, kept as robot commands (``payload_scan``, ``payload_test``...).

They use the same queue as connect and disconnect, so the rest of SiteScope must not mistake them for
a connection change: every query about the robot's connection leaves them out (``not_payload_setup``).
What a device added from here may do is decided on the robot, which checks every entry itself
(robot/payload_drivers/general/website_devices.py).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import HTTPException
from sqlalchemy import not_, select
from sqlalchemy.orm import Session

from app.models import RobotCommand

PREFIX = "payload_"
ACTIVE = ("queued", "dispatched", "running")
# The robot gives up after about three minutes; a step older than this will never be answered.
ANSWER_WITHIN = timedelta(minutes=5)
MAX_RESULT_BYTES = 7_000_000  # three preview pictures at most
BUSY_WITH_PAYLOAD = "The robot is busy with a payload being set up. Try again in a moment."


def is_payload_setup(kind: str) -> bool:
    return str(kind).startswith(PREFIX)


def not_payload_setup() -> Any:
    return not_(RobotCommand.kind.like("payload\\_%", escape="\\"))


def check_result_size(result: dict[str, Any]) -> dict[str, Any]:
    if len(json.dumps(result)) > MAX_RESULT_BYTES:
        raise HTTPException(status_code=413, detail="The robot's answer is too large")
    return result


def result_of(command: RobotCommand) -> dict[str, Any] | None:
    result = (command.progress_json or {}).get("result")
    return result if isinstance(result, dict) else None


def expire_unanswered(db: Session, robot_user_id: str, now: datetime | None = None) -> None:
    """Close steps the robot never answered, so they can't block Connect for ever."""
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    stale = db.scalars(
        select(RobotCommand).where(
            RobotCommand.robot_user_id == robot_user_id,
            RobotCommand.kind.like("payload\\_%", escape="\\"),
            RobotCommand.status.in_(ACTIVE),
            RobotCommand.created_at < now - ANSWER_WITHIN,
        )
    ).all()
    for command in stale:
        command.status = "failed"
        command.detail = "The robot didn't answer. Check that it is on and connected to the network."
        command.completed_at = now
    if stale:
        db.commit()


def forget_old_results(db: Session, robot_user_id: str) -> None:
    """Test pictures are only for the form: drop the earlier ones (the caller commits)."""
    for command in db.scalars(
        select(RobotCommand).where(
            RobotCommand.robot_user_id == robot_user_id,
            RobotCommand.kind.like("payload\\_%", escape="\\"),
            RobotCommand.progress_json.is_not(None),
        )
    ).all():
        if result_of(command) is not None:
            command.progress_json = None
