"""What the assistant can tell and show about a project's files: days named in a message, how many
captures a day or a room has. It only reads, and only for people with access to the project."""
from __future__ import annotations

import re
from datetime import date, timedelta

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.robot_missions import _require_project_access
from app.models import FileAsset, Project, Room, User
from app.services.shapes import SHAPES, group_for

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4, "may": 5,
    "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_MONTH = r"(?P<m>" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_DAY = r"(?P<d>[0-3]?\d)(?:st|nd|rd|th)?"
# A year: four digits, or two after a colon, comma or apostrophe ("October 7:26" is how speech
# recognition wrote "October 7, '26"). Two digits alone could be a time ("October 7 10 pm").
_YEAR = r"(?:,?\s+(?P<y4>(?:19|20)\d\d)\b|\s*[:,']\s*'?(?P<y2>\d\d)\b(?!\s*(?:am|pm|a\.m|p\.m|o'?clock)))?"
_DATE_RES = [
    re.compile(rf"\b(?:the\s+)?{_DAY}\s+(?:of\s+)?{_MONTH}\b{_YEAR}", re.I),
    re.compile(rf"\b{_MONTH}\s+(?:the\s+)?{_DAY}\b{_YEAR}", re.I),
    re.compile(r"\b(?P<y4>(?:19|20)\d\d)-(?P<mn>[01]?\d)-(?P<d>[0-3]?\d)\b"),
]
_RELATIVE_RE = re.compile(r"\b(today|yesterday)(?:['’]s)?\b", re.I)
MEDIA_LABELS = {"image": ("image", "images"), "pointcloud": ("point cloud", "point clouds"),
                "video": ("video", "videos"), "pdf": ("PDF", "PDFs"), "image360": ("360° image", "360° images"),
                "video360": ("360° video", "360° videos"), "audio": ("audio recording", "audio recordings"),
                "measurements": ("measurement file", "measurement files"),
                "other": ("download-only file", "download-only files")}


def named_date(text: str, today: date) -> date | None:
    """The day a message names ("7th of October 2026", "October 7:26", "yesterday"), or None. With
    no year it's the latest such day that isn't in the future."""
    found = date_span(text, today)
    return found[0] if found else None


def date_span(text: str, today: date) -> tuple[date, int, int, bool] | None:
    """The day a message names, where it is in the text, and whether it was "today"/"yesterday"."""
    relative = _RELATIVE_RE.search(text)
    for pattern in _DATE_RES:
        match = pattern.search(text)
        if not match:
            continue
        groups = match.groupdict()
        month = int(groups["mn"]) if groups.get("mn") else _MONTHS[groups["m"].lower()]
        year = (int(groups["y4"]) if groups.get("y4")
                else 2000 + int(groups["y2"]) if groups.get("y2") else None)
        try:
            day = date(year or today.year, month, int(groups["d"]))
            if year is None and day > today:
                day = date(today.year - 1, month, int(groups["d"]))
        except ValueError:
            return None  # "February 30"
        return day, match.start(), match.end(), False
    if relative:
        day = today if relative.group(1).lower() == "today" else today - timedelta(days=1)
        return day, relative.start(), relative.end(), True
    return None


def say_date(day: date) -> str:
    return f"{day.day} {day:%B %Y}"


def can_see(db: Session, project: Project, user: User) -> bool:
    try:
        _require_project_access(project, user, db)
    except HTTPException:
        return False
    return True


def _files(project: Project):
    return select(FileAsset).join(Room, Room.id == FileAsset.room_id).where(Room.project_id == project.id)


def say_counts(counts: dict[str, int]) -> str:
    parts = [f"{n} {MEDIA_LABELS.get(kind, (kind, kind + 's'))[n != 1]}" for kind, n in counts.items() if n]
    if not parts:
        return "no files"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def day_counts(db: Session, project: Project, day: date) -> dict[str, int]:
    rows = db.execute(
        _files(project).with_only_columns(FileAsset.media_type, func.count())
        .where(FileAsset.capture_date == day).group_by(FileAsset.media_type)
    ).all()
    return {kind: n for kind, n in sorted(rows)}


def nearest_days(db: Session, project: Project, day: date) -> tuple[date | None, date | None]:
    """The closest days before and after `day` that have files."""
    days = _files(project).with_only_columns(FileAsset.capture_date)
    before = db.scalar(days.where(FileAsset.capture_date < day).order_by(FileAsset.capture_date.desc()).limit(1))
    after = db.scalar(days.where(FileAsset.capture_date > day).order_by(FileAsset.capture_date.asc()).limit(1))
    return before, after


def room_summaries(db: Session, project: Project) -> list[str]:
    """One line per room with files: "Room 5: 12 images and 3 point clouds, latest 7 October 2026"."""
    rows = db.execute(
        _files(project).with_only_columns(Room.id, Room.name, FileAsset.media_type, func.count(),
                                          func.max(FileAsset.capture_date))
        .group_by(Room.id, Room.name, FileAsset.media_type)
    ).all()
    rooms: dict[str, dict] = {}
    for room_id, name, kind, n, latest in rows:
        room = rooms.setdefault(room_id, {"name": name, "counts": {}, "latest": latest})
        room["counts"][kind] = n
        room["latest"] = max(room["latest"], latest)
    order = {room_id: index for index, room_id in enumerate(db.scalars(
        select(Room.id).where(Room.project_id == project.id).order_by(Room.sort_order.asc(), Room.name.asc())))}
    return [f"{room['name']}: {say_counts(dict(sorted(room['counts'].items())))}, latest {say_date(room['latest'])}"
            for room_id, room in sorted(rooms.items(), key=lambda item: order.get(item[0], 0))]


# What people call each kind of file. "file" is any kind.
KIND_WORDS = {"image": "image", "photo": "image", "picture": "image", "pic": "image", "panorama": "image",
              "360": "image", "point cloud": "pointcloud", "pointcloud": "pointcloud", "scan": "pointcloud",
              "video": "video", "pdf": "pdf", "file": None}


def files_shown(db: Session, project: Project, room: Room | None, day: date | None,
                kind: str | None) -> list[FileAsset]:
    """The files a page shows, in its order. The Room explorer (a room): newest day first, then by
    name. The Files page (a day): rooms in the sidebar's order, then by name."""
    query = _files(project)
    if room is not None:
        query = query.where(FileAsset.room_id == room.id)
    if day is not None:
        query = query.where(FileAsset.capture_date == day)
    if kind is not None:
        # "Image" is everything on the Images tab, 360° ones included; the same for videos.
        query = query.where(FileAsset.media_type.in_([s.key for s in SHAPES.values() if s.group == group_for(kind)]))
    if room is not None:
        query = query.order_by(FileAsset.capture_date.desc(), FileAsset.display_name.asc())
    else:
        query = query.order_by(Room.sort_order.asc(), Room.name.asc(), FileAsset.display_name.asc())
    return list(db.scalars(query))


def recent_days(db: Session, project: Project, limit: int = 8) -> list[date]:
    return list(db.scalars(
        _files(project).with_only_columns(FileAsset.capture_date).distinct()
        .order_by(FileAsset.capture_date.desc()).limit(limit)
    ))
