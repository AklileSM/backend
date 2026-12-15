"""Explorer endpoints, user-facing file listing.

* `/my-uploads`        — assets uploaded by the current user, project-
                          scoped optionally.
* `/search`             — fuzzy trigram + ILIKE search across display name,
                          original name, room name. Optional ISO-date exact
                          match.
* `/explorer/dates`     — per-date media counts, used by the calendar
                          highlighter.
* `/explorer/date/{d}`  — all files captured on a single date, grouped by
                          room name.
* `/explorer/room/{slug}` — all files in a project-scoped room, grouped by date.

All routes are auth-gated except `/my-uploads` and `/search`, which are
gated by project membership (admins bypass).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import cast, func, or_, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Session, selectinload

from app.api.deps import get_current_user
from app.database import get_db
from app.models import Capture, FileAsset, Measurement, Project, ProjectMember, Room, User
from app.schemas import (
    DateMediaCounts,
    ExplorerByDateResponse,
    ExplorerByRoomResponse,
    ExplorerDatesSummaryResponse,
    MyUploadItemResponse,
    RoomMediaGroup,
)

from app.services.shapes import CORE_GROUPS, allowed_media_types

from .common import (
    _add_to_group,
    _empty_group,
    _media_key,
    _serialize_my_upload,
)

router = APIRouter()


@router.get("/my-uploads", response_model=list[MyUploadItemResponse])
def list_my_uploads(
    project_slug: str | None = None,
    media_type: str | None = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[MyUploadItemResponse]:
    """Assets uploaded by the current user.

    Optional `project_slug` scopes the result to a single project; the caller
    must be a member (or a global admin). Optional `media_type` filters to one
    of image / video / pointcloud / pdf, used by the profile page to power
    its Images / Videos / PDFs side-rail.

    The uploader id is stored in `file_assets.metadata_json.uploaded_by_user_id`.
    Comparing via `cast(JSONB)['key'].astext` avoids the JSON-quoting pitfall
    that a naive `cast(String)` would hit.
    """
    if media_type is not None and media_type not in allowed_media_types():
        raise HTTPException(status_code=400, detail="Invalid media_type")

    stmt = (
        select(FileAsset, Room)
        .join(Room, FileAsset.room_id == Room.id)
        .where(cast(FileAsset.metadata_json, JSONB)["uploaded_by_user_id"].astext == current_user.id)
        .order_by(FileAsset.created_at.desc())
    )

    if project_slug:
        project = db.scalar(select(Project).where(Project.slug == project_slug))
        if project is None:
            raise HTTPException(status_code=404, detail="Project not found")
        if not current_user.is_admin:
            membership = db.scalar(
                select(ProjectMember).where(
                    ProjectMember.project_id == project.id,
                    ProjectMember.user_id == current_user.id,
                )
            )
            if membership is None:
                raise HTTPException(status_code=403, detail="Not a member of this project")
        stmt = stmt.where(Room.project_id == project.id)

    if media_type:
        stmt = stmt.where(FileAsset.media_type == media_type)

    rows = db.execute(stmt).all()
    return [_serialize_my_upload(asset, room) for asset, room in rows]


@router.get("/search", response_model=list[MyUploadItemResponse])
def search_files(
    q: str,
    project_slug: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> list[MyUploadItemResponse]:
    """Fuzzy, project-scoped file search.

    Powers the header search box. Matches on display_name, original_name, and
    room.name with trigram similarity + ILIKE (for short prefix queries that
    trigram alone misses). If `q` parses as an ISO date, capture_date matches
    exactly too. Results are ordered by max similarity, then created_at.

    Membership-gated the same way as /my-uploads.
    """
    query = (q or "").strip()
    if not query:
        return []
    # Cap pathological queries early, Postgres handles the rest cheaply with
    # the trigram indexes.
    if len(query) > 100:
        query = query[:100]

    project = db.scalar(select(Project).where(Project.slug == project_slug))
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    if not current_user.is_admin:
        membership = db.scalar(
            select(ProjectMember).where(
                ProjectMember.project_id == project.id,
                ProjectMember.user_id == current_user.id,
            )
        )
        if membership is None:
            raise HTTPException(status_code=403, detail="Not a member of this project")

    # Detect "YYYY-MM-DD", gives users a way to jump to a date directly.
    parsed_date = None
    try:
        parsed_date = date.fromisoformat(query)
    except ValueError:
        pass

    like_pattern = f"%{query}%"
    similarity = func.greatest(
        func.similarity(FileAsset.display_name, query),
        func.similarity(FileAsset.original_name, query),
        func.similarity(Room.name, query),
    ).label("score")

    # `op('%')` is the pg_trgm similarity operator, uses the GIN index built
    # in ensure_search_trigram_indexes(). The ILIKE clauses widen the net for
    # short prefixes that fall below the default 0.3 similarity threshold.
    match_clauses = [
        FileAsset.display_name.ilike(like_pattern),
        FileAsset.original_name.ilike(like_pattern),
        Room.name.ilike(like_pattern),
        FileAsset.display_name.op("%")(query),
        FileAsset.original_name.op("%")(query),
        Room.name.op("%")(query),
    ]
    if parsed_date is not None:
        match_clauses.append(FileAsset.capture_date == parsed_date)

    stmt = (
        select(FileAsset, Room, similarity)
        .join(Room, FileAsset.room_id == Room.id)
        .where(Room.project_id == project.id)
        .where(or_(*match_clauses))
        .order_by(similarity.desc(), FileAsset.created_at.desc())
        .limit(20)
    )
    rows = db.execute(stmt).all()
    return [_serialize_my_upload(asset, room) for asset, room, _score in rows]


@router.get("/explorer/dates", response_model=ExplorerDatesSummaryResponse)
def explorer_dates_summary(db: Session = Depends(get_db)) -> ExplorerDatesSummaryResponse:
    """Per-date file counts per explorer group (shape registry), for the calendar."""
    stmt = (
        select(FileAsset.capture_date, FileAsset.media_type, func.count())
        .group_by(FileAsset.capture_date, FileAsset.media_type)
        .order_by(FileAsset.capture_date.asc())
    )
    totals: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for capture_date, media_type, count in db.execute(stmt):
        totals[capture_date.isoformat()][_media_key(media_type)] += int(count or 0)
    dates: dict[str, DateMediaCounts] = {}
    for day, groups in totals.items():
        dates[day] = DateMediaCounts(
            images=groups.get("images", 0),
            videos=groups.get("videos", 0),
            pointclouds=groups.get("pointclouds", 0),
            pdfs=groups.get("pdfs", 0),
            extra={k: v for k, v in groups.items() if k not in CORE_GROUPS and v},
        )
    return ExplorerDatesSummaryResponse(dates=dates)


def _measurement_counts_by_room(db: Session, *, capture_date: date | None = None, room_id: str | None = None):
    """Number of measurements per (room id, capture date) from robot capture records."""
    stmt = (
        select(Capture.room_id, Capture.capture_date, func.count(Measurement.id))
        .join(Measurement, Measurement.capture_id == Capture.id)
        .where(Capture.room_id.is_not(None))
        .group_by(Capture.room_id, Capture.capture_date)
    )
    if capture_date is not None:
        stmt = stmt.where(Capture.capture_date == capture_date)
    if room_id is not None:
        stmt = stmt.where(Capture.room_id == room_id)
    return [(rid, day, int(count or 0)) for rid, day, count in db.execute(stmt)]


@router.get("/explorer/date/{capture_date}", response_model=ExplorerByDateResponse)
def explorer_by_date(capture_date: date, db: Session = Depends(get_db)) -> ExplorerByDateResponse:
    rooms = db.scalars(select(Room).order_by(Room.sort_order.asc())).all()
    room_map: dict[str, RoomMediaGroup] = {room.name: _empty_group() for room in rooms}

    stmt = (
        select(FileAsset)
        .join(Room)
        .options(selectinload(FileAsset.room))
        .where(FileAsset.capture_date == capture_date)
        .order_by(Room.sort_order.asc(), FileAsset.display_name.asc())
    )
    assets = db.scalars(stmt).all()
    for asset in assets:
        group = room_map.setdefault(asset.room.name, _empty_group())
        _add_to_group(group, asset)

    room_names = {room.id: room.name for room in rooms}
    for room_id, _day, count in _measurement_counts_by_room(db, capture_date=capture_date):
        name = room_names.get(room_id)
        if name is not None:
            room_map.setdefault(name, _empty_group()).measurement_count += count

    return ExplorerByDateResponse(date=capture_date.isoformat(), rooms=room_map)


@router.get("/explorer/room/{room_slug}", response_model=ExplorerByRoomResponse)
def explorer_by_room(
    room_slug: str,
    project_id: str | None = None,
    db: Session = Depends(get_db),
) -> ExplorerByRoomResponse:
    room_stmt = select(Room).where(Room.slug == room_slug)
    if project_id:
        room = db.scalar(room_stmt.where(Room.project_id == project_id))
    else:
        # Legacy callers did not send project context. Continue to support a
        # globally unique slug, but never silently select the first row when
        # multiple projects use the same room slug.
        matches = db.scalars(room_stmt.limit(2)).all()
        if len(matches) > 1:
            raise HTTPException(
                status_code=400,
                detail="project_id is required when a room slug exists in multiple projects",
            )
        room = matches[0] if matches else None
    if room is None:
        raise HTTPException(status_code=404, detail="Room not found")

    stmt = (
        select(FileAsset)
        .where(FileAsset.room_id == room.id)
        .order_by(FileAsset.capture_date.asc(), FileAsset.display_name.asc())
    )
    assets = db.scalars(stmt).all()
    dates_map: dict[str, RoomMediaGroup] = defaultdict(_empty_group)
    for asset in assets:
        day = asset.capture_date.isoformat()
        _add_to_group(dates_map[day], asset)
    for _room_id, day, count in _measurement_counts_by_room(db, room_id=room.id):
        dates_map[day.isoformat()].measurement_count += count

    return ExplorerByRoomResponse(room=room.slug, room_name=room.name, dates=dict(dates_map))
