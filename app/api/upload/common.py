"""Shared helpers for the upload routes.

Everything that more than one upload kind needs lives here: constants,
display-name generation, MinIO bucket selection, the SHA-256 duplicate
check, manifest read/write, the membership/permission gate, and the
shared activity-log entry shape.
"""

from __future__ import annotations

import mimetypes
import os
import tempfile
from datetime import date
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app.config import get_settings
from app.models import FileAsset, ProjectMember, Room, User
from app.services.activity import log_activity
from app.services.shapes import OTHER, SHAPES, allowed_media_types, is_known

settings = get_settings()

# Every shape in the registry (app/services/shapes.py). The human /single route
# rejects any other value with 400; the robot route stores unknown values as
# "other" instead (see _resolve_robot_media_type).
_ALLOWED_MEDIA = allowed_media_types()

# Chunk sizes when streaming an upload to disk.  32 MB for pointclouds (large
# files, fewer request boundaries); 1 MB for the smaller media types.
_POINTCLOUD_CHUNK = 32 * 1024 * 1024
_UPLOAD_CHUNK = 1 * 1024 * 1024

# Where chunked-upload sessions stage their `.part` files.  Sub-dir per
# `upload_id` keeps cleanup trivial.
_POINTCLOUD_UPLOAD_DIR = Path(tempfile.gettempdir()) / "a6_pointcloud_uploads"

_CANONICAL_EXTENSION: dict[str, str] = {key: shape.canonical_extension for key, shape in SHAPES.items()}

# What a file's content type must look like for each viewable shape. A robot
# upload whose file doesn't match (e.g. "image" but the file is a raw .insv) is
# stored as "other" (download only) rather than rejected or shown broken.
_CONTENT_PREFIX: dict[str, tuple[str, ...]] = {
    "image": ("image/",),
    "image360": ("image/",),
    "video": ("video/",),
    "video360": ("video/",),
    "audio": ("audio/",),
}


# ---------------------------------------------------------------------------
# Permission gate
# ---------------------------------------------------------------------------


def _require_can_upload(user: User, room: Room, db: Session) -> None:
    """Admins bypass.  Otherwise the user must be an `owner` or `editor`
    member of the project that owns this room."""
    if user.is_admin:
        return
    member = db.scalar(
        select(ProjectMember).where(
            ProjectMember.project_id == room.project_id,
            ProjectMember.user_id == user.id,
        )
    )
    if member is None or member.role not in ("owner", "editor"):
        raise HTTPException(status_code=403, detail="Only project owners and editors can upload files")


# ---------------------------------------------------------------------------
# Activity log
# ---------------------------------------------------------------------------


def _log_upload_activity(
    db: Session,
    *,
    room: Room,
    asset: FileAsset,
    current_user: User,
    source: str | None = None,
) -> None:
    """Record an `upload.<media_type>` row on the project activity feed.

    Centralised here so every upload path (small, chunked, direct-MinIO,
    point-cloud) records the same shape of metadata. ``source`` tags the
    origin of the upload (e.g. "robot") so automated captures are
    distinguishable from human uploads in the feed; omitted for human uploads.
    """
    metadata = {
        "file_name": asset.display_name,
        "room_name": room.name,
        "room_slug": room.slug,
        "capture_date": asset.capture_date.isoformat(),
    }
    if source:
        metadata["source"] = source
    log_activity(
        db,
        project_id=room.project_id,
        actor=current_user,
        action=f"upload.{asset.media_type}",
        target_type="file_asset",
        target_id=asset.id,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# Display-name + storage-path generation
# ---------------------------------------------------------------------------


def _ext_from_content_type(content_type: str, fallback: str) -> str:
    """Derive a clean extension from MIME type, falling back to the provided value."""
    ct = content_type.lower()
    if "jpeg" in ct or "jpg" in ct:
        return ".jpg"
    if "png" in ct:
        return ".png"
    if "webp" in ct:
        return ".webp"
    if "gif" in ct:
        return ".gif"
    if "mp4" in ct:
        return ".mp4"
    if "quicktime" in ct:
        return ".mov"
    if "pdf" in ct:
        return ".pdf"
    if "octet-stream" in ct or not ct:
        return fallback
    guessed = mimetypes.guess_extension(ct)
    return guessed if guessed else fallback


def _generate_display_name(
    *,
    room: Room,
    capture_date: date,
    media_type: str,
    content_type: str,
    original_filename: str,
    db: Session,
) -> str:
    """Return a name like ``room3-20260329-001.jpg``."""
    orig_ext = os.path.splitext(original_filename)[1]
    canonical_fallback = _CANONICAL_EXTENSION.get(media_type, ".bin")
    ext = _ext_from_content_type(content_type, orig_ext or canonical_fallback)

    # Count existing assets for this room + date + media_type so each media
    # category has an independent sequence.
    seq: int = db.scalar(
        select(func.count()).where(
            FileAsset.room_id == room.id,
            FileAsset.capture_date == capture_date,
            FileAsset.media_type == media_type,
        )
    ) or 0
    seq += 1

    compact_date = capture_date.strftime("%Y%m%d")
    return f"{room.slug}-{compact_date}-{seq:03d}{ext}"


def _build_object_name(room_id: str, capture_date: date, display_name: str) -> str:
    return f"{room_id}/{capture_date.isoformat()}/{display_name}"


def _bucket_for_media_type(media_type: str) -> str:
    bucket = SHAPES[media_type].bucket if media_type in SHAPES else "images"
    if bucket == "pointclouds":
        return settings.minio_bucket_pointclouds
    if bucket == "pdfs":
        return settings.minio_bucket_pdfs
    return settings.minio_bucket_images


def _guess_content_type(filename: str | None, declared: str | None) -> str:
    return (
        declared
        or mimetypes.guess_type(filename or "")[0]
        or "application/octet-stream"
    )


def _looks_like_pdf(filename: str | None, content_type: str | None) -> bool:
    return "pdf" in (content_type or "").lower() or (filename or "").lower().endswith(".pdf")


def _resolve_robot_media_type(
    media_type: str | None, filename: str | None, declared_content_type: str | None
) -> tuple[str, str | None]:
    """Decide how a robot upload is stored. Returns (stored shape, requested type if different).

    Robot uploads are never refused for their type: a value the registry doesn't know, or a
    file whose content doesn't fit its declared shape, is kept as "other" (download only) and
    the type the robot asked for is remembered in the file's payload details.
    """
    requested = (media_type or "").strip().lower()[:64] or None
    if not requested or not is_known(requested):
        return OTHER, requested
    content_type = _guess_content_type(filename, declared_content_type).lower()
    prefixes = _CONTENT_PREFIX.get(requested)
    if prefixes and not content_type.startswith(prefixes):
        return OTHER, requested
    if requested == "pdf" and not _looks_like_pdf(filename, content_type):
        return OTHER, requested
    return requested, None


def _pointcloud_upload_path(upload_id: str) -> Path:
    return _POINTCLOUD_UPLOAD_DIR / upload_id


def _safe_filename(name: str) -> str:
    base = os.path.basename(name or "").strip()
    if not base:
        return "upload.laz"
    return base


# ---------------------------------------------------------------------------
# Duplicate detection
# ---------------------------------------------------------------------------


def _check_duplicate(db: Session, room_id: str, capture_date: date, sha256_hash: str) -> None:
    """Raise 409 if an identical file already exists anywhere in the system."""
    existing = db.scalar(
        select(FileAsset)
        .where(FileAsset.sha256_hash == sha256_hash)
        .options(joinedload(FileAsset.room))
    )
    if existing is not None:
        room_name = existing.room.name if existing.room else "an unknown room"
        raise HTTPException(
            status_code=409,
            detail=f"This file has already been uploaded to {room_name} on {existing.capture_date} as \"{existing.display_name}\".",
        )


# ---------------------------------------------------------------------------
# Chunked-upload manifest
# ---------------------------------------------------------------------------


def _read_upload_manifest(manifest_path: Path) -> dict[str, str]:
    meta: dict[str, str] = {}
    for raw in manifest_path.read_text(encoding="utf-8").splitlines():
        if "=" not in raw:
            continue
        k, v = raw.split("=", 1)
        meta[k] = v
    return meta
