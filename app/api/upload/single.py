"""POST /single, single-request upload for images, videos, and PDFs.

Pointcloud uploads also enter through this route (the frontend sends
``media_type=pointcloud``) but delegate to `_upload_pointcloud` below, which
streams to a temp file and submits the asset to the conversion pool.  The
chunked / direct upload paths under `/pointcloud/...` are the preferred
flows for multi-GB scans; this is the fallback for small ones.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import mimetypes
import os
import tempfile
import uuid
from datetime import date

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.config import get_settings
from app.database import get_db
from app.models import FileAsset, Room, User
from app.schemas import UploadResponse
from app.services.ai import generate_and_cache_ai_description
from app.services.captures import CaptureLink, apply_capture_link
from app.services.media_thumbnails import generate_media_thumbnail
from app.services.pointcloud import submit_conversion
from app.services.storage import storage_service

from .common import (
    _ALLOWED_MEDIA,
    _POINTCLOUD_CHUNK,
    _UPLOAD_CHUNK,
    _bucket_for_media_type,
    _build_object_name,
    _check_duplicate,
    _generate_display_name,
    _log_upload_activity,
    _require_can_upload,
)

logger = logging.getLogger(__name__)
router = APIRouter()
settings = get_settings()


@router.post("/single", response_model=UploadResponse)
async def upload_single(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    room_id: str = Form(...),
    media_type: str = Form(...),
    capture_date: date = Form(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
) -> UploadResponse:
    if media_type not in _ALLOWED_MEDIA:
        raise HTTPException(status_code=400, detail="Invalid media_type")

    room = db.scalar(select(Room).where(Room.id == room_id))
    if room is None:
        raise HTTPException(status_code=404, detail="Room not found")
    _require_can_upload(current_user, room, db)

    return await _store_upload(
        file=file,
        room=room,
        media_type=media_type,
        capture_date=capture_date,
        background_tasks=background_tasks,
        current_user=current_user,
        db=db,
    )


async def _store_upload(
    *,
    file: UploadFile,
    room: Room,
    media_type: str,
    capture_date: date,
    background_tasks: BackgroundTasks,
    current_user: User,
    db: Session,
    extra_metadata: dict | None = None,
    activity_source: str | None = None,
    capture_link: CaptureLink | None = None,
) -> UploadResponse:
    """Stream a file to MinIO and record the FileAsset.

    Shared by the human ``/single`` route and the robot ``/robot`` route.
    ``extra_metadata`` is merged into ``file_assets.metadata_json`` (used by the
    robot path to attach pose / mission provenance) and ``activity_source`` tags
    the activity-feed entry (e.g. "robot"). ``capture_link`` (robot uploads)
    attaches the payload details, the capture record and any measurements sent
    with the file. Callers must validate ``media_type`` and resolve +
    permission-check ``room`` before calling.
    """
    if media_type == "pdf":
        fn = (file.filename or "").lower()
        ct = (file.content_type or "").lower()
        if "pdf" not in ct and not fn.endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Expected a PDF file")

    content_type = (
        file.content_type
        or mimetypes.guess_type(file.filename or "")[0]
        or "application/octet-stream"
    )
    if media_type == "pdf" and "pdf" not in content_type.lower():
        content_type = "application/pdf"

    display_name = _generate_display_name(
        room=room,
        capture_date=capture_date,
        media_type=media_type,
        content_type=content_type,
        original_filename=file.filename or "",
        db=db,
    )
    object_name = _build_object_name(room.id, capture_date, display_name)
    bucket_name = _bucket_for_media_type(media_type)
    extension = os.path.splitext(display_name)[1]

    # --- Point clouds: stream to a temp file to avoid loading GBs into RAM ---
    if media_type == "pointcloud":
        return await _upload_pointcloud(
            file=file,
            room=room,
            capture_date=capture_date,
            object_name=object_name,
            bucket_name=bucket_name,
            content_type=content_type,
            extension=extension,
            current_user=current_user,
            db=db,
            extra_metadata=extra_metadata,
            activity_source=activity_source,
            capture_link=capture_link,
        )

    # Site photos get the AI description. A picture from another payload (a thermal image is
    # stored as an "image" too) is not a site photo: describing it as one would mislead.
    site_photo = media_type == "image" and _from_camera(capture_link)

    # --- All other types: stream to a temp file to avoid loading large files into RAM ---
    tmp_fd, tmp_path = tempfile.mkstemp(suffix=extension)
    file_size = 0
    hasher = hashlib.sha256()
    try:
        with os.fdopen(tmp_fd, "wb") as tmp_file:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK)
                if not chunk:
                    break
                file_size += len(chunk)
                if file_size > settings.max_upload_size_bytes:
                    raise HTTPException(status_code=413, detail="File too large")
                hasher.update(chunk)
                tmp_file.write(chunk)

        sha256_hash = hasher.hexdigest()
        _check_duplicate(db, room.id, capture_date, sha256_hash)

        storage_service.upload_file_path(
            bucket_name=bucket_name,
            object_name=object_name,
            file_path=tmp_path,
            content_type=content_type,
        )

        thumbnail_bucket_name = None
        thumbnail_object_name = None
        thumbnail: bytes | None = None
        if media_type in ("image", "image360") and content_type.startswith("image/"):
            with open(tmp_path, "rb") as f:
                raw = f.read()
            thumbnail = await asyncio.get_event_loop().run_in_executor(
                None, storage_service.generate_thumbnail, raw
            )
        elif media_type in ("video", "video360", "audio"):
            # First video frame / audio waveform. Needs ffmpeg; without it the
            # explorer shows the shape's icon, as it always has for videos.
            thumbnail = await asyncio.get_event_loop().run_in_executor(
                None, generate_media_thumbnail, tmp_path, media_type
            )
        if thumbnail:
            thumbnail_bucket_name = settings.minio_bucket_thumbnails
            thumbnail_object_name = (
                f"{room.id}/{capture_date.isoformat()}/thumb-{uuid.uuid4().hex}.jpg"
            )
            storage_service.upload_bytes(
                bucket_name=thumbnail_bucket_name,
                object_name=thumbnail_object_name,
                data=thumbnail,
                content_type="image/jpeg",
            )

        metadata_json = {
            "uploaded_by_user_id": current_user.id,
            "uploaded_by_username": current_user.username,
        }
        if extra_metadata:
            metadata_json.update(extra_metadata)

        asset = FileAsset(
            room_id=room.id,
            media_type=media_type,
            capture_date=capture_date,
            original_name=file.filename or "upload",
            display_name=display_name,
            bucket_name=bucket_name,
            object_name=object_name,
            thumbnail_bucket_name=thumbnail_bucket_name,
            thumbnail_object_name=thumbnail_object_name,
            content_type=content_type,
            file_size=file_size,
            sha256_hash=sha256_hash,
            metadata_json=metadata_json,
            ai_description_status="generating" if site_photo else None,
        )
        db.add(asset)
        apply_capture_link(db, asset, capture_link)
        db.commit()
        db.refresh(asset)

        if site_photo:
            background_tasks.add_task(generate_and_cache_ai_description, asset.id)
            if thumbnail_object_name:   # raw holds the image bytes read for the thumbnail
                from app.api.safety import start_check_for_upload
                start_check_for_upload(db, asset, raw, current_user)

        _log_upload_activity(
            db, room=room, asset=asset, current_user=current_user, source=activity_source
        )

        return _upload_response(asset, room)
    except HTTPException:
        raise
    except Exception:
        raise
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


async def _upload_pointcloud(
    *,
    file: UploadFile,
    room: Room,
    capture_date: date,
    object_name: str,
    bucket_name: str,
    content_type: str,
    extension: str,
    current_user: User,
    db: Session,
    extra_metadata: dict | None = None,
    activity_source: str | None = None,
    capture_link: CaptureLink | None = None,
) -> UploadResponse:
    """Stream a LAZ/point-cloud file to a temp file, upload to MinIO, then
    submit conversion to the process pool."""

    tmp_fd, tmp_path = tempfile.mkstemp(suffix=extension)
    try:
        file_size = 0
        hasher = hashlib.sha256()
        with os.fdopen(tmp_fd, "wb") as tmp_file:
            while True:
                chunk = await file.read(_POINTCLOUD_CHUNK)
                if not chunk:
                    break
                file_size += len(chunk)
                if file_size > settings.max_upload_size_bytes:
                    raise HTTPException(status_code=413, detail="File too large")
                hasher.update(chunk)
                tmp_file.write(chunk)

        sha256_hash = hasher.hexdigest()
        _check_duplicate(db, room.id, capture_date, sha256_hash)

        storage_service.upload_file_path(
            bucket_name=bucket_name,
            object_name=object_name,
            file_path=tmp_path,
            content_type=content_type,
        )
    except HTTPException:
        os.unlink(tmp_path)
        raise
    except Exception:
        os.unlink(tmp_path)
        raise

    metadata_json = {
        "uploaded_by_user_id": current_user.id,
        "uploaded_by_username": current_user.username,
        "conversion_status": "pending",
    }
    if extra_metadata:
        metadata_json.update(extra_metadata)

    asset = FileAsset(
        room_id=room.id,
        media_type="pointcloud",
        capture_date=capture_date,
        original_name=file.filename or "upload",
        display_name=os.path.basename(object_name),
        bucket_name=bucket_name,
        object_name=object_name,
        content_type=content_type,
        file_size=file_size,
        sha256_hash=sha256_hash,
        metadata_json=metadata_json,
    )
    db.add(asset)
    apply_capture_link(db, asset, capture_link)
    db.commit()
    db.refresh(asset)

    # Submit to the process pool, runs in a separate process, does not block
    # the web server. Temp file is cleaned up by convert_pointcloud_background.
    submit_conversion(asset.id, tmp_path)

    _log_upload_activity(
        db, room=room, asset=asset, current_user=current_user, source=activity_source
    )

    return _upload_response(asset, room)


def _from_camera(capture_link: CaptureLink | None) -> bool:
    """True for human uploads and for robot photos from the 360 camera (or with no payload
    details, as older agents send them)."""
    if capture_link is None or not capture_link.payload:
        return True
    return capture_link.payload.get("id") in (None, "camera") or capture_link.payload.get("kind") == "camera_360"


def _upload_response(asset: FileAsset, room: Room) -> UploadResponse:
    payload = asset.payload_json if isinstance(asset.payload_json, dict) else {}
    return UploadResponse(
        id=asset.id,
        room=room.slug,
        media_type=asset.media_type,
        file_name=asset.display_name,
        capture_date=asset.capture_date,
        capture_id=asset.capture_id,
        requested_media_type=payload.get("requested_media_type"),
        notes=list(payload.get("capture_link_notes") or []),
    )
