"""Resumable robot uploads for big files (360 video, long audio, large payload files).

Flexible payload data, part B. Today a robot sends a file in one request (``POST /robot``),
so a wifi drop near the end of a 2 GB video loses the whole upload. Here the robot:

1. ``POST /resumable/init``                    opens an upload with the same fields as
                                               ``/robot`` plus the file's name and size, and
                                               gets ``{upload_id, chunk_size}``.
2. ``POST /resumable/{upload_id}/chunk``       sends numbered pieces, in any order. A piece
                                               is kept only once it has fully arrived (and
                                               matches its sha256, when one is sent).
3. ``GET  /resumable/{upload_id}``             says which pieces the server has, so a robot
                                               that lost its connection, or restarted, sends
                                               only the missing ones.
4. ``POST /resumable/{upload_id}/complete``    joins the pieces in the background and stores
                                               the file exactly like ``POST /robot`` (shape
                                               check, thumbnail, capture link). The robot
                                               polls step 3 until ``status`` is ``done``
                                               (with the usual upload response) or ``failed``.

No new tables: the upload's state is a JSON file in a staging folder, removed when it is
finished or after two days without activity. Small files and point clouds are unchanged:
the robot only uses this for files above its threshold, and falls back to ``/robot`` when
a server doesn't have these routes.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
import threading
import time
import uuid
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.datastructures import Headers
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.api.deps import require_robot
from app.config import get_settings
from app.database import SessionLocal, get_db
from app.models import Project, Room, User

from .common import _require_can_upload, _safe_filename

logger = logging.getLogger(__name__)
router = APIRouter()
settings = get_settings()

RESUMABLE_UPLOAD_DIR = Path(tempfile.gettempdir()) / "a6_resumable_uploads"
CHUNK_SIZE = 8 * 1024 * 1024  # small enough that a dropped piece costs little on robot wifi
STALE_AFTER_SECONDS = 48 * 3600  # a robot may be out of range overnight
_COPY_BUFFER = 1024 * 1024


def _upload_dir(upload_id: str) -> Path:
    # upload ids are uuid4 hex; anything else can't name a staging folder.
    if len(upload_id) != 32 or any(c not in "0123456789abcdef" for c in upload_id):
        raise HTTPException(status_code=404, detail="Upload not found")
    return RESUMABLE_UPLOAD_DIR / upload_id


def _read_state(folder: Path) -> dict[str, Any]:
    try:
        return json.loads((folder / "state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(status_code=404, detail="Upload not found") from None


def _write_state(folder: Path, state: dict[str, Any]) -> None:
    tmp = folder / "state.json.tmp"
    tmp.write_text(json.dumps(state), encoding="utf-8")
    os.replace(tmp, folder / "state.json")


def _owned(upload_id: str, user: User) -> tuple[Path, dict[str, Any]]:
    folder = _upload_dir(upload_id)
    state = _read_state(folder)
    if state.get("owner_id") != user.id:
        raise HTTPException(status_code=404, detail="Upload not found")
    return folder, state


def _received(folder: Path) -> list[int]:
    return sorted(int(p.stem) for p in folder.glob("*.part") if p.stem.isdigit())


def _chunk_length(state: dict[str, Any], index: int) -> int:
    last = state["total_chunks"] - 1
    return state["chunk_size"] if index < last else state["file_size"] - state["chunk_size"] * last


def _status(upload_id: str, folder: Path, state: dict[str, Any]) -> dict[str, Any]:
    received = _received(folder)
    out = {
        "upload_id": upload_id,
        "status": state["status"],
        "file_size": state["file_size"],
        "chunk_size": state["chunk_size"],
        "total_chunks": state["total_chunks"],
        "received": received,
        "received_bytes": sum(_chunk_length(state, i) for i in received if i < state["total_chunks"]),
    }
    for key in ("result", "error", "error_status"):
        if key in state:
            out[key] = state[key]
    return out


@router.post("/resumable/init")
def init_resumable_upload(
    project_slug: str = Form(...),
    room_slug: str = Form(...),
    media_type: str = Form(...),
    capture_date: date = Form(...),
    filename: str = Form(...),
    file_size: int = Form(...),
    content_type: str | None = Form(None),
    robot_meta: str | None = Form(None),
    capture_id: str | None = Form(None),
    payload: str | None = Form(None),
    measurements: str | None = Form(None),
    current_user: User = Depends(require_robot),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    # The same checks /robot makes, up front, so a robot doesn't send 2 GB to be refused.
    project = db.scalar(select(Project).where(Project.slug == project_slug))
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found")
    room = db.scalar(select(Room).where(Room.project_id == project.id, Room.slug == room_slug))
    if room is None:
        raise HTTPException(status_code=404, detail="Room not found in project")
    _require_can_upload(current_user, room, db)
    if file_size <= 0:
        raise HTTPException(status_code=400, detail="Invalid file size")
    if file_size > settings.max_upload_size_bytes:
        raise HTTPException(status_code=413, detail="File too large")
    for name, raw in (("robot_meta", robot_meta), ("payload", payload), ("measurements", measurements)):
        if raw:
            try:
                json.loads(raw)
            except ValueError:
                raise HTTPException(status_code=400, detail=f"{name} must be valid JSON") from None

    upload_id = uuid.uuid4().hex
    folder = RESUMABLE_UPLOAD_DIR / upload_id
    folder.mkdir(parents=True, exist_ok=False)
    state = {
        "owner_id": current_user.id,
        "status": "receiving",
        "file_size": file_size,
        "chunk_size": CHUNK_SIZE,
        "total_chunks": math.ceil(file_size / CHUNK_SIZE),
        "fields": {
            "project_slug": project_slug, "room_slug": room_slug, "media_type": media_type,
            "capture_date": capture_date.isoformat(), "filename": _safe_filename(filename),
            "content_type": content_type, "robot_meta": robot_meta, "capture_id": capture_id,
            "payload": payload, "measurements": measurements,
        },
    }
    _write_state(folder, state)
    return {"upload_id": upload_id, "chunk_size": CHUNK_SIZE, "total_chunks": state["total_chunks"]}


@router.get("/resumable/{upload_id}")
def resumable_upload_status(upload_id: str, current_user: User = Depends(require_robot)) -> dict[str, Any]:
    folder, state = _owned(upload_id, current_user)
    return _status(upload_id, folder, state)


@router.post("/resumable/{upload_id}/chunk")
async def upload_resumable_chunk(
    upload_id: str,
    chunk_index: int = Form(...),
    chunk_sha256: str | None = Form(None),
    chunk: UploadFile = File(...),
    current_user: User = Depends(require_robot),
) -> dict[str, Any]:
    folder, state = _owned(upload_id, current_user)
    if state["status"] != "receiving":
        raise HTTPException(status_code=409, detail="This upload is already being finished")
    if not 0 <= chunk_index < state["total_chunks"]:
        raise HTTPException(status_code=400, detail="Invalid chunk index")
    expected = _chunk_length(state, chunk_index)
    tmp = folder / f"{chunk_index:08d}.part.tmp"
    hasher = hashlib.sha256()
    total = 0
    with open(tmp, "wb") as out:
        while True:
            buf = await chunk.read(_COPY_BUFFER)
            if not buf:
                break
            total += len(buf)
            if total > expected:
                break
            hasher.update(buf)
            out.write(buf)
    # A piece is kept only when it arrived whole: a dropped connection leaves nothing behind.
    if total != expected:
        tmp.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Chunk {chunk_index} should be {expected} bytes, got {total}")
    if chunk_sha256 and chunk_sha256.lower() != hasher.hexdigest():
        tmp.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Chunk {chunk_index} is damaged (sha256 mismatch)")
    os.replace(tmp, folder / f"{chunk_index:08d}.part")
    return {"ok": True, "chunk_index": chunk_index, "received": len(_received(folder))}


@router.post("/resumable/{upload_id}/complete", status_code=202)
def complete_resumable_upload(upload_id: str, current_user: User = Depends(require_robot)) -> dict[str, Any]:
    folder, state = _owned(upload_id, current_user)
    if state["status"] != "receiving":
        return _status(upload_id, folder, state)  # asked twice (a retry): say how it's going
    missing = [i for i in range(state["total_chunks"]) if not (folder / f"{i:08d}.part").exists()]
    if missing:
        shown = ", ".join(str(i) for i in missing[:10]) + (" …" if len(missing) > 10 else "")
        raise HTTPException(status_code=400, detail=f"Missing chunks: {shown}")
    state["status"] = "storing"
    _write_state(folder, state)
    # Joining and storing a large file outlasts proxy timeouts, so it runs in the background
    # (as large point clouds do) and the robot polls the status.
    _in_background(_finish, upload_id, current_user.id)
    return _status(upload_id, folder, state)


def _in_background(target, *args) -> None:
    threading.Thread(target=target, args=args, daemon=True).start()


def _finish(upload_id: str, user_id: str) -> None:
    folder = RESUMABLE_UPLOAD_DIR / upload_id
    state = _read_state(folder)
    fields = state["fields"]
    extension = os.path.splitext(fields["filename"])[1]
    fd, joined = tempfile.mkstemp(suffix=extension)
    db = SessionLocal()
    try:
        with os.fdopen(fd, "wb") as out:
            for i in range(state["total_chunks"]):
                with open(folder / f"{i:08d}.part", "rb") as part:
                    shutil.copyfileobj(part, out, _COPY_BUFFER)
        user = db.get(User, user_id)
        result = asyncio.run(_store(joined, fields, user, db))
        state.update(status="done", result=result)
    except HTTPException as exc:
        state.update(status="failed", error=str(exc.detail), error_status=exc.status_code)
    except Exception as exc:  # noqa: BLE001 - reported to the robot, logged here
        logger.exception("Resumable upload %s could not be stored", upload_id)
        state.update(status="failed", error=str(exc)[:600], error_status=500)
    finally:
        db.close()
        try:
            os.unlink(joined)
        except OSError:
            pass
    # The pieces are no longer needed either way; the state stays so the robot can read the outcome.
    for part in folder.glob("*.part"):
        part.unlink(missing_ok=True)
    _write_state(folder, state)


async def _store(path: str, fields: dict[str, Any], user: User, db: Session) -> dict[str, Any]:
    """Hand the joined file to the /robot upload, so it is stored exactly as a one-piece upload."""
    from .robot import upload_robot

    background = BackgroundTasks()
    with open(path, "rb") as fh:
        headers = Headers({"content-type": fields["content_type"]}) if fields.get("content_type") else None
        file = StarletteUploadFile(file=fh, filename=fields["filename"], headers=headers)
        response = await upload_robot(
            background_tasks=background,
            file=file,
            project_slug=fields["project_slug"],
            room_slug=fields["room_slug"],
            media_type=fields["media_type"],
            capture_date=date.fromisoformat(fields["capture_date"]),
            robot_meta=fields.get("robot_meta"),
            capture_id=fields.get("capture_id"),
            payload=fields.get("payload"),
            measurements=fields.get("measurements"),
            current_user=user,
            db=db,
        )
    await background()
    return response.model_dump(mode="json")


def cleanup_stale_resumable_uploads() -> None:
    """Drop uploads with no activity for two days (finished ones too: their outcome was read)."""
    if not RESUMABLE_UPLOAD_DIR.exists():
        return
    now = time.time()
    for folder in RESUMABLE_UPLOAD_DIR.iterdir():
        if not folder.is_dir():
            continue
        try:
            newest = max([folder.stat().st_mtime] + [p.stat().st_mtime for p in folder.iterdir()])
            if now - newest > STALE_AFTER_SECONDS:
                shutil.rmtree(folder, ignore_errors=True)
                logger.info("Removed stale resumable upload %s", folder.name)
        except OSError as exc:
            logger.warning("Could not check stale resumable upload %s: %s", folder, exc)
