"""AI PPE safety check on panoramas: run, read results, review findings, project rulebook.

The check itself lives in services/safety_check.py. A run takes about a minute (12 model
calls plus a few second looks), so it runs in a background thread and the browser polls.

Nothing the AI says is final: every suspected / uncertain person is reviewed by a person.
Confirming a finding creates a "safety" pin annotation on the panorama (with the evidence
crop attached), so it shows up in the static viewer and in reports like any other annotation.

Running the check again on the same panorama keeps the earlier reviews: each confirmed or
dismissed finding of the previous run is matched to the new run's detection at the same place
and its review (and pin) moves over, so nobody reviews the same worker twice and no second pin
is made. A confirmed finding the new run did not detect is kept as it was.
"""
from __future__ import annotations

import logging
import threading
import uuid
from datetime import datetime, timedelta
from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import Response as PlainResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.config import get_settings
from app.database import SessionLocal, get_db
from app.models import (
    Annotation,
    FileAsset,
    Project,
    ProjectMember,
    ProjectSafetyRules,
    RobotMission,
    Room,
    SafetyActivityExample,
    SafetyCheck,
    SafetyFinding,
    User,
)
from app.services import safety_check as engine
from app.services import safety_detect, safety_master
from app.services.activity import log_activity
from app.services.storage import storage_service

logger = logging.getLogger(__name__)
router = APIRouter()
settings = get_settings()

# A "running" check older than this is shown as failed (e.g. the backend restarted mid-run).
STALE_AFTER = timedelta(minutes=10)
_running_lock = threading.Lock()
# One check at a time uses the GPU (vision worker + Ollama); others wait their turn. A check
# that waits is "running" with 0 steps done; its clock starts when it really starts.
_run_slot = threading.Semaphore(1)


# --------------------------------------------------------------------------- schemas
MAX_ACTIVITIES = 12


class SafetyActivity(BaseModel):
    """A rulebook activity and the PPE it adds to the project's baseline (never removes)."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4()), max_length=36)
    name: str = Field(min_length=1, max_length=60)
    description: str = Field(default="", max_length=200)
    hard_hat: bool = False
    vest: bool = False

    @field_validator("name", "description")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()


class SafetyRules(BaseModel):
    hard_hat: bool = True
    vest: bool = True
    show_hazards: bool = False
    coloured_coveralls: Literal["ask", "yes", "no"] = "ask"
    activities: list[SafetyActivity] = Field(default_factory=list, max_length=MAX_ACTIVITIES)

    @field_validator("activities")
    @classmethod
    def _unique(cls, value: list[SafetyActivity]) -> list[SafetyActivity]:
        names = [a.name.lower() for a in value]
        if any(not n for n in names):
            raise ValueError("Every activity needs a name")
        if len(set(names)) != len(names):
            raise ValueError("Two activities have the same name")
        if len({a.id for a in value}) != len(value):
            raise ValueError("Two activities have the same id")
        if any(n in ("other", "unclear") for n in names):
            raise ValueError('"other" and "unclear" are kept for the AI\'s own answers')
        return value


class SafetyFindingResponse(BaseModel):
    id: str
    kind: str
    ai_status: str
    hard_hat: str | None
    vest: str | None
    hazard_type: str | None
    description: str | None
    reason: str | None
    lon: float
    lat: float
    size_deg: float
    outline: list[list[float]]
    evidence_url: str | None
    review_status: str | None
    review_note: str | None
    reviewed_by_username: str | None
    reviewed_at: datetime | None
    review_carried_over: bool = False
    review_reason: str | None = None
    annotation_id: str | None
    # the cloud master's opinion when this person was sent to it (services/safety_master.py)
    second_opinion: dict | None = None
    # what the AI says the person is doing (a rulebook activity), when the rulebook lists activities
    activity: str | None = None


class SafetyCheckResponse(BaseModel):
    id: str
    file_id: str
    status: str
    model: str
    rules: SafetyRules
    views_total: int
    views_done: int
    views_unchecked: list[str]
    error: str | None
    seconds: float | None
    started_at: datetime
    finished_at: datetime | None
    findings: list[SafetyFindingResponse]


ReviewReason = Literal["not_a_person", "wrong_hard_hat", "wrong_vest", "duplicate", "other"]


class FindingReviewRequest(BaseModel):
    review_status: Literal["open", "confirmed", "dismissed"]
    note: str | None = None
    # Why the AI was wrong about this person (optional; feeds the accuracy numbers).
    reason: ReviewReason | None = None


class MissedPersonRequest(BaseModel):
    lon: float
    lat: float
    note: str | None = None


class AccuracyRow(BaseModel):
    model: str
    checks: int
    people_found: int
    reviewed: int
    ai_right: int
    ai_wrong: int
    sent_to_person: int
    missed_reported: int
    wrong_reasons: dict[str, int]
    # Cloud second opinion (checks run with the master on). sent: people it judged; agreed / disagreed:
    # with a flag of the local judge; caught: people the local judge passed and the master flagged.
    # When they disagreed (disagreed + caught) and a person reviewed it: who turned out right.
    second_opinions: int = 0
    master_agreed: int = 0
    master_disagreed: int = 0
    master_caught: int = 0
    local_right: int = 0
    master_right: int = 0


# --------------------------------------------------------------------------- helpers
def _file_project(db: Session, file_id: str) -> tuple[FileAsset, Room]:
    asset = db.scalar(select(FileAsset).where(FileAsset.id == file_id))
    if asset is None:
        raise HTTPException(status_code=404, detail="File not found")
    room = db.scalar(select(Room).where(Room.id == asset.room_id))
    if room is None:
        raise HTTPException(status_code=404, detail="Room not found")
    return asset, room


def _require_member(db: Session, project_id: str, user: User, *, write: bool) -> None:
    if user.is_admin:
        return
    member = db.scalar(select(ProjectMember).where(
        ProjectMember.project_id == project_id, ProjectMember.user_id == user.id))
    if member is None:
        raise HTTPException(status_code=403, detail="Not a member of this project")
    if write and member.role not in ("owner", "editor"):
        raise HTTPException(status_code=403, detail="Only project owners and editors can do this")


def _rules_for(db: Session, project_id: str) -> SafetyRules:
    row = db.get(ProjectSafetyRules, project_id)
    return SafetyRules(**engine.Rules.from_json(row.rules_json if row else None).to_json())


def _is_stale(check: SafetyCheck) -> bool:
    return check.status == "running" and datetime.utcnow() - check.started_at > STALE_AFTER


def _finding_response(f: SafetyFinding) -> SafetyFindingResponse:
    return SafetyFindingResponse(
        id=f.id, kind=f.kind, ai_status=f.ai_status, hard_hat=f.hard_hat, vest=f.vest,
        hazard_type=f.hazard_type, description=f.description, reason=f.reason,
        lon=f.lon, lat=f.lat, size_deg=f.size_deg, outline=f.outline_json or [],
        evidence_url=f"/api/safety/findings/{f.id}/evidence" if f.evidence_object_name else None,
        review_status=f.review_status, review_note=f.review_note,
        reviewed_by_username=f.reviewed_by_username, reviewed_at=f.reviewed_at,
        review_carried_over=f.review_carried_from is not None, review_reason=f.review_reason,
        annotation_id=f.annotation_id, second_opinion=f.second_opinion_json, activity=f.activity,
    )


def _check_response(check: SafetyCheck) -> SafetyCheckResponse:
    status, error = check.status, check.error
    if _is_stale(check):
        status, error = "failed", "The check stopped before finishing (the server may have restarted)."
    return SafetyCheckResponse(
        id=check.id, file_id=check.file_id, status=status, model=check.model,
        rules=SafetyRules(**engine.Rules.from_json(check.rules_json).to_json()),
        views_total=check.views_total, views_done=check.views_done,
        views_unchecked=list(check.views_unchecked_json or []), error=error, seconds=check.seconds,
        started_at=check.started_at, finished_at=check.finished_at,
        findings=[_finding_response(f) for f in check.findings],
    )


# A review moves to a new detection only if it is clearly the same box: centres closer than
# 0.2 x the box height (a standing worker is about 3x taller than wide, so that is well under
# one body width) and heights within 1.5x. Stricter than the check's own duplicate merge
# (0.45, engine._merge) on purpose: a dismissal must never land on the worker next to it.
CARRY_MAX_OFFSET = 0.2
CARRY_MAX_SIZE_RATIO = 1.5


def _same_place(a: SafetyFinding, b: SafetyFinding) -> float | None:
    """Angular distance if a and b are the same detection, else None."""
    if a.kind != b.kind:
        return None
    small, big = sorted((a.size_deg, b.size_deg))
    if small <= 0 or big / small > CARRY_MAX_SIZE_RATIO:
        return None
    d = engine.angdist((a.lon, a.lat), (b.lon, b.lat))
    return d if d < CARRY_MAX_OFFSET * small else None


def _carry_over_reviews(db: Session, check: SafetyCheck, rows: list[SafetyFinding]) -> None:
    """Move the previous run's reviews of this panorama onto the new run's findings.

    Matches are one-to-one, closest first. A carried confirmation also moves its pin, so
    un-confirming the new finding removes it and confirming again does not add a second one.
    The AI can never clear a confirmed issue: if the new run calls that worker compliant (or
    not a person), the finding becomes "uncertain"; if it was not detected at all, the
    confirmed finding is copied into this run unchanged. Dismissed findings that were not
    detected again are dropped, since there is nothing left to dismiss.
    """
    prev = db.scalar(select(SafetyCheck).where(
        SafetyCheck.file_id == check.file_id, SafetyCheck.id != check.id, SafetyCheck.status == "done",
        SafetyCheck.started_at <= check.started_at).order_by(SafetyCheck.started_at.desc()).limit(1))
    if prev is None:
        return
    old = [f for f in prev.findings if f.review_status in ("confirmed", "dismissed")]
    pairs = sorted((d, i, j) for i, o in enumerate(old) for j, n in enumerate(rows)
                   if (d := _same_place(o, n)) is not None)
    used_old: set[int] = set()
    used_new: set[int] = set()
    for _, i, j in pairs:
        if i in used_old or j in used_new:
            continue
        used_old.add(i)
        used_new.add(j)
        o, n = old[i], rows[j]
        if o.review_status == "dismissed" and n.review_status is None:
            continue  # dismissed before and the AI no longer flags it: nothing to review
        if o.review_status == "confirmed" and n.ai_status in ("compliant", "dismissed_by_ai", "not_judgeable"):
            said = {"compliant": "compliant", "dismissed_by_ai": "not a person"}.get(n.ai_status, "not judgeable")
            n.reason = (f"This run's AI says {said}, but {o.reviewed_by_username or 'a person'} confirmed "
                        f"an issue here in an earlier run - a person must decide."
                        + (f" AI: {n.reason}" if n.reason else ""))
            n.ai_status = "uncertain"
        _copy_review(db, o, n)

    position = len(rows)
    for i, o in enumerate(old):
        if i in used_old or o.review_status != "confirmed":
            continue
        copy = SafetyFinding(
            check_id=check.id, file_id=o.file_id, position=position, kind=o.kind, ai_status=o.ai_status,
            hard_hat=o.hard_hat, vest=o.vest, hazard_type=o.hazard_type, description=o.description,
            reason=f"Not detected in this run; kept because {o.reviewed_by_username or 'a person'} confirmed it.",
            lon=o.lon, lat=o.lat, size_deg=o.size_deg, outline_json=o.outline_json, view_label=o.view_label,
            evidence_bucket_name=o.evidence_bucket_name, evidence_object_name=o.evidence_object_name,
        )
        copy.id = str(uuid.uuid4())
        _copy_review(db, o, copy)
        db.add(copy)
        position += 1


def _copy_review(db: Session, src: SafetyFinding, dst: SafetyFinding) -> None:
    dst.review_status = src.review_status
    dst.review_note = src.review_note
    dst.reviewed_by_username = src.reviewed_by_username
    dst.reviewed_at = src.reviewed_at
    dst.review_carried_from = src.id
    dst.review_reason = src.review_reason
    if dst.evidence_object_name is None and src.evidence_object_name:
        # Compliant detections get no crop; keep the photo the reviewer decided on.
        dst.evidence_bucket_name, dst.evidence_object_name = src.evidence_bucket_name, src.evidence_object_name
    if src.annotation_id is not None:
        # The pin moves with the review; it is dropped if someone deleted it in the meantime.
        if db.get(Annotation, src.annotation_id) is not None:
            dst.annotation_id = src.annotation_id
        src.annotation_id = None


def _run_in_background(check_id: str) -> None:
    """Runs one check in its own DB session; every outcome ends in status done or failed."""
    with _run_slot:
        _run_check_now(check_id)


def _run_check_now(check_id: str) -> None:
    with SessionLocal() as db:
        check = db.get(SafetyCheck, check_id)
        if check is None or check.status != "running":
            return
        check.started_at = datetime.utcnow()   # waiting for the GPU does not count towards "stale"
        db.commit()
        try:
            asset = db.get(FileAsset, check.file_id)
            raw = storage_service.get_object_bytes(asset.bucket_name, asset.object_name)
            pano = engine.load_panorama(raw)
            rules = engine.Rules.from_json(check.rules_json)

            def progress(done: int, total: int) -> None:
                check.views_done, check.views_total = done, total
                db.commit()

            if check.model.startswith(safety_detect.PIPELINE_PREFIX):
                master = None
                if MASTER_MARK in check.model:   # the label says so: a resumed check keeps its setup
                    master = safety_master.from_settings()
                    if master is None:
                        raise RuntimeError("this check uses the cloud second opinion, but it is switched off or "
                                           "PORTKEY_API_KEY is not set")
                result = safety_detect.run_check(pano, rules, progress=progress, master=master)
            else:
                result = engine.run_check(pano, rules, progress=progress)
            bucket = settings.minio_bucket_annotation_attachments
            rows: list[SafetyFinding] = []
            for i, f in enumerate(result.findings):
                row = SafetyFinding(
                    check_id=check.id, file_id=check.file_id, position=i, kind=f.kind, ai_status=f.status,
                    hard_hat=f.hard_hat, vest=f.vest, hazard_type=f.hazard_type, description=f.description,
                    reason=f.reason, lon=f.lon, lat=f.lat, size_deg=f.size_deg, outline_json=f.outline,
                    view_label=f.view,
                    # compliant / not judgeable people need no review (a reviewer may still mark them)
                    review_status=None if f.status in ("compliant", "not_judgeable") else "open",
                    second_opinion_json=f.second_opinion, activity=f.activity,
                )
                row.id = str(uuid.uuid4())
                if f.evidence_jpeg:
                    obj = f"safety/{check.id}/{row.id}.jpg"
                    storage_service.upload_bytes(bucket_name=bucket, object_name=obj,
                                                 data=f.evidence_jpeg, content_type="image/jpeg")
                    row.evidence_bucket_name, row.evidence_object_name = bucket, obj
                db.add(row)
                rows.append(row)
            _carry_over_reviews(db, check, rows)
            check.views_total = result.views_total
            check.views_done = result.views_total
            check.views_unchecked_json = result.views_unchecked
            check.seconds = round(result.seconds, 1)
            check.status = "done"
        except Exception as exc:
            logger.exception("safety check %s failed", check_id)
            db.rollback()
            check = db.get(SafetyCheck, check_id)
            check.status = "failed"
            check.error = str(exc)[:500]
        check.finished_at = datetime.utcnow()
        db.commit()


def _start_background(check_id: str) -> None:
    threading.Thread(target=_run_in_background, args=(check_id,), daemon=True,
                     name=f"safety-check-{check_id[:8]}").start()


# --------------------------------------------------------------------------- routes
@router.get("/projects/{project_id}/rules", response_model=SafetyRules)
def get_rules(project_id: str, db: Session = Depends(get_db),
              current_user: User = Depends(get_current_user)) -> SafetyRules:
    if db.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    _require_member(db, project_id, current_user, write=False)
    return _rules_for(db, project_id)


@router.put("/projects/{project_id}/rules", response_model=SafetyRules)
def put_rules(project_id: str, payload: SafetyRules, db: Session = Depends(get_db),
              current_user: User = Depends(get_current_user)) -> SafetyRules:
    if db.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    _require_member(db, project_id, current_user, write=True)
    row = db.get(ProjectSafetyRules, project_id)
    if row is None:
        row = ProjectSafetyRules(project_id=project_id, rules_json=payload.model_dump())
        db.add(row)
    else:
        row.rules_json = payload.model_dump()
    # example pictures of an activity that was taken out of the rulebook go with it
    kept = {act.id for act in payload.activities}
    gone = [e for e in db.scalars(select(SafetyActivityExample).where(SafetyActivityExample.project_id == project_id))
            if e.activity_id not in kept]
    for e in gone:
        db.delete(e)
    db.commit()
    for e in gone:
        storage_service.remove_object_best_effort(e.bucket_name, e.object_name)
    return payload


@router.get("/files/{file_id}/rules", response_model=SafetyRules)
def get_rules_for_file(file_id: str, db: Session = Depends(get_db),
                       current_user: User = Depends(get_current_user)) -> SafetyRules:
    _, room = _file_project(db, file_id)
    _require_member(db, room.project_id, current_user, write=False)
    return _rules_for(db, room.project_id)


@router.put("/files/{file_id}/rules", response_model=SafetyRules)
def put_rules_for_file(file_id: str, payload: SafetyRules, db: Session = Depends(get_db),
                       current_user: User = Depends(get_current_user)) -> SafetyRules:
    _, room = _file_project(db, file_id)
    return put_rules(room.project_id, payload, db, current_user)


# --------------------------------------------------------------------------- activity example pictures
MAX_EXAMPLES_PER_ACTIVITY = 4
MAX_EXAMPLE_BYTES = 15 * 1024 * 1024
EXAMPLE_SIDE = 1024   # px, longest side kept


class ActivityExample(BaseModel):
    id: str
    activity_id: str
    url: str
    uploaded_by_username: str | None
    created_at: datetime


def _example_response(e: SafetyActivityExample) -> ActivityExample:
    return ActivityExample(id=e.id, activity_id=e.activity_id, url=f"/api/safety/examples/{e.id}/image",
                           uploaded_by_username=e.uploaded_by_username, created_at=e.created_at)


@router.get("/projects/{project_id}/examples", response_model=list[ActivityExample])
def list_activity_examples(project_id: str, db: Session = Depends(get_db),
                           current_user: User = Depends(get_current_user)) -> list[ActivityExample]:
    if db.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    _require_member(db, project_id, current_user, write=False)
    rows = db.scalars(select(SafetyActivityExample).where(SafetyActivityExample.project_id == project_id)
                      .order_by(SafetyActivityExample.created_at))
    return [_example_response(e) for e in rows]


@router.post("/projects/{project_id}/activities/{activity_id}/examples", response_model=ActivityExample,
             status_code=201)
async def add_activity_example(project_id: str, activity_id: str, file: UploadFile = File(...),
                               db: Session = Depends(get_db),
                               current_user: User = Depends(get_current_user)) -> ActivityExample:
    """An example picture for one rulebook activity. Re-encoded as a plain JPEG (no camera metadata)."""
    if db.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    _require_member(db, project_id, current_user, write=True)
    if activity_id not in {a.id for a in _rules_for(db, project_id).activities}:
        raise HTTPException(status_code=404, detail="Save the activities first, then add the picture")
    count = len(db.scalars(select(SafetyActivityExample.id).where(
        SafetyActivityExample.project_id == project_id, SafetyActivityExample.activity_id == activity_id)).all())
    if count >= MAX_EXAMPLES_PER_ACTIVITY:
        raise HTTPException(status_code=422, detail=f"At most {MAX_EXAMPLES_PER_ACTIVITY} pictures per activity")
    raw = await file.read(MAX_EXAMPLE_BYTES + 1)
    if len(raw) > MAX_EXAMPLE_BYTES:
        raise HTTPException(status_code=413, detail="The picture is too large (15 MB at most)")
    import io
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=422, detail="That file is not a picture") from None
    img.thumbnail((EXAMPLE_SIDE, EXAMPLE_SIDE))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=88)
    row = SafetyActivityExample(project_id=project_id, activity_id=activity_id,
                                bucket_name=settings.minio_bucket_annotation_attachments, object_name="",
                                uploaded_by_username=current_user.username)
    row.id = str(uuid.uuid4())
    row.object_name = f"safety-rules/{project_id}/{activity_id}/{row.id}.jpg"
    storage_service.upload_bytes(bucket_name=row.bucket_name, object_name=row.object_name, data=buf.getvalue(),
                                 content_type="image/jpeg")
    db.add(row)
    db.commit()
    return _example_response(row)


@router.get("/files/{file_id}/examples", response_model=list[ActivityExample])
def list_activity_examples_for_file(file_id: str, db: Session = Depends(get_db),
                                    current_user: User = Depends(get_current_user)) -> list[ActivityExample]:
    """The same as by project, for the viewer's rules panel, which knows the panorama and not the project."""
    _, room = _file_project(db, file_id)
    return list_activity_examples(room.project_id, db, current_user)


@router.post("/files/{file_id}/activities/{activity_id}/examples", response_model=ActivityExample, status_code=201)
async def add_activity_example_for_file(file_id: str, activity_id: str, file: UploadFile = File(...),
                                        db: Session = Depends(get_db),
                                        current_user: User = Depends(get_current_user)) -> ActivityExample:
    _, room = _file_project(db, file_id)
    return await add_activity_example(room.project_id, activity_id, file, db, current_user)


@router.get("/examples/{example_id}/image", response_model=None)
def activity_example_image(example_id: str, db: Session = Depends(get_db)) -> PlainResponse:
    # Served like the evidence pictures (no bearer token) so an <img> tag can load it; the id is a UUID.
    e = db.get(SafetyActivityExample, example_id)
    if e is None:
        raise HTTPException(status_code=404, detail="Not found")
    try:
        data = storage_service.get_object_bytes(e.bucket_name, e.object_name)
    except Exception:
        raise HTTPException(status_code=404, detail="Picture not found in storage") from None
    return PlainResponse(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@router.delete("/examples/{example_id}", status_code=204)
def delete_activity_example(example_id: str, db: Session = Depends(get_db),
                            current_user: User = Depends(get_current_user)) -> PlainResponse:
    e = db.get(SafetyActivityExample, example_id)
    if e is None:
        raise HTTPException(status_code=404, detail="Not found")
    _require_member(db, e.project_id, current_user, write=True)
    bucket, obj = e.bucket_name, e.object_name
    db.delete(e)
    db.commit()
    storage_service.remove_object_best_effort(bucket, obj)
    return PlainResponse(status_code=204)


MASTER_MARK = ", checked by "


def _pipeline_label() -> str:
    """Stored on each check so results of different pipelines / models are never mixed up.
    With the cloud second opinion on, e.g. "detector-1 (person detector + keypoints, PPE judged by
    qwen3.8:27b, checked by gemini-3.8-flash)"."""
    if settings.safety_check_pipeline == "detector":
        judge = settings.safety_judge_model or settings.safety_check_model
        master = safety_master.from_settings()
        checked = f"{MASTER_MARK}{master.label}" if master is not None else ""
        return f"{safety_detect.PIPELINE_VERSION} (person detector + keypoints, PPE judged by {judge}{checked})"[:100]
    return settings.safety_check_model


# What a user sees when a part of the check isn't running; the log says which part.
CHECK_UNAVAILABLE = "The safety check is not available right now. Please tell your administrator."


@router.post("/files/{file_id}/checks", response_model=SafetyCheckResponse, status_code=202)
def start_check(file_id: str, db: Session = Depends(get_db),
                current_user: User = Depends(get_current_user)) -> SafetyCheckResponse:
    asset, room = _file_project(db, file_id)
    _require_member(db, room.project_id, current_user, write=True)
    if asset.media_type != "image":
        raise HTTPException(status_code=400, detail="The safety check runs on 360° panorama images only")
    if settings.safety_check_pipeline == "detector":
        try:
            safety_detect.VisionWorker().health()
        except Exception as exc:
            logger.warning("safety check not started: the vision worker at %s did not answer (%s)",
                           settings.vision_worker_url, exc)
            raise HTTPException(status_code=503, detail=CHECK_UNAVAILABLE) from None
        if settings.safety_master_enabled and not settings.portkey_api_key:
            logger.warning("safety check not started: SAFETY_MASTER_ENABLED is on but PORTKEY_API_KEY is not set")
            raise HTTPException(status_code=503, detail=CHECK_UNAVAILABLE)
    with _running_lock:
        running = db.scalar(select(SafetyCheck).where(
            SafetyCheck.file_id == file_id, SafetyCheck.status == "running"))
        if running is not None and not _is_stale(running):
            raise HTTPException(status_code=409, detail="A safety check is already running for this file")
        rules = _rules_for(db, room.project_id)
        check = SafetyCheck(file_id=file_id, status="running", model=_pipeline_label(),
                            rules_json=rules.model_dump(), views_total=len(engine.LAYOUT), views_done=0,
                            started_by_user_id=current_user.id)
        db.add(check)
        db.commit()
        db.refresh(check)
    log_activity(db, project_id=room.project_id, actor=current_user, action="safety_check.start",
                 target_type="file", target_id=asset.id,
                 metadata={"file_name": asset.display_name, "room_name": room.name})
    _start_background(check.id)
    db.refresh(check)
    return _check_response(check)


@router.get("/files/{file_id}/checks/latest", response_model=SafetyCheckResponse | None)
def latest_check(file_id: str, db: Session = Depends(get_db),
                 current_user: User = Depends(get_current_user)) -> SafetyCheckResponse | None:
    _, room = _file_project(db, file_id)
    _require_member(db, room.project_id, current_user, write=False)
    check = db.scalar(select(SafetyCheck).where(SafetyCheck.file_id == file_id)
                      .order_by(SafetyCheck.started_at.desc()).limit(1))
    return _check_response(check) if check else None


@router.get("/checks/{check_id}", response_model=SafetyCheckResponse)
def get_check(check_id: str, db: Session = Depends(get_db),
              current_user: User = Depends(get_current_user)) -> SafetyCheckResponse:
    check = db.get(SafetyCheck, check_id)
    if check is None:
        raise HTTPException(status_code=404, detail="Safety check not found")
    _, room = _file_project(db, check.file_id)
    _require_member(db, room.project_id, current_user, write=False)
    return _check_response(check)


@router.get("/findings/{finding_id}/evidence", response_model=None)
def finding_evidence(finding_id: str, db: Session = Depends(get_db)) -> PlainResponse:
    # Served like /api/files/{id}/content (no bearer token) so an <img> tag can load it;
    # the finding id is an unguessable UUID.
    f = db.get(SafetyFinding, finding_id)
    if f is None or not f.evidence_object_name:
        raise HTTPException(status_code=404, detail="Not found")
    try:
        data = storage_service.get_object_bytes(f.evidence_bucket_name, f.evidence_object_name)
    except Exception:
        raise HTTPException(status_code=404, detail="Evidence image not found in storage") from None
    return PlainResponse(content=data, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


def _finding_label(f: SafetyFinding) -> str:
    if f.kind == "hazard":
        return f"Hazard: {f.hazard_type or 'unspecified'}" + (f" - {f.description}" if f.description else "")
    missing = [name for name, v in (("hard hat", f.hard_hat), ("high-visibility vest", f.vest)) if v == "no"]
    return "PPE: " + (" and ".join(f"no {m}" for m in missing) if missing else "PPE unclear")


@router.patch("/findings/{finding_id}", response_model=SafetyFindingResponse)
def review_finding(finding_id: str, payload: FindingReviewRequest, db: Session = Depends(get_db),
                   current_user: User = Depends(get_current_user)) -> SafetyFindingResponse:
    f = db.get(SafetyFinding, finding_id)
    if f is None:
        raise HTTPException(status_code=404, detail="Finding not found")
    asset, room = _file_project(db, f.file_id)
    _require_member(db, room.project_id, current_user, write=True)

    note = (payload.note or "").strip() or None
    if payload.review_status == "confirmed" and f.annotation_id is None:
        # Confirmed findings become a safety pin on the panorama (x/y = fraction of the 2:1 image).
        text = _finding_label(f) + f" (AI safety check, confirmed by {current_user.username})"
        if note:
            text += f": {note}"
        ann = Annotation(file_id=f.file_id, annotation_type="pin", flag="safety",
                         data={"x": round(f.lon / 360 + 0.5, 5), "y": round(0.5 - f.lat / 180, 5), "text": text})
        db.add(ann)
        db.flush()
        if f.evidence_object_name:
            try:
                data = storage_service.get_object_bytes(f.evidence_bucket_name, f.evidence_object_name)
                obj = f"{f.file_id}/{ann.id}-safety-evidence.jpg"
                storage_service.upload_bytes(bucket_name=settings.minio_bucket_annotation_attachments,
                                             object_name=obj, data=data, content_type="image/jpeg")
                ann.attachment_bucket_name = settings.minio_bucket_annotation_attachments
                ann.attachment_object_name = obj
            except Exception:
                logger.warning("could not attach evidence to annotation %s", ann.id, exc_info=True)
        f.annotation_id = ann.id
    elif payload.review_status != "confirmed" and f.annotation_id is not None:
        # Un-confirming removes the pin this finding created.
        ann = db.get(Annotation, f.annotation_id)
        if ann is not None:
            if ann.attachment_object_name:
                storage_service.remove_object_best_effort(ann.attachment_bucket_name, ann.attachment_object_name)
            db.delete(ann)
        f.annotation_id = None

    f.review_status = payload.review_status
    f.review_note = note
    f.review_reason = None if payload.review_status == "open" else payload.reason
    f.reviewed_by_username = None if payload.review_status == "open" else current_user.username
    f.reviewed_at = None if payload.review_status == "open" else datetime.utcnow()
    db.commit()
    db.refresh(f)
    if payload.review_status != "open":
        log_activity(db, project_id=room.project_id, actor=current_user,
                     action=f"safety_finding.{payload.review_status}", target_type="safety_finding",
                     target_id=f.id, metadata={"file_id": asset.id, "file_name": asset.display_name,
                                               "room_name": room.name, "preview": _finding_label(f)})
    return _finding_response(f)


@router.post("/checks/{check_id}/missed", response_model=SafetyFindingResponse, status_code=201)
def report_missed(check_id: str, payload: MissedPersonRequest, db: Session = Depends(get_db),
                  current_user: User = Depends(get_current_user)) -> SafetyFindingResponse:
    """A reviewer marks a person the AI did not find (one click on the panorama, no box)."""
    check = db.get(SafetyCheck, check_id)
    if check is None:
        raise HTTPException(status_code=404, detail="Safety check not found")
    asset, room = _file_project(db, check.file_id)
    _require_member(db, room.project_id, current_user, write=True)
    if not (-180.0 <= payload.lon <= 180.0 and -90.0 <= payload.lat <= 90.0):
        raise HTTPException(status_code=400, detail="Click a person inside the panorama")
    position = max((f.position for f in check.findings), default=-1) + 1
    r = 2.0
    row = SafetyFinding(
        check_id=check.id, file_id=check.file_id, position=position, kind="person", ai_status="missed_by_ai",
        reason=f"Missed by the AI, marked by {current_user.username}", lon=payload.lon, lat=payload.lat,
        size_deg=2 * r, view_label="reviewer",
        outline_json=[[payload.lon - r, payload.lat + r], [payload.lon + r, payload.lat + r],
                      [payload.lon + r, payload.lat - r], [payload.lon - r, payload.lat - r]],
        review_status="dismissed", review_note=(payload.note or "").strip() or None,
        reviewed_by_username=current_user.username, reviewed_at=datetime.utcnow(), review_reason="missed",
    )
    row.id = str(uuid.uuid4())
    db.add(row)
    db.commit()
    db.refresh(row)
    log_activity(db, project_id=room.project_id, actor=current_user, action="safety_finding.missed",
                 target_type="safety_finding", target_id=row.id,
                 metadata={"file_id": asset.id, "file_name": asset.display_name, "room_name": room.name})
    return _finding_response(row)


@router.delete("/findings/{finding_id}/missed", status_code=204)
def delete_missed(finding_id: str, db: Session = Depends(get_db),
                  current_user: User = Depends(get_current_user)) -> PlainResponse:
    f = db.get(SafetyFinding, finding_id)
    if f is None or f.ai_status != "missed_by_ai":
        raise HTTPException(status_code=404, detail="Missed-person mark not found")
    _, room = _file_project(db, f.file_id)
    _require_member(db, room.project_id, current_user, write=True)
    db.delete(f)
    db.commit()
    return PlainResponse(status_code=204)


def accuracy_rows(checks: list[SafetyCheck]) -> list[AccuracyRow]:
    """How often the AI was right, from reviewers' verdicts only (no labelling).

    For a person the AI flagged (suspected), "confirmed" means it was right and "dismissed" wrong.
    For a person it called compliant, "dismissed" (no issue) means right and "confirmed" wrong.
    Uncertain people were handed to a person, so they count as neither. Reviews carried over from
    an earlier run are not counted again."""
    by_model: dict[str, AccuracyRow] = {}
    for c in checks:
        row = by_model.setdefault(c.model, AccuracyRow(model=c.model, checks=0, people_found=0, reviewed=0,
                                                       ai_right=0, ai_wrong=0, sent_to_person=0,
                                                       missed_reported=0, wrong_reasons={}))
        row.checks += 1
        for f in c.findings:
            if f.kind != "person":
                continue
            if f.ai_status == "missed_by_ai":
                row.missed_reported += 1
                continue
            row.people_found += 1
            if f.ai_status == "uncertain":
                row.sent_to_person += 1
            verdict = (f.second_opinion_json or {}).get("verdict")
            if verdict:
                row.second_opinions += 1
                row.master_agreed += verdict == "agrees" and f.ai_status == "suspected"
                row.master_disagreed += verdict == "disagrees"
                row.master_caught += verdict == "caught_miss"
            if f.review_status not in ("confirmed", "dismissed") or f.review_carried_from:
                continue
            if verdict == "disagrees":
                # the local judge flagged, the master did not: "confirmed" proves the local judge right
                row.local_right += f.review_status == "confirmed"
                row.master_right += f.review_status == "dismissed"
            elif verdict == "caught_miss":
                row.master_right += f.review_status == "confirmed"
                row.local_right += f.review_status == "dismissed"
            row.reviewed += 1
            if f.ai_status == "uncertain":
                continue  # the AI handed this one to a person: neither right nor wrong
            wrong = ((f.ai_status == "suspected" and f.review_status == "dismissed")
                     or (f.ai_status == "compliant" and f.review_status == "confirmed")
                     or f.review_reason in ("not_a_person", "wrong_hard_hat", "wrong_vest", "duplicate"))
            right = ((f.ai_status == "suspected" and f.review_status == "confirmed")
                     or (f.ai_status in ("compliant", "dismissed_by_ai") and f.review_status == "dismissed"))
            if wrong:
                row.ai_wrong += 1
                key = f.review_reason or "unspecified"
                row.wrong_reasons[key] = row.wrong_reasons.get(key, 0) + 1
            elif right:
                row.ai_right += 1
    return list(by_model.values())


@router.get("/projects/{project_id}/accuracy", response_model=list[AccuracyRow])
def project_accuracy(project_id: str, db: Session = Depends(get_db),
                     current_user: User = Depends(get_current_user)) -> list[AccuracyRow]:
    """Accuracy of each pipeline / model in this project, from reviews (latest check per panorama)."""
    if db.get(Project, project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    _require_member(db, project_id, current_user, write=False)
    checks = db.scalars(
        select(SafetyCheck).join(FileAsset, FileAsset.id == SafetyCheck.file_id)
        .join(Room, Room.id == FileAsset.room_id)
        .where(Room.project_id == project_id, SafetyCheck.status == "done")
        .order_by(SafetyCheck.started_at.desc())).all()
    latest: dict[tuple[str, str], SafetyCheck] = {}
    for c in checks:
        latest.setdefault((c.file_id, c.model), c)
    return accuracy_rows(list(latest.values()))


@router.get("/files/{file_id}/accuracy", response_model=list[AccuracyRow])
def file_project_accuracy(file_id: str, db: Session = Depends(get_db),
                          current_user: User = Depends(get_current_user)) -> list[AccuracyRow]:
    _, room = _file_project(db, file_id)
    return project_accuracy(room.project_id, db, current_user)


def resume_interrupted_checks() -> int:
    """At startup: checks that were running when the backend stopped are started again
    (the backend container restarts on its own, e.g. after an update)."""
    with SessionLocal() as db:
        ids = [c.id for c in db.scalars(select(SafetyCheck).where(SafetyCheck.status == "running")).all()]
        for check_id in ids:
            c = db.get(SafetyCheck, check_id)
            c.views_done, c.started_at, c.error = 0, datetime.utcnow(), None
        db.commit()
    for check_id in ids:
        _start_background(check_id)
    if ids:
        logger.info("safety check: resumed %d check(s) interrupted by a restart", len(ids))
    return len(ids)


def _mission_with_safety_check(db: Session, asset: FileAsset, room: Room) -> RobotMission | None:
    """The robot mission this upload came from, when that mission has the safety check switched on
    (robot_meta.safety_check, set on the trip or copied from its schedule). The robot puts the
    mission id in the upload's robot metadata; the switch is read from the server's own copy of
    the mission, and the mission must belong to the room's project. Anything else: None."""
    robot = (asset.metadata_json or {}).get("robot")
    mission_id = robot.get("mission_id") if isinstance(robot, dict) else None
    if not isinstance(mission_id, str) or not mission_id:
        return None
    mission = db.get(RobotMission, mission_id)
    if mission is None or mission.project_id != room.project_id:
        return None
    return mission if (mission.robot_meta_json or {}).get("safety_check") is True else None


def start_check_for_upload(db: Session, asset: FileAsset, raw: bytes, user: User) -> str | None:
    """Runs the check on a newly uploaded 360° panorama when SAFETY_CHECK_AUTO is on (every
    panorama) or when the robot mission it came from has the safety check switched on.
    Returns the check id, or None when nothing was started. Never raises: an upload must not fail
    because of the safety check."""
    if asset.media_type != "image":
        return None
    try:
        room = db.get(Room, asset.room_id)
        mission = _mission_with_safety_check(db, asset, room)
        if not settings.safety_check_auto and mission is None:
            return None
        from PIL import Image
        import io
        w, h = Image.open(io.BytesIO(raw)).size   # reads the header only
        if abs(w / h - 2.0) > 0.05:
            return None   # not an equirectangular panorama
        rules = _rules_for(db, room.project_id)
        check = SafetyCheck(file_id=asset.id, status="running", model=_pipeline_label(),
                            rules_json=rules.model_dump(), views_total=len(engine.LAYOUT), views_done=0,
                            started_by_user_id=user.id)
        db.add(check)
        db.commit()
        log_activity(db, project_id=room.project_id, actor=user, action="safety_check.start",
                     target_type="file", target_id=asset.id,
                     metadata={"file_name": asset.display_name, "room_name": room.name, "automatic": True,
                               "mission_id": mission.id if mission else None})
        _start_background(check.id)
        return check.id
    except Exception:
        logger.warning("safety check: could not start automatically for %s", asset.id, exc_info=True)
        return None
