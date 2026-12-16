"""Export reviewed safety-check people as a labelled image set (for training a PPE classifier later).

usage (from backend/, with the normal DB / MinIO environment):
    python scripts/safety_export.py OUT_DIR [--project SLUG]

Nobody labels anything: the labels are the reviewers' verdicts in the review panel.
For each reviewed person it writes the evidence picture (person-centred view, with the head
close-up inset when there was one) to OUT_DIR/images/<finding id>.jpg and one row to
OUT_DIR/labels.csv:

    finding_id, project, room, capture_date, model, ai_status, ai_hard_hat, ai_vest,
    review, review_reason, hard_hat, vest

hard_hat / vest are what the reviewer's verdict says is true ("yes" / "no" / "" when the verdict
says nothing about it), derived like this:
- confirmed issue on a person the AI flagged: the AI's "no" answers are true
- dismissed without reason / ✓ on a compliant person: the person has the PPE the rules required
- reason wrong_hard_hat / wrong_vest: the AI's answer for that item was wrong, so flip it
- reason not_a_person / duplicate: no PPE label, kept so the detector can learn from it
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sqlalchemy import select  # noqa: E402

from app.database import SessionLocal  # noqa: E402
from app.models import FileAsset, Project, Room, SafetyCheck, SafetyFinding  # noqa: E402
from app.services.storage import storage_service  # noqa: E402


def truth(f: SafetyFinding) -> tuple[str, str]:
    flip = {"yes": "no", "no": "yes"}
    hat, vest = f.hard_hat or "", f.vest or ""
    hat = hat if hat in ("yes", "no") else ""
    vest = vest if vest in ("yes", "no") else ""
    if f.review_reason in ("not_a_person", "duplicate"):
        return "", ""
    if f.review_reason == "wrong_hard_hat":
        return flip.get(hat, "yes" if f.review_status == "dismissed" else "no"), vest
    if f.review_reason == "wrong_vest":
        return hat, flip.get(vest, "yes" if f.review_status == "dismissed" else "no")
    if f.review_status == "dismissed":   # no issue: the person wears what the rules required
        return "yes", "yes"
    if f.review_status == "confirmed":   # the issue the AI named is real
        return hat, vest
    return "", ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--project", default="")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    n = 0
    with SessionLocal() as db, open(os.path.join(a.out, "labels.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["finding_id", "project", "room", "capture_date", "model", "ai_status", "ai_hard_hat", "ai_vest",
                    "review", "review_reason", "hard_hat", "vest"])
        q = (select(SafetyFinding, SafetyCheck, FileAsset, Room, Project)
             .join(SafetyCheck, SafetyCheck.id == SafetyFinding.check_id)
             .join(FileAsset, FileAsset.id == SafetyFinding.file_id)
             .join(Room, Room.id == FileAsset.room_id)
             .join(Project, Project.id == Room.project_id)
             .where(SafetyFinding.kind == "person", SafetyFinding.review_status.in_(("confirmed", "dismissed")),
                    SafetyFinding.review_carried_from.is_(None), SafetyFinding.evidence_object_name.is_not(None)))
        if a.project:
            q = q.where(Project.slug == a.project)
        for f, c, asset, room, proj in db.execute(q).all():
            try:
                data = storage_service.get_object_bytes(f.evidence_bucket_name, f.evidence_object_name)
            except Exception:
                continue
            with open(os.path.join(a.out, "images", f"{f.id}.jpg"), "wb") as img:
                img.write(data)
            hat, vest = truth(f)
            w.writerow([f.id, proj.slug, room.slug, asset.capture_date, c.model, f.ai_status, f.hard_hat, f.vest,
                        f.review_status, f.review_reason or "", hat, vest])
            n += 1
    print(f"exported {n} reviewed people to {a.out}")


if __name__ == "__main__":
    main()
