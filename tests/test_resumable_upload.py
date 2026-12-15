"""Resumable robot uploads for big files (flexible payload data, part B).

The file is sent in pieces; the server says which pieces it has, so a dropped connection or a
restarted robot sends only the missing ones. Finishing stores the file exactly like POST /robot.
"""

import hashlib
import io
import os
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.api.upload import resumable  # noqa: E402
from app.models import FileAsset, ProjectMember, User  # noqa: E402
from tests.test_payload_data import _ApiCase  # noqa: E402

VIDEO = b"0123456789abcdefghij-mp4"  # 24 bytes: pieces of 10, 10 and 4 with CHUNK_SIZE 10


class _ResumableCase(_ApiCase):
    def setUp(self) -> None:
        super().setUp()
        self.staging = Path(tempfile.mkdtemp(prefix="resumable-test-"))
        self.stored: dict[str, bytes] = {}

        def keep(bucket_name, object_name, file_path, content_type):
            self.stored[object_name] = Path(file_path).read_bytes()

        self.storage.upload_file_path.side_effect = keep
        for p in (
            mock.patch.object(resumable, "RESUMABLE_UPLOAD_DIR", self.staging),
            mock.patch.object(resumable, "CHUNK_SIZE", 10),
            mock.patch.object(resumable, "SessionLocal", self.Session),
            # The background finishing step runs at once, so the test can read the outcome.
            mock.patch.object(resumable, "_in_background", lambda target, *args: target(*args)),
        ):
            p.start()
            self.patches.append(p)

    def tearDown(self) -> None:
        super().tearDown()
        shutil.rmtree(self.staging, ignore_errors=True)

    def init(self, size: int = len(VIDEO), **fields):
        data = {"project_slug": "site-a", "room_slug": "lobby", "media_type": "video",
                "capture_date": "2026-12-14", "filename": "walk.mp4", "file_size": str(size),
                "content_type": "video/mp4"}
        data.update(fields)
        return self.client.post("/api/upload/resumable/init", data=data)

    def send(self, upload_id: str, index: int, blob: bytes, sha: str | None = None):
        data = {"chunk_index": str(index)}
        if sha:
            data["chunk_sha256"] = sha
        return self.client.post(f"/api/upload/resumable/{upload_id}/chunk", data=data,
                                files={"chunk": ("piece", io.BytesIO(blob))})

    def status(self, upload_id: str):
        return self.client.get(f"/api/upload/resumable/{upload_id}")

    def complete(self, upload_id: str):
        return self.client.post(f"/api/upload/resumable/{upload_id}/complete")


class ResumableUploadTests(_ResumableCase):
    def test_pieces_in_any_order_make_the_same_file_as_a_one_piece_upload(self) -> None:
        capture_id = self.open_capture().json()["id"]
        init = self.init(capture_id=capture_id, payload='{"id": "camera", "kind": "camera_360"}')
        self.assertEqual(init.status_code, 200, init.text)
        upload_id = init.json()["upload_id"]
        self.assertEqual(init.json()["total_chunks"], 3)
        self.assertEqual(self.send(upload_id, 2, VIDEO[20:]).status_code, 200)
        self.assertEqual(self.send(upload_id, 0, VIDEO[:10], hashlib.sha256(VIDEO[:10]).hexdigest()).status_code, 200)
        self.assertEqual(self.status(upload_id).json()["received"], [0, 2])
        self.send(upload_id, 1, VIDEO[10:20])
        done = self.complete(upload_id)
        self.assertEqual(done.status_code, 202, done.text)
        status = self.status(upload_id).json()
        self.assertEqual(status["status"], "done", status)
        result = status["result"]
        self.assertEqual(result["media_type"], "video")
        self.assertEqual(result["capture_id"], capture_id)
        self.assertEqual(list(self.stored.values()), [VIDEO])
        with self.fresh() as db:
            asset = db.get(FileAsset, result["id"])
            self.assertEqual(asset.file_size, len(VIDEO))
            self.assertEqual(asset.sha256_hash, hashlib.sha256(VIDEO).hexdigest())
            self.assertEqual(asset.payload_json["kind"], "camera_360")
        # The pieces are gone once stored; only the outcome is kept for the robot to read.
        self.assertEqual(list((self.staging / upload_id).glob("*.part")), [])

    def test_a_dropped_piece_is_not_counted_and_can_be_sent_again(self) -> None:
        upload_id = self.init().json()["upload_id"]
        half = self.send(upload_id, 0, VIDEO[:6])
        self.assertEqual(half.status_code, 400)
        self.assertIn("should be 10 bytes, got 6", half.json()["detail"])
        damaged = self.send(upload_id, 1, VIDEO[10:20], sha="0" * 64)
        self.assertEqual(damaged.status_code, 400)
        self.assertIn("damaged", damaged.json()["detail"])
        self.assertEqual(self.status(upload_id).json()["received"], [])
        self.assertEqual(self.status(upload_id).json()["received_bytes"], 0)
        missing = self.complete(upload_id)
        self.assertEqual(missing.status_code, 400)
        self.assertEqual(missing.json()["detail"], "Missing chunks: 0, 1, 2")
        for i, blob in enumerate((VIDEO[:10], VIDEO[10:20], VIDEO[20:])):
            self.send(upload_id, i, blob)
        self.complete(upload_id)
        self.assertEqual(self.status(upload_id).json()["status"], "done")

    def test_finishing_twice_is_harmless(self) -> None:
        upload_id = self.init(size=10).json()["upload_id"]
        self.send(upload_id, 0, VIDEO[:10])
        self.complete(upload_id)
        again = self.complete(upload_id)
        self.assertEqual(again.status_code, 202)
        self.assertEqual(again.json()["status"], "done")
        self.assertEqual(len(self.stored), 1)
        late = self.send(upload_id, 0, VIDEO[:10])
        self.assertEqual(late.status_code, 409)

    def test_a_duplicate_is_reported_like_the_one_piece_upload(self) -> None:
        self.robot_upload("walk.mp4", VIDEO[:10], "video")
        upload_id = self.init(size=10).json()["upload_id"]
        self.send(upload_id, 0, VIDEO[:10])
        self.complete(upload_id)
        status = self.status(upload_id).json()
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["error_status"], 409)
        self.assertIn("already been uploaded", status["error"])

    def test_checks_happen_before_any_piece_is_sent(self) -> None:
        self.assertEqual(self.init(room_slug="nowhere").status_code, 404)
        self.assertEqual(self.init(size=0).status_code, 400)
        self.assertEqual(self.init(robot_meta="{not json").status_code, 400)
        self.assertEqual(list(self.staging.iterdir()), [])
        self.as_user(self.editor)  # a person, not a robot account
        self.assertEqual(self.init().status_code, 403)

    def test_another_robot_cannot_see_or_continue_it(self) -> None:
        upload_id = self.init().json()["upload_id"]
        with self.fresh() as db:
            other = User(username="robot-2", password_hash="x", is_robot=True)
            db.add(other)
            db.flush()
            db.add(ProjectMember(project_id=self.project.id, user_id=other.id, role="editor"))
            db.commit()
            db.refresh(other)
        self.as_user(other)
        self.assertEqual(self.status(upload_id).status_code, 404)
        self.assertEqual(self.send(upload_id, 0, VIDEO[:10]).status_code, 404)
        self.assertEqual(self.complete(upload_id).status_code, 404)
        self.assertEqual(self.status("../../etc").status_code, 404)

    def test_stale_uploads_are_cleaned_up(self) -> None:
        old_id = self.init().json()["upload_id"]
        new_id = self.init().json()["upload_id"]
        two_days_ago = time.time() - resumable.STALE_AFTER_SECONDS - 60
        for path in [self.staging / old_id, *(self.staging / old_id).iterdir()]:
            os.utime(path, (two_days_ago, two_days_ago))
        resumable.cleanup_stale_resumable_uploads()
        self.assertFalse((self.staging / old_id).exists())
        self.assertTrue((self.staging / new_id).exists())


if __name__ == "__main__":
    unittest.main()
