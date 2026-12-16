import json
import os
import unittest
from unittest import mock

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api import safety as safety_api
from app.api.deps import get_current_user
from app.database import Base, get_db
from app.main import app
from app.models import Annotation, FileAsset, Project, ProjectMember, Room, User
from app.services import safety_check as sc


def answer(people=(), hazards=(), reason="stop"):
    return json.dumps({"people": list(people), "hazards": list(hazards)}), reason


def person(box, hat="yes", vest="yes"):
    return {"bbox_2d": list(box), "hard_hat": hat, "vest": vest}


class FakeModel:
    """Answers per view label; second looks get `look`. Records calls."""

    def __init__(self, per_view, look=None):
        self.per_view = per_view
        self.look = look
        self.calls = []

    def __call__(self, img, prompt, schema):
        if prompt == sc.LOOK_PROMPT:
            self.calls.append("look")
            return (json.dumps(self.look), "stop") if self.look is not None else ("", "stop")
        label = sc.LAYOUT[sum(1 for c in self.calls if c != "look")][0]
        self.calls.append(label)
        return self.per_view.get(label, answer())


class ValidationTests(unittest.TestCase):
    def test_cut_off_answer_counts_as_not_checked(self):
        ans, problems = sc.validate_view_answer('{"people": [', "length")
        self.assertIsNone(ans)
        self.assertIn("cut off", problems[0])

    def test_broken_json_counts_as_not_checked(self):
        self.assertIsNone(sc.validate_view_answer("nope", "stop")[0])

    def test_bad_box_is_flagged_not_used(self):
        ans, problems = sc.validate_view_answer(*answer([person((999, 527, 1014, 545))]))
        self.assertFalse(ans["people"][0]["_valid"])
        self.assertTrue(problems)

    def test_rules_decide_what_counts(self):
        r = sc.Rules()
        self.assertEqual(sc.person_status("no", "yes", r), "suspected")
        self.assertEqual(sc.person_status("yes", "unclear", r), "uncertain")
        self.assertEqual(sc.person_status("yes", "yes", r), "compliant")
        self.assertEqual(sc.person_status("yes", "no", sc.Rules(vest=False)), "compliant")


class BoxOrderTests(unittest.TestCase):
    def test_gemma_family_uses_yx_order(self):
        self.assertEqual(sc.box_order_for("gemma4:26b"), "yxyx")
        self.assertEqual(sc.box_order_for("qwen3-vl:8b"), "xyxy")
        self.assertEqual(sc.box_order_for("gemma4:26b", "xyxy"), "xyxy")  # explicit setting wins

    def test_swap_to_xyxy(self):
        text, _ = answer([person((100, 200, 300, 400))],
                         [{"bbox_2d": [10, 20, 30, 40], "type": "other", "description": "x"}])
        ans = json.loads(sc.to_xyxy(text))
        self.assertEqual(ans["people"][0]["bbox_2d"], [200, 100, 400, 300])
        self.assertEqual(ans["hazards"][0]["bbox_2d"], [20, 10, 40, 30])
        self.assertEqual(sc.to_xyxy("not json"), "not json")

    def test_ollama_ask_swaps_view_answers_only(self):
        class Resp:
            def __init__(self, content):
                self.content = content

            def raise_for_status(self):
                pass

            def json(self):
                return {"message": {"content": self.content}, "done_reason": "stop"}

        settings = sc.get_settings()
        img = __import__("PIL.Image", fromlist=["Image"]).new("RGB", (8, 8))
        view_text = answer([person((100, 200, 300, 400))])[0]
        with mock.patch.object(settings, "safety_check_model", "gemma4:26b"), \
                mock.patch.object(settings, "safety_check_box_order", "auto"), \
                mock.patch.object(sc.httpx, "post", return_value=Resp(view_text)):
            text, _ = sc.ollama_ask(img, sc.VIEW_PROMPT, sc.VIEW_SCHEMA)
            self.assertEqual(json.loads(text)["people"][0]["bbox_2d"], [200, 100, 400, 300])
        look = json.dumps({"is_person": "yes", "head_visible": "yes", "hard_hat": "no", "vest": "yes"})
        with mock.patch.object(settings, "safety_check_model", "gemma4:26b"), \
                mock.patch.object(sc.httpx, "post", return_value=Resp(look)):
            self.assertEqual(sc.ollama_ask(img, sc.LOOK_PROMPT, sc.LOOK_SCHEMA)[0], look)


class SecondLookTests(unittest.TestCase):
    def finding(self):
        return sc.Finding(kind="person", status="suspected", lon=0, lat=0, size_deg=10, outline=[], view="v",
                          hard_hat="no", vest="yes")

    def test_agreeing_second_look_confirms(self):
        f = self.finding()
        sc.apply_second_look(f, {"is_person": "yes", "head_visible": "yes", "hard_hat": "no", "vest": "yes"}, sc.Rules())
        self.assertEqual(f.status, "suspected")

    def test_second_look_never_clears(self):
        f = self.finding()
        sc.apply_second_look(f, {"is_person": "yes", "head_visible": "yes", "hard_hat": "yes", "vest": "yes"}, sc.Rules())
        self.assertEqual(f.status, "uncertain")
        self.assertEqual(f.hard_hat, "no")  # keeps the first look's call for the reviewer

    def test_not_a_person_is_kept_as_dismissed_by_ai(self):
        f = self.finding()
        sc.apply_second_look(f, {"is_person": "no", "head_visible": "no", "hard_hat": "no", "vest": "no"}, sc.Rules())
        self.assertEqual(f.status, "dismissed_by_ai")

    def test_no_answer_or_hidden_head_is_uncertain(self):
        for ans in (None, {"is_person": "yes", "head_visible": "no", "hard_hat": "no", "vest": "no"}):
            f = self.finding()
            sc.apply_second_look(f, ans, sc.Rules())
            self.assertEqual(f.status, "uncertain")


class PipelineTests(unittest.TestCase):
    pano = np.full((180, 360, 3), 128, dtype=np.uint8)

    def setUp(self):
        patcher = mock.patch.object(sc, "VIEW_SIZE", 200)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_full_run(self):
        model = FakeModel({
            "up": ("[{" * 50, "length"),                                     # looping view
            "lower 36°": answer([person((400, 300, 520, 700), hat="no")],
                                [{"bbox_2d": [100, 800, 200, 900], "type": "tool on floor", "description": "drill"}]),
            "lower 108°": answer([person((400, 300, 520, 700))]),
            "down": answer([person((450, 450, 550, 550), hat="no")]),        # camera operator below -60°
        }, look={"is_person": "yes", "head_visible": "yes", "hard_hat": "yes", "vest": "yes"})
        result = sc.run_check(self.pano, sc.Rules(), ask=model)
        self.assertEqual(result.views_unchecked, ["up"])
        people = [f for f in result.findings if f.kind == "person"]
        self.assertEqual(sorted(f.status for f in people), ["compliant", "uncertain"])
        self.assertEqual(result.second_looks, 1)
        self.assertFalse([f for f in result.findings if f.kind == "hazard"])  # hazards off by default
        flagged = next(f for f in people if f.status == "uncertain")
        self.assertIsNotNone(flagged.evidence_jpeg)
        self.assertAlmostEqual(flagged.lon, 36, delta=5)

    def test_hazards_when_enabled(self):
        model = FakeModel({"lower 36°": answer([], [{"bbox_2d": [100, 800, 200, 900], "type": "tool on floor",
                                                     "description": "drill"}])})
        result = sc.run_check(self.pano, sc.Rules(show_hazards=True), ask=model)
        self.assertEqual([f.hazard_type for f in result.findings], ["tool on floor"])

    def test_rejects_non_panorama(self):
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (400, 300)).save(buf, "JPEG")
        with self.assertRaises(ValueError):
            sc.load_panorama(buf.getvalue())


class MemoryStorage:
    def __init__(self):
        self.objects = {}

    def get_object_bytes(self, bucket, obj):
        return self.objects[(bucket, obj)]

    def upload_bytes(self, *, bucket_name, object_name, data, content_type):
        self.objects[(bucket_name, object_name)] = data

    def remove_object_best_effort(self, bucket, obj):
        self.objects.pop((bucket, obj), None)


class ApiTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        self.Session = sessionmaker(bind=engine, autoflush=False)
        with self.Session() as db:
            user = User(username="editor", password_hash="x")
            outsider = User(username="outsider", password_hash="x")
            project = Project(name="P", slug="p")
            db.add_all([user, outsider, project])
            db.flush()
            db.add(ProjectMember(project_id=project.id, user_id=user.id, role="editor"))
            room = Room(project_id=project.id, name="Room 6", slug="room06")
            db.add(room)
            db.flush()
            asset = FileAsset(room_id=room.id, media_type="image", capture_date=__import__("datetime").date(2024, 10, 14),
                              original_name="room06.jpg", display_name="room06-20241014-001.jpg",
                              bucket_name="img", object_name="room06.jpg")
            db.add(asset)
            db.commit()
            self.user_id, self.outsider_id, self.file_id, self.project_id = user.id, outsider.id, asset.id, project.id

        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new("RGB", (360, 180), (128, 128, 128)).save(buf, "JPEG")
        self.storage = MemoryStorage()
        self.storage.objects[("img", "room06.jpg")] = buf.getvalue()

        def db_override():
            with self.Session() as s:
                yield s

        self.current = self.user_id

        def user_override():
            with self.Session() as s:
                return s.get(User, self.current)

        app.dependency_overrides[get_db] = db_override
        app.dependency_overrides[get_current_user] = user_override
        self.addCleanup(app.dependency_overrides.clear)
        model = FakeModel({"lower 36°": answer([person((400, 300, 520, 700), hat="no")])},
                          look={"is_person": "yes", "head_visible": "yes", "hard_hat": "no", "vest": "yes"})

        for p in (mock.patch.object(safety_api, "storage_service", self.storage),
                  mock.patch.object(safety_api, "SessionLocal", self.Session),
                  mock.patch.object(safety_api, "_start_background", safety_api._run_in_background),
                  mock.patch.object(sc, "ollama_ask", model),
                  mock.patch.object(sc.run_check, "__defaults__", (model, None)),
                  mock.patch.object(sc, "VIEW_SIZE", 200),
                  mock.patch.object(safety_api.settings, "safety_check_pipeline", "vlm")):
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(app)

    def test_run_review_and_confirm_creates_safety_pin(self):
        r = self.client.post(f"/api/safety/files/{self.file_id}/checks")
        self.assertEqual(r.status_code, 202, r.text)
        latest = self.client.get(f"/api/safety/files/{self.file_id}/checks/latest").json()
        self.assertEqual(latest["status"], "done")
        self.assertEqual(latest["views_unchecked"], [])
        suspected = [f for f in latest["findings"] if f["ai_status"] == "suspected"]
        self.assertEqual(len(suspected), 1)
        finding = suspected[0]
        self.assertEqual(finding["review_status"], "open")
        self.assertEqual(self.client.get(finding["evidence_url"]).status_code, 200)

        r = self.client.patch(f"/api/safety/findings/{finding['id']}", json={"review_status": "confirmed"})
        self.assertEqual(r.status_code, 200, r.text)
        ann_id = r.json()["annotation_id"]
        with self.Session() as db:
            ann = db.get(Annotation, ann_id)
            self.assertEqual(ann.flag, "safety")
            self.assertIn("no hard hat", ann.data["text"])
            self.assertIsNotNone(ann.attachment_object_name)

        r = self.client.patch(f"/api/safety/findings/{finding['id']}", json={"review_status": "dismissed"})
        self.assertIsNone(r.json()["annotation_id"])
        with self.Session() as db:
            self.assertIsNone(db.get(Annotation, ann_id))

    # ------------------------------------------------------------ running the check again
    NO_HAT = {"is_person": "yes", "head_visible": "yes", "hard_hat": "no", "vest": "yes"}

    def run_with(self, people):
        """One more run on the same panorama with a fresh fake model (it counts its calls)."""
        model = FakeModel({"lower 36°": answer(people)}, look=self.NO_HAT)
        sc.run_check.__defaults__ = (model, None)
        r = self.client.post(f"/api/safety/files/{self.file_id}/checks")
        self.assertEqual(r.status_code, 202, r.text)
        latest = self.client.get(f"/api/safety/files/{self.file_id}/checks/latest").json()
        self.assertEqual(latest["status"], "done")
        return latest

    def first_flagged(self, check):
        return next(f for f in check["findings"] if f["ai_status"] in ("suspected", "uncertain"))

    def safety_pins(self):
        with self.Session() as db:
            return db.query(Annotation).filter(Annotation.flag == "safety").count()

    def test_run_again_keeps_confirmation_and_pin(self):
        first = self.first_flagged(self.run_with([person((400, 300, 520, 700), hat="no")]))
        ann_id = self.client.patch(f"/api/safety/findings/{first['id']}",
                                   json={"review_status": "confirmed", "note": "no helmet"}).json()["annotation_id"]

        # Same worker, box a little off as a re-run gives.
        again = self.first_flagged(self.run_with([person((410, 305, 528, 704), hat="no")]))
        self.assertNotEqual(again["id"], first["id"])
        self.assertEqual(again["review_status"], "confirmed")
        self.assertTrue(again["review_carried_over"])
        self.assertEqual(again["reviewed_by_username"], "editor")
        self.assertEqual(again["review_note"], "no helmet")
        self.assertEqual(again["annotation_id"], ann_id)
        self.assertEqual(self.safety_pins(), 1)

        # Confirming it again adds no second pin; un-confirming removes the one pin.
        self.client.patch(f"/api/safety/findings/{again['id']}", json={"review_status": "confirmed"})
        self.assertEqual(self.safety_pins(), 1)
        self.client.patch(f"/api/safety/findings/{again['id']}", json={"review_status": "open"})
        self.assertEqual(self.safety_pins(), 0)

    def test_run_again_keeps_dismissal(self):
        first = self.first_flagged(self.run_with([person((400, 300, 520, 700), hat="no")]))
        self.client.patch(f"/api/safety/findings/{first['id']}", json={"review_status": "dismissed"})
        again = self.first_flagged(self.run_with([person((405, 300, 525, 700), hat="no")]))
        self.assertEqual(again["review_status"], "dismissed")
        self.assertTrue(again["review_carried_over"])

    def test_neighbour_does_not_inherit_review(self):
        first = self.first_flagged(self.run_with([person((400, 300, 520, 700), hat="no")]))
        self.client.patch(f"/api/safety/findings/{first['id']}", json={"review_status": "dismissed"})
        # The dismissed worker is gone; someone else stands a body-width further on.
        again = self.run_with([person((560, 300, 680, 700), hat="no")])
        flagged = [f for f in again["findings"] if f["ai_status"] in ("suspected", "uncertain")]
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0]["review_status"], "open")
        self.assertFalse(flagged[0]["review_carried_over"])

    def test_confirmed_worker_missed_by_new_run_is_kept(self):
        first = self.first_flagged(self.run_with([person((400, 300, 520, 700), hat="no")]))
        ann_id = self.client.patch(f"/api/safety/findings/{first['id']}",
                                   json={"review_status": "confirmed"}).json()["annotation_id"]
        again = self.run_with([])
        self.assertEqual(len(again["findings"]), 1)
        kept = again["findings"][0]
        self.assertEqual((kept["ai_status"], kept["review_status"]), ("suspected", "confirmed"))
        self.assertIn("Not detected in this run", kept["reason"])
        self.assertEqual(kept["annotation_id"], ann_id)
        self.assertIsNotNone(kept["evidence_url"])
        self.assertEqual(self.safety_pins(), 1)

    def test_ai_cannot_clear_a_confirmed_worker_on_rerun(self):
        first = self.first_flagged(self.run_with([person((400, 300, 520, 700), hat="no")]))
        self.client.patch(f"/api/safety/findings/{first['id']}", json={"review_status": "confirmed"})
        again = self.run_with([person((400, 300, 520, 700))])  # now says hard hat yes, vest yes
        f = again["findings"][0]
        self.assertEqual((f["ai_status"], f["review_status"]), ("uncertain", "confirmed"))
        self.assertIn("compliant", f["reason"])
        self.assertIsNotNone(f["evidence_url"])  # the photo the reviewer saw, since compliant gets none

    def test_rules_and_access(self):
        r = self.client.put(f"/api/safety/files/{self.file_id}/rules",
                            json={"hard_hat": True, "vest": False, "show_hazards": True})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertFalse(self.client.get(f"/api/safety/projects/{self.project_id}/rules").json()["vest"])
        self.current = self.outsider_id
        self.assertEqual(self.client.post(f"/api/safety/files/{self.file_id}/checks").status_code, 403)


if __name__ == "__main__":
    unittest.main()
