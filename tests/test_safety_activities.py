"""Activities in the safety rulebook (BPMN 11: "Define safety rules: activities, required PPE ... example
images" and "Identify the activity and check PPE against the rulebook").

The fixed rule: an activity can only ADD required PPE to the project's baseline, never remove it, and an
activity the AI can't tell falls back to the baseline. With no activities listed, the check never asks
what anyone is doing, so results are exactly as before."""
import io
import os
import unittest
from datetime import date
from unittest import mock

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api import safety as safety_api
from app.api.deps import get_current_user
from app.database import Base, get_db
from app.main import app
from app.models import FileAsset, Project, ProjectMember, Room, SafetyActivityExample, User
from app.services import safety_check as sc
from app.services import safety_detect as sd
from test_safety_detect import FakeWorker, MemoryStorage, judge_with, pano

AT_HEIGHT = {"id": "a1", "name": "Working at height", "description": "on a ladder or scaffold", "hard_hat": True,
             "vest": False}
TRAFFIC = {"id": "a2", "name": "Near traffic", "description": "", "hard_hat": False, "vest": True}


class RulesTests(unittest.TestCase):
    def test_round_trip_and_defaults(self):
        rules = sc.Rules.from_json({"hard_hat": False, "activities": [AT_HEIGHT, {"name": "  "}, "junk"]})
        self.assertEqual([a.name for a in rules.activities], ["Working at height"])
        self.assertEqual(sc.Rules.from_json(rules.to_json()), rules)
        self.assertEqual(sc.Rules.from_json(None).activities, [])
        self.assertEqual(sc.Rules.from_json({"hard_hat": True}).to_json()["activities"], [])

    def test_an_activity_only_adds(self):
        baseline = sc.Rules.from_json({"hard_hat": False, "vest": True, "activities": [AT_HEIGHT, TRAFFIC]})
        at_height = baseline.for_activity("working at height")
        self.assertEqual((at_height.hard_hat, at_height.vest), (True, True))
        # "Near traffic" asks for a vest only; the baseline's vest stays, nothing is dropped
        self.assertEqual((baseline.for_activity("Near traffic").hard_hat, baseline.for_activity("Near traffic").vest),
                         (False, True))
        strict = sc.Rules.from_json({"hard_hat": True, "vest": True, "activities": [TRAFFIC]})
        self.assertTrue(strict.for_activity("Near traffic").hard_hat, "an activity never removes a baseline rule")

    def test_unknown_or_unclear_activity_is_the_baseline(self):
        baseline = sc.Rules.from_json({"hard_hat": False, "activities": [AT_HEIGHT]})
        for name in (None, "other", "unclear", "dancing"):
            self.assertIs(baseline.for_activity(name), baseline)

    def test_prompt_lists_the_activities_and_keeps_other_and_unclear(self):
        prompt, schema = sd.activity_prompt(sc.Rules.from_json({"activities": [AT_HEIGHT, TRAFFIC]}))
        self.assertIn("Working at height (on a ladder or scaffold)", prompt)
        self.assertEqual(schema["properties"]["activity"]["enum"],
                         ["Working at height", "Near traffic", "other", "unclear"])

    def test_the_ppe_question_is_unchanged(self):
        # the hand-count numbers (40/41 found, 3/3 flagged) were measured with this exact question
        self.assertTrue(sd.JUDGE_PROMPT.startswith("This is one worker on a construction site"))
        self.assertNotIn("activit", sd.JUDGE_PROMPT)
        self.assertEqual(set(sd.JUDGE_SCHEMA["properties"]), {"head", "clothing"})


class PipelineTests(unittest.TestCase):
    def run_with(self, rules, head="turban", activity="Working at height"):
        j, hj, calls = judge_with(head=head, close_up=head)
        asked = []

        def activity_judge(img, r):
            asked.append(r)
            return activity

        res = sd.run_check(pano(), rules, judge=j, head_judge=hj, worker=FakeWorker(), activity_judge=activity_judge)
        return res.findings[0], asked

    def test_no_activities_means_no_question_and_same_result(self):
        f, asked = self.run_with(sc.Rules(hard_hat=False))
        self.assertEqual(asked, [])
        self.assertIsNone(f.activity)
        self.assertEqual(f.status, "compliant", "no hard hat is fine when the project doesn't require one")

    def test_activity_adds_the_hard_hat_rule(self):
        rules = sc.Rules.from_json({"hard_hat": False, "vest": True, "activities": [AT_HEIGHT]})
        f, asked = self.run_with(rules)
        self.assertEqual(len(asked), 1)
        self.assertEqual(f.activity, "Working at height")
        self.assertEqual(f.status, "suspected")
        self.assertIn("hard hat required for Working at height", f.reason)

    def test_other_activity_keeps_the_baseline(self):
        rules = sc.Rules.from_json({"hard_hat": False, "vest": True, "activities": [AT_HEIGHT]})
        f, _ = self.run_with(rules, activity="other")
        self.assertIsNone(f.activity)
        self.assertEqual(f.status, "compliant")

    def test_unclear_or_no_answer_never_clears_a_person(self):
        # the AI can't tell the activity (unclear, or no valid answer: both come back as None); the person
        # has no hard hat, which "Working at height" would need, so a person decides
        rules = sc.Rules.from_json({"hard_hat": False, "vest": True, "activities": [AT_HEIGHT, TRAFFIC]})
        f, _ = self.run_with(rules, activity=None)
        self.assertIsNone(f.activity)
        self.assertEqual(f.status, "uncertain")
        self.assertIn("could not tell what this person is doing", f.reason)
        self.assertIn("hard hat is required for Working at height", f.reason)

    def test_unclear_activity_is_fine_when_the_person_has_everything(self):
        rules = sc.Rules.from_json({"hard_hat": False, "vest": True, "activities": [AT_HEIGHT]})
        f, _ = self.run_with(rules, head="hard hat", activity=None)
        self.assertEqual(f.status, "compliant")

    def test_activity_never_clears_a_baseline_violation(self):
        rules = sc.Rules.from_json({"hard_hat": True, "vest": True, "activities": [TRAFFIC]})
        f, _ = self.run_with(rules, activity="Near traffic")
        self.assertEqual(f.status, "suspected")
        self.assertNotIn("required for", f.reason, "the hard hat was already required")

    def test_the_real_activity_judge_only_returns_rulebook_names(self):
        rules = sc.Rules.from_json({"activities": [AT_HEIGHT]})
        img = Image.new("RGB", (50, 50))
        for answer, expect in (({"activity": "working at height"}, "Working at height"),
                               ({"activity": "other"}, "other"), ({"activity": "unclear"}, None),
                               ({"activity": "flying"}, None), (None, None)):
            with mock.patch.object(sd, "_ollama_json", lambda *_a, answer=answer: answer):
                self.assertEqual(sd.ollama_activity_judge(img, rules), expect)


class RulebookApiTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        self.Session = sessionmaker(bind=engine, autoflush=False)
        with self.Session() as db:
            editor = User(username="editor", password_hash="x")
            viewer = User(username="viewer", password_hash="x")
            project = Project(name="P", slug="p")
            db.add_all([editor, viewer, project])
            db.flush()
            db.add_all([ProjectMember(project_id=project.id, user_id=editor.id, role="editor"),
                        ProjectMember(project_id=project.id, user_id=viewer.id, role="viewer")])
            room = Room(project_id=project.id, name="Room", slug="room")
            db.add(room)
            db.flush()
            asset = FileAsset(room_id=room.id, media_type="image", capture_date=date(2026, 12, 9),
                              original_name="p.jpg", display_name="p.jpg", bucket_name="img", object_name="p.jpg")
            db.add(asset)
            db.commit()
            self.ids = {"editor": editor.id, "viewer": viewer.id}
            self.project_id, self.file_id = project.id, asset.id
        self.who = "editor"
        self.storage = MemoryStorage()

        def db_override():
            with self.Session() as s:
                yield s

        def user_override():
            with self.Session() as s:
                return s.get(User, self.ids[self.who])

        app.dependency_overrides[get_db] = db_override
        app.dependency_overrides[get_current_user] = user_override
        self.addCleanup(app.dependency_overrides.clear)
        p = mock.patch.object(safety_api, "storage_service", self.storage)
        p.start()
        self.addCleanup(p.stop)
        self.client = TestClient(app)

    def put_rules(self, **rules):
        return self.client.put(f"/api/safety/projects/{self.project_id}/rules", json=rules)

    def picture(self, size=(1600, 900)):
        buf = io.BytesIO()
        Image.new("RGB", size, (10, 120, 200)).save(buf, "PNG")
        return {"file": ("ladder.png", buf.getvalue(), "image/png")}

    def test_activities_are_saved_and_validated(self):
        r = self.put_rules(hard_hat=False, activities=[AT_HEIGHT, TRAFFIC])
        self.assertEqual(r.status_code, 200, r.text)
        got = self.client.get(f"/api/safety/files/{self.file_id}/rules").json()
        self.assertEqual([a["name"] for a in got["activities"]], ["Working at height", "Near traffic"])
        self.assertEqual(self.put_rules(activities=[AT_HEIGHT, {**TRAFFIC, "name": "working at HEIGHT"}]).status_code, 422)
        self.assertEqual(self.put_rules(activities=[{"name": "Other"}]).status_code, 422)
        self.assertEqual(self.put_rules(activities=[{"name": ""}]).status_code, 422)
        self.assertEqual(self.put_rules(activities=[{"name": f"a{i}"} for i in range(13)]).status_code, 422)

    def test_example_pictures(self):
        self.put_rules(activities=[AT_HEIGHT])
        url = f"/api/safety/projects/{self.project_id}/activities/a1/examples"
        r = self.client.post(url, files=self.picture())
        self.assertEqual(r.status_code, 201, r.text)
        example = r.json()
        img = Image.open(io.BytesIO(self.client.get(example["url"]).content))
        self.assertEqual((img.format, max(img.size)), ("JPEG", 1024), "re-encoded and shrunk")
        listed = self.client.get(f"/api/safety/projects/{self.project_id}/examples").json()
        self.assertEqual([e["activity_id"] for e in listed], ["a1"])

        self.assertEqual(self.client.post(f"/api/safety/projects/{self.project_id}/activities/nope/examples",
                                          files=self.picture()).status_code, 404)
        self.assertEqual(self.client.post(url, files={"file": ("x.png", b"not a picture", "image/png")}).status_code,
                         422)
        for _ in range(3):
            self.client.post(url, files=self.picture((200, 200)))
        self.assertEqual(self.client.post(url, files=self.picture()).status_code, 422, "four per activity at most")

        self.who = "viewer"
        self.assertEqual(self.client.post(url, files=self.picture()).status_code, 403)
        self.assertEqual(self.client.delete(f"/api/safety/examples/{example['id']}").status_code, 403)
        self.who = "editor"
        self.assertEqual(self.client.delete(f"/api/safety/examples/{example['id']}").status_code, 204)
        self.assertEqual(self.client.get(example["url"]).status_code, 404)

    def test_example_pictures_through_the_panorama_routes(self):
        self.put_rules(activities=[AT_HEIGHT])
        r = self.client.post(f"/api/safety/files/{self.file_id}/activities/a1/examples", files=self.picture())
        self.assertEqual(r.status_code, 201, r.text)
        listed = self.client.get(f"/api/safety/files/{self.file_id}/examples").json()
        self.assertEqual([e["id"] for e in listed], [r.json()["id"]])
        self.who = "viewer"
        self.assertEqual(self.client.post(f"/api/safety/files/{self.file_id}/activities/a1/examples",
                                          files=self.picture()).status_code, 403)
        self.assertEqual(len(self.client.get(f"/api/safety/files/{self.file_id}/examples").json()), 1)

    def test_removing_an_activity_removes_its_pictures(self):
        self.put_rules(activities=[AT_HEIGHT, TRAFFIC])
        self.client.post(f"/api/safety/projects/{self.project_id}/activities/a1/examples", files=self.picture())
        self.client.post(f"/api/safety/projects/{self.project_id}/activities/a2/examples", files=self.picture())
        self.assertEqual(len(self.storage.objects), 2)
        self.put_rules(activities=[TRAFFIC])
        with self.Session() as db:
            self.assertEqual([e.activity_id for e in db.query(SafetyActivityExample).all()], ["a2"])
        self.assertEqual(len(self.storage.objects), 1)

    def test_a_check_copies_the_activities_and_stores_each_persons_activity(self):
        self.put_rules(hard_hat=False, activities=[AT_HEIGHT])
        buf = io.BytesIO()
        Image.new("RGB", (360, 180), (128, 128, 128)).save(buf, "JPEG")
        self.storage.objects[("img", "p.jpg")] = buf.getvalue()
        worker = FakeWorker()
        j, hj, _ = judge_with(head="turban", close_up="turban")
        patches = [mock.patch.object(safety_api, "SessionLocal", self.Session),
                   mock.patch.object(safety_api, "_start_background", safety_api._run_in_background),
                   mock.patch.object(safety_api.settings, "safety_check_pipeline", "detector"),
                   mock.patch.object(sd, "VisionWorker", lambda *a, **k: worker),
                   mock.patch.object(sd.run_check, "__defaults__", (j, hj, worker, None, None, None)),
                   mock.patch.object(sd.run_check, "__kwdefaults__",
                                     {**sd.run_check.__kwdefaults__, "activity_judge": lambda img, rules: "Working at height"})]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.assertEqual(self.client.post(f"/api/safety/files/{self.file_id}/checks").status_code, 202)
        c = self.client.get(f"/api/safety/files/{self.file_id}/checks/latest").json()
        self.assertEqual(c["status"], "done", c.get("error"))
        self.assertEqual(c["rules"]["activities"][0]["name"], "Working at height")
        person = [f for f in c["findings"] if f["kind"] == "person"][0]
        self.assertEqual(person["activity"], "Working at height")
        self.assertEqual(person["ai_status"], "suspected")


if __name__ == "__main__":
    unittest.main()
