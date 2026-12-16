"""Detector pipeline of the PPE safety check (services/safety_detect.py) and the review additions
(reasons, missed people, accuracy). The vision worker and the judging model are faked."""
import io
import unittest
from datetime import date
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api import safety as safety_api
from app.api.deps import get_current_user
from app.database import Base, get_db
from app.main import app
from app.models import FileAsset, Project, ProjectMember, Room, User
from app.services import safety_check as sc
from app.services import safety_detect as sd

HEAD_KPS = [[400, 200, 0.9]] * 5 + [[400, 260, 0.9]] * 2 + [[400, 330, 0.9]] * 4 + [[400, 420, 0.9]] * 2 \
    + [[400, 520, 0.9]] * 4
LEGS_KPS = [[400, 200, 0.1]] * 5 + [[400, 260, 0.1]] * 2 + [[400, 330, 0.2]] * 4 + [[400, 420, 0.9]] * 2 \
    + [[400, 520, 0.9]] * 4


class FakeWorker:
    """One person in overview view 4 (a lower view); in every person-centred view, a whole body in the middle."""

    url = "fake://worker"

    def __init__(self, kps=HEAD_KPS, overview_views=(4,), fail=False):
        self.kps, self.views, self.fail = kps, overview_views, fail
        self.calls = 0

    # like the real worker it "draws" the views itself, so the tests don't spend their time drawing 42 of them
    def open_panorama(self, p):
        return "pano"

    def detect_views(self, pano_id, views, threshold):
        return self.detect([Image.new("RGB", (v[0], v[0])) for v in views], threshold)

    def close_panorama(self, pano_id):
        pass

    def detect(self, images, threshold):
        self.calls += 1
        if self.fail:
            raise ConnectionError("worker down")
        if len(images) == len(sd.ZOOM_LAYOUT):   # the zoomed scan finds nobody extra
            return [[] for _ in images]
        if len(images) > 1:  # the 12 overview views
            s = images[0].width
            return [[{"box": [0.45 * s, 0.4 * s, 0.55 * s, 0.75 * s], "score": 0.9}] if i in self.views else []
                    for i in range(len(images))]
        s = images[0].width
        return [[{"box": [0.45 * s, 0.2 * s, 0.55 * s, 0.8 * s], "score": 0.92}]]

    def pose(self, image, boxes):
        return [self.kps for _ in boxes]

    def health(self):
        return {"status": "ok"}


def judge_with(head="hard hat", vest="yes", close_up="hard hat"):
    calls = {"judge": 0, "head": 0}

    def judge(img):
        calls["judge"] += 1
        return {"head": head, "vest": vest}

    def head_judge(img):
        calls["head"] += 1
        return {"head": close_up}

    return judge, head_judge, calls


def pano(value=128):
    return np.full((180, 360, 3), value, dtype=np.uint8)


class StatusTests(unittest.TestCase):
    rules = sc.Rules()

    def test_hard_hat_and_vest_is_compliant(self):
        self.assertEqual(sd._status_for("hard hat", "yes", True, True, self.rules)[0], "compliant")

    def test_turban_is_suspected_with_head_covering_named(self):
        st, hat, vest, reason = sd._status_for("turban", "yes", True, True, self.rules)
        self.assertEqual((st, hat), ("suspected", "no"))
        self.assertIn("turban", reason)

    def test_no_head_visible_never_asks_about_the_hat(self):
        st, hat, _, reason = sd._status_for("turban", "yes", False, True, self.rules)
        self.assertEqual(hat, "not visible")
        self.assertEqual(st, "not_judgeable")
        self.assertNotIn("suspected", st)

    def test_hat_not_required_by_rules(self):
        st, *_ = sd._status_for("turban", "yes", True, True, sc.Rules(hard_hat=False))
        self.assertEqual(st, "compliant")

    def test_unclear_vest_is_uncertain(self):
        self.assertEqual(sd._status_for("hard hat", "unclear", True, True, self.rules)[0], "uncertain")


class ExportLabelTests(unittest.TestCase):
    def finding(self, ai_status, hat, vest, review, reason=None):
        from app.models import SafetyFinding
        return SafetyFinding(ai_status=ai_status, hard_hat=hat, vest=vest, review_status=review, review_reason=reason)

    def test_labels_from_verdicts(self):
        import importlib.util
        import os
        spec = importlib.util.spec_from_file_location(
            "safety_export", os.path.join(os.path.dirname(__file__), "..", "scripts", "safety_export.py"))
        ex = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ex)
        self.assertEqual(ex.truth(self.finding("suspected", "no", "yes", "confirmed")), ("no", "yes"))
        self.assertEqual(ex.truth(self.finding("suspected", "no", "yes", "dismissed", "wrong_hard_hat")), ("yes", "yes"))
        self.assertEqual(ex.truth(self.finding("compliant", "yes", "yes", "dismissed")), ("yes", "yes"))
        self.assertEqual(ex.truth(self.finding("compliant", "yes", "yes", "confirmed", "wrong_vest")), ("yes", "no"))
        self.assertEqual(ex.truth(self.finding("compliant", "yes", "yes", "dismissed", "not_a_person")), ("", ""))


class GeometryTests(unittest.TestCase):
    def person(self, lon, lat, h, w, cut=False):
        p = sd.Person(lon=lon, lat=lat, height=h, width=w, score=0.9, view="v", cut=cut)
        p.outline = [[lon - w / 2, lat + h / 2], [lon + w / 2, lat + h / 2], [lon + w / 2, lat - h / 2],
                     [lon - w / 2, lat - h / 2]]
        return p

    def test_same_body_from_two_views(self):
        self.assertTrue(sd._same_body(self.person(10, -20, 20, 6), self.person(10.3, -20.2, 19, 6)))

    def test_cut_off_legs_belong_to_the_body(self):
        body = self.person(10, -20, 20, 6)
        legs = self.person(10, -26, 8, 5, cut=True)
        self.assertTrue(sd._same_body(body, legs))

    def test_person_behind_someone_is_not_merged(self):
        front = self.person(10, -20, 20, 6)
        behind = self.person(13, -18, 12, 4)  # inside the front box area, but off to the side
        self.assertFalse(sd._same_body(front, behind))
        self.assertFalse(sd._duplicate(front, behind))

    def test_shorter_copy_with_same_top_is_a_duplicate(self):
        whole = self.person(10, -20, 20, 6)
        upper = self.person(10, -15, 10, 6)   # same top edge (-10), same column
        self.assertTrue(sd._duplicate(whole, upper))


class EvidenceTests(unittest.TestCase):
    def test_person_is_picked_out(self):
        p = sd.Person(lon=0, lat=0, height=20, width=6, score=0.9, view="v")
        p.focus = Image.new("RGB", (800, 800), (200, 200, 200))
        p.box = [350, 200, 450, 700]
        img = Image.open(io.BytesIO(sd.evidence(p, "uncertain"))).convert("RGB")
        k = img.width / 800   # the evidence picture is stored shrunk (640 px)
        inside, outside = img.getpixel((int(400 * k), int(450 * k))), img.getpixel((int(100 * k), int(450 * k)))
        self.assertGreater(inside[0], outside[0] + 60, "everything outside the person is dimmed")
        r, g, b = img.getpixel((int(346.5 * k), int(450 * k)))   # on the coloured outline, left edge
        self.assertTrue(r > 200 and 120 < g < 200 and b < 80, f"amber outline for uncertain, got {(r, g, b)}")


class PipelineTests(unittest.TestCase):
    def run_with(self, worker, judge, head_judge, image=None):
        return sd.run_check(image if image is not None else pano(), sc.Rules(), judge=judge,
                            head_judge=head_judge, worker=worker)

    def test_compliant_person_found_once_with_evidence(self):
        j, hj, calls = judge_with()
        res = self.run_with(FakeWorker(overview_views=(4, 5)), j, hj)
        people = [f for f in res.findings if f.kind == "person"]
        self.assertEqual(len(people), 1 if len(people) == 1 else len(people))
        self.assertTrue(all(f.status == "compliant" for f in people))
        self.assertTrue(all(f.evidence_jpeg for f in people), "every person gets a picture")
        self.assertEqual(calls["head"], 0, "no close-up when the hat is fine")

    def test_no_hard_hat_confirmed_by_close_up_is_suspected(self):
        j, hj, calls = judge_with(head="turban", close_up="turban")
        res = self.run_with(FakeWorker(), j, hj)
        f = res.findings[0]
        self.assertEqual(f.status, "suspected")
        self.assertEqual(calls["head"], 1)
        self.assertIn("close-up", f.reason)

    def test_close_up_disagreeing_hands_it_to_a_person(self):
        j, hj, _ = judge_with(head="cap or beanie", close_up="hard hat")
        f = self.run_with(FakeWorker(), j, hj).findings[0]
        self.assertEqual(f.status, "uncertain")
        self.assertIn("a person must decide", f.reason)

    def test_too_dark_head_is_not_flagged(self):
        j, hj, _ = judge_with(head="hood", close_up="hood")
        f = self.run_with(FakeWorker(), j, hj, image=pano(15)).findings[0]
        self.assertEqual(f.status, "uncertain")
        self.assertIn("too dark", f.reason)

    def test_legs_only_never_get_a_hat_question(self):
        j, hj, calls = judge_with(head="turban", close_up="turban")
        f = self.run_with(FakeWorker(kps=LEGS_KPS), j, hj).findings[0]
        self.assertEqual(f.status, "not_judgeable")
        self.assertEqual(calls["judge"], 0)

    def test_coloured_coveralls_follow_the_project_rule(self):
        def judge(img):
            return {"head": "hard hat", "vest": "unclear", "clothing": "coloured coveralls with little reflective tape"}
        hj = judge_with()[1]
        expect = {"ask": "uncertain", "yes": "compliant", "no": "suspected"}
        for rule, status in expect.items():
            f = sd.run_check(pano(), sc.Rules(coloured_coveralls=rule), judge=judge, head_judge=hj,
                             worker=FakeWorker()).findings[0]
            self.assertEqual(f.status, status, rule)
        self.assertEqual(sc.Rules.from_json({"coloured_coveralls": "bogus"}).coloured_coveralls, "ask")

    def test_worker_down_fails_the_check(self):
        j, hj, _ = judge_with()
        with self.assertRaises(RuntimeError):
            self.run_with(FakeWorker(fail=True), j, hj)

    def test_no_answer_from_judge_is_uncertain(self):
        f = self.run_with(FakeWorker(), lambda img: None, lambda img: None).findings[0]
        self.assertEqual(f.status, "uncertain")


class ZoomWorker(FakeWorker):
    """Nobody in the overview; one person straight ahead in the zoomed scan, with the given close-up score."""

    def __init__(self, score=0.9, **kw):
        super().__init__(overview_views=(), **kw)
        self.score = score

    def detect(self, images, threshold):
        s = images[0].width
        if len(images) == len(sd.ZOOM_LAYOUT):
            at = next(i for i, (_, yaw, pitch) in enumerate(sd.ZOOM_LAYOUT) if (yaw, pitch) == (0.0, 0.0))
            return [[{"box": [0.4 * s, 0.2 * s, 0.6 * s, 0.8 * s], "score": 0.6}] if i == at else [] for i in range(len(images))]
        res = super().detect(images, threshold)
        return res if len(images) > 1 else [[{**d, "score": self.score} for d in r if self.score >= threshold] for r in res]


class FindPeopleTests(unittest.TestCase):
    """Finding people: the wider second and third look, the zoomed scan, and views drawn by the worker."""

    def test_not_confirmed_close_up_is_retried_wider(self):
        seen = []

        class Wide(FakeWorker):
            def detect(self, images, threshold):
                if len(images) > 1:
                    return super().detect(images, threshold)
                seen.append(images[0])
                s = images[0].width
                return [[]] if len(seen) == 1 else [[{"box": [0.45 * s, 0.35 * s, 0.55 * s, 0.65 * s], "score": 0.5}]]
        people = sd.find_people(pano(), Wide())
        self.assertEqual(len(people), 1)
        p = people[0]
        self.assertGreater(p.box[3] - p.box[1], 0.5 * sd.FOCUS_SIZE, "judged from a close picture, not the wide one")
        mid = ((p.box[0] + p.box[2]) / 2, (p.box[1] + p.box[3]) / 2)
        self.assertLess(max(abs(m - sd.FOCUS_SIZE / 2) for m in mid), 25, "and they are in the middle of it")

    def test_never_confirmed_is_dropped(self):
        class Never(FakeWorker):
            def detect(self, images, threshold):
                return super().detect(images, threshold) if len(images) > 1 else [[]]
        self.assertEqual(sd.find_people(pano(), Never()), [])

    def test_pixel_mapping_round_trip(self):
        for yaw, pitch, fov in ((0, 0, 50), (170, -40, 90), (-120, 60, 20)):
            lon, lat = sd._px_to_lonlat(300, 520, 800, fov, yaw, pitch)
            u, v = sd._lonlat_to_px(lon, lat, 800, fov, yaw, pitch)
            self.assertAlmostEqual(u, 300, places=3)
            self.assertAlmostEqual(v, 520, places=3)

    def test_zoomed_scan_adds_a_person(self):
        people = sd.find_people(pano(), ZoomWorker())
        self.assertEqual([p.zoom_only for p in people], [True])
        self.assertEqual(sd.find_people(pano(), ZoomWorker(), zoom=False), [])

    def test_zoomed_scan_does_not_repeat_a_known_person(self):
        first = sd.find_people(pano(), FakeWorker(), zoom=False)[0]
        zoom_view = [(lab, first.lon, first.lat) if i == 0 else v for i, v in enumerate(sd.ZOOM_LAYOUT) for lab in (v[0],)]

        class Both(FakeWorker):
            def detect(self, images, threshold):
                if len(images) != len(sd.ZOOM_LAYOUT):
                    return super().detect(images, threshold)
                s = images[0].width
                f = (s / 2) / np.tan(np.radians(sd.ZOOM_FOV) / 2)
                hh, hw = f * np.tan(np.radians(first.height / 2)), f * np.tan(np.radians(first.width / 2))
                return [[{"box": [s / 2 - hw, s / 2 - hh, s / 2 + hw, s / 2 + hh], "score": 0.99}]] + [[]] * (len(images) - 1)
        with mock.patch.object(sd, "ZOOM_LAYOUT", zoom_view):
            people = sd.find_people(pano(), Both())
        self.assertEqual([p.zoom_only for p in people], [False])
        self.assertIn(zoom_view[0][0], people[0].also_in)

    def test_worker_draws_the_views_and_a_dropped_panorama_is_sent_again(self):
        class Drawing(FakeWorker):
            opened, closed, forget = 0, [], True

            def open_panorama(self, p):
                self.opened += 1
                return f"id{self.opened}"

            def detect_views(self, pid, views, threshold):
                if len(views) == 1 and self.forget:
                    self.forget = False
                    return None
                return FakeWorker.detect(self, [Image.new("RGB", (v[0], v[0])) for v in views], threshold)

            def close_panorama(self, pid):
                self.closed.append(pid)

            def detect(self, images, threshold):
                raise AssertionError("pictures must not be sent when the worker draws the views")
        w = Drawing()
        w.closed = []
        self.assertEqual(len(sd.find_people(pano(), w)), 1)
        self.assertEqual((w.opened, w.closed), (2, ["id2"]))

    def test_older_worker_gets_the_views_as_pictures(self):
        class Old(FakeWorker):
            def open_panorama(self, p):
                return None

            def detect_views(self, *a):
                raise AssertionError("an older worker cannot do this")
        with mock.patch.object(sd, "VIEW_SIZE", 64):
            self.assertEqual(len(sd.find_people(pano(), Old())), 1)

    def check(self, worker, answer):
        asked = []
        j, hj, calls = judge_with(head="turban", close_up="turban")
        res = sd.run_check(pano(), sc.Rules(), judge=j, head_judge=hj, worker=worker,
                           person_judge=lambda crop, boxed: asked.append(1) or answer)
        return res.findings[0], len(asked), calls["judge"]

    def test_doubtful_detection_goes_to_a_person_not_flagged_not_hidden(self):
        f, asked, judged = self.check(ZoomWorker(), False)
        self.assertEqual((f.status, asked, judged), ("uncertain", 1, 0))
        self.assertIn("not sure this is a person", f.reason)
        self.assertTrue(f.evidence_jpeg)

    def test_weak_detection_the_ai_calls_a_person_is_judged_as_usual(self):
        f, asked, judged = self.check(ZoomWorker(score=0.35), True)
        self.assertEqual((f.status, asked, judged), ("suspected", 1, 1))

    def test_clear_detection_is_never_asked(self):
        f, asked, _ = self.check(FakeWorker(), False)
        self.assertEqual((f.status, asked), ("suspected", 0))

    def test_person_question_needs_both_pictures_to_say_no(self):
        img = Image.new("RGB", (10, 10))
        for answers, want in ((["object or shadow", "unclear"], False), (["object or shadow", "person"], True),
                              (["part of a person"], True), ([None], True), (["unclear", None], True)):
            with mock.patch.object(sd, "_ollama_json", side_effect=[a and {"what": a} for a in answers]):
                self.assertEqual(sd.ollama_person_judge(img, img), want, answers)


class MemoryStorage:
    def __init__(self):
        self.objects = {}

    def get_object_bytes(self, bucket, obj):
        return self.objects[(bucket, obj)]

    def upload_bytes(self, *, bucket_name, object_name, data, content_type):
        self.objects[(bucket_name, object_name)] = data

    def remove_object_best_effort(self, bucket, obj):
        self.objects.pop((bucket, obj), None)


class DetectorApiTests(unittest.TestCase):
    def setUp(self):
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(engine)
        self.Session = sessionmaker(bind=engine, autoflush=False)
        with self.Session() as db:
            user = User(username="editor", password_hash="x")
            project = Project(name="P", slug="p")
            db.add_all([user, project])
            db.flush()
            db.add(ProjectMember(project_id=project.id, user_id=user.id, role="editor"))
            room = Room(project_id=project.id, name="Room 6", slug="room06")
            db.add(room)
            db.flush()
            asset = FileAsset(room_id=room.id, media_type="image", capture_date=date(2024, 10, 14),
                              original_name="room06.jpg", display_name="room06.jpg",
                              bucket_name="img", object_name="room06.jpg")
            db.add(asset)
            db.commit()
            self.user_id, self.file_id, self.project_id = user.id, asset.id, project.id
        buf = io.BytesIO()
        Image.new("RGB", (360, 180), (128, 128, 128)).save(buf, "JPEG")
        self.storage = MemoryStorage()
        self.storage.objects[("img", "room06.jpg")] = buf.getvalue()

        def db_override():
            with self.Session() as s:
                yield s

        def user_override():
            with self.Session() as s:
                return s.get(User, self.user_id)

        app.dependency_overrides[get_db] = db_override
        app.dependency_overrides[get_current_user] = user_override
        self.addCleanup(app.dependency_overrides.clear)
        self.worker = FakeWorker()
        j, hj, _ = judge_with(head="turban", close_up="turban")
        for p in (mock.patch.object(safety_api, "storage_service", self.storage),
                  mock.patch.object(safety_api, "SessionLocal", self.Session),
                  mock.patch.object(safety_api, "_start_background", safety_api._run_in_background),
                  mock.patch.object(safety_api.settings, "safety_check_pipeline", "detector"),
                  mock.patch.object(sd, "VisionWorker", lambda *a, **k: self.worker),
                  mock.patch.object(sd.run_check, "__defaults__", (j, hj, self.worker, None, None, None))):
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(app)

    def test_run_with_detector_pipeline(self):
        r = self.client.post(f"/api/safety/files/{self.file_id}/checks")
        self.assertEqual(r.status_code, 202, r.text)
        c = self.client.get(f"/api/safety/files/{self.file_id}/checks/latest").json()
        self.assertEqual(c["status"], "done", c.get("error"))
        self.assertTrue(c["model"].startswith(sd.PIPELINE_VERSION))
        people = [f for f in c["findings"] if f["kind"] == "person"]
        self.assertGreaterEqual(len(people), 1)
        self.assertEqual(people[0]["ai_status"], "suspected")
        self.assertIsNotNone(people[0]["evidence_url"])

    def _jpeg(self, w, h):
        buf = io.BytesIO()
        Image.new("RGB", (w, h), (128, 128, 128)).save(buf, "JPEG")
        return buf.getvalue()

    def test_auto_run_on_uploaded_panorama(self):
        from app.models import FileAsset as FA, SafetyCheck
        with self.Session() as db:
            asset, user = db.get(FA, self.file_id), db.get(User, self.user_id)
            with mock.patch.object(safety_api.settings, "safety_check_auto", False):
                self.assertIsNone(safety_api.start_check_for_upload(db, asset, self._jpeg(360, 180), user))
            with mock.patch.object(safety_api.settings, "safety_check_auto", True):
                self.assertIsNone(safety_api.start_check_for_upload(db, asset, self._jpeg(400, 300), user),
                                  "a normal photo is not a panorama")
                check_id = safety_api.start_check_for_upload(db, asset, self._jpeg(360, 180), user)
            self.assertIsNotNone(check_id)
        with self.Session() as db:
            self.assertEqual(db.get(SafetyCheck, check_id).status, "done")

    def test_checks_interrupted_by_a_restart_are_resumed(self):
        from app.models import SafetyCheck
        with self.Session() as db:
            c = SafetyCheck(file_id=self.file_id, status="running", model=safety_api._pipeline_label(),
                            rules_json={}, views_total=12, views_done=5)
            db.add(c)
            db.commit()
            cid = c.id
        self.assertEqual(safety_api.resume_interrupted_checks(), 1)
        with self.Session() as db:
            self.assertEqual(db.get(SafetyCheck, cid).status, "done")

    def test_check_started_on_an_older_detector_version_resumes_on_the_detector(self):
        from app.models import SafetyCheck
        with self.Session() as db:
            c = SafetyCheck(file_id=self.file_id, status="running", model="detector-1 (person detector)", rules_json={},
                            views_total=12, views_done=5)
            db.add(c)
            db.commit()
            cid = c.id
        with mock.patch.object(safety_api.engine, "run_check", side_effect=AssertionError("wrong pipeline")):
            safety_api.resume_interrupted_checks()
        with self.Session() as db:
            self.assertEqual(db.get(SafetyCheck, cid).status, "done")

    def test_worker_not_running_is_a_clear_error(self):
        def down():
            raise ConnectionError("refused")
        self.worker.health = down
        r = self.client.post(f"/api/safety/files/{self.file_id}/checks")
        self.assertEqual(r.status_code, 503)
        # plain words for the user; which part is down goes to the log
        self.assertEqual(r.json()["detail"], safety_api.CHECK_UNAVAILABLE)

    def test_review_reason_missed_person_and_accuracy(self):
        self.client.post(f"/api/safety/files/{self.file_id}/checks")
        c = self.client.get(f"/api/safety/files/{self.file_id}/checks/latest").json()
        fid = c["findings"][0]["id"]
        r = self.client.patch(f"/api/safety/findings/{fid}",
                              json={"review_status": "dismissed", "reason": "wrong_hard_hat"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["review_reason"], "wrong_hard_hat")
        m = self.client.post(f"/api/safety/checks/{c['id']}/missed", json={"lon": 50, "lat": -10})
        self.assertEqual(m.status_code, 201, m.text)
        self.assertEqual(m.json()["ai_status"], "missed_by_ai")
        acc = self.client.get(f"/api/safety/files/{self.file_id}/accuracy").json()
        self.assertEqual(len(acc), 1)
        self.assertEqual(acc[0]["ai_wrong"], 1)
        self.assertEqual(acc[0]["wrong_reasons"], {"wrong_hard_hat": 1})
        self.assertEqual(acc[0]["missed_reported"], 1)
        # an uncertain person reviewed with a reason does not count as the AI being wrong
        from app.models import SafetyFinding
        with self.Session() as db:
            row = db.get(SafetyFinding, fid)
            row.ai_status = "uncertain"
            db.commit()
        acc = self.client.get(f"/api/safety/files/{self.file_id}/accuracy").json()
        self.assertEqual((acc[0]["ai_wrong"], acc[0]["reviewed"]), (0, 1))
        d = self.client.delete(f"/api/safety/findings/{m.json()['id']}/missed")
        self.assertEqual(d.status_code, 204)
        acc = self.client.get(f"/api/safety/files/{self.file_id}/accuracy").json()
        self.assertEqual(acc[0]["missed_reported"], 0)


if __name__ == "__main__":
    unittest.main()
