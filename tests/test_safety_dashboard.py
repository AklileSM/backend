"""Project safety dashboard and alert counts (api/safety_dashboard.py)."""
import os
import unittest
from datetime import date, datetime, timedelta

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api.deps import get_current_user
from app.database import Base, get_db
from app.main import app
from app.models import (
    FileAsset, Project, ProjectMember, RobotMission, RobotMissionSchedule, Room, SafetyCheck, SafetyFinding, User,
)

T0 = datetime(2026, 12, 8, 9, 0)


def person(ai_status, review_status=None, review_reason=None, **kw):
    return SafetyFinding(kind="person", ai_status=ai_status, review_status=review_status,
                         review_reason=review_reason, lon=0.0, lat=0.0, size_deg=5.0, **kw)


class SafetyDashboardTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine, expire_on_commit=False)
        self.viewer = User(username="viewer", password_hash="x")
        self.stranger = User(username="stranger", password_hash="x")
        self.project = Project(name="Site", slug="site")
        self.db.add_all([self.viewer, self.stranger, self.project])
        self.db.flush()
        self.db.add(ProjectMember(project_id=self.project.id, user_id=self.viewer.id, role="viewer"))
        self.kitchen = Room(project_id=self.project.id, name="Kitchen", slug="kitchen")
        self.lobby = Room(project_id=self.project.id, name="Lobby", slug="lobby")
        self.db.add_all([self.kitchen, self.lobby])
        self.db.commit()

        def override_db():
            yield self.db

        self.user = self.viewer
        app.dependency_overrides[get_db] = override_db
        app.dependency_overrides[get_current_user] = lambda: self.user
        self.addCleanup(app.dependency_overrides.clear)
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()

    def pano(self, room, day=date(2026, 12, 8), name="p.jpg", mission=None):
        asset = FileAsset(room_id=room.id, media_type="image", capture_date=day, original_name=name,
                          display_name=name, bucket_name="img", object_name=f"{room.slug}-{day}-{name}",
                          metadata_json={"robot": {"mission_id": mission.id}} if mission else None)
        self.db.add(asset)
        self.db.commit()
        return asset

    def check(self, asset, findings, minutes=0, status="done", unchecked=None):
        c = SafetyCheck(file_id=asset.id, status=status, model="detector-1", views_total=12, views_done=12,
                        views_unchecked_json=unchecked or [], started_at=T0 + timedelta(minutes=minutes),
                        finished_at=T0 + timedelta(minutes=minutes, seconds=30) if status == "done" else None)
        self.db.add(c)
        self.db.flush()
        for i, f in enumerate(findings):
            f.check_id, f.file_id, f.position = c.id, asset.id, i
            self.db.add(f)
        self.db.commit()
        return c

    def summary(self):
        r = self.client.get(f"/api/safety/projects/{self.project.id}/summary")
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_only_the_latest_finished_check_of_each_panorama_counts(self) -> None:
        a = self.pano(self.kitchen)
        self.check(a, [person("suspected", "confirmed"), person("compliant")], minutes=0)
        self.check(a, [person("compliant"), person("compliant"), person("compliant")], minutes=10)
        totals = self.summary()["totals"]
        self.assertEqual((totals["panoramas_checked"], totals["people"], totals["compliant"], totals["violations"]),
                         (1, 3, 3, 0))

    def test_undecided_people_are_never_counted_compliant(self) -> None:
        a = self.pano(self.kitchen)
        self.check(a, [
            person("compliant"),                                  # compliant (AI, nobody objected)
            person("suspected", "confirmed"),                     # violation
            person("suspected", "open"),                          # awaiting
            person("uncertain", "open"),                          # awaiting
            person("not_judgeable"),                              # not judgeable
            person("suspected", "dismissed", "wrong_hard_hat"),   # compliant after review
            person("suspected", "dismissed", "not_a_person"),     # not a person: left out
            person("dismissed_by_ai"),                            # the AI said not a person: left out
            person("missed_by_ai", "dismissed", "missed"),        # missed by the AI
        ])
        t = self.summary()["totals"]
        self.assertEqual(t["people"], 7)
        self.assertEqual((t["compliant"], t["violations"], t["awaiting_review"], t["not_judgeable"], t["missed_by_ai"]),
                         (2, 1, 2, 1, 1))
        self.assertAlmostEqual(t["compliance"], 2 / 3)
        self.assertTrue(t["incomplete"])

    def test_agreeing_a_person_cannot_be_judged_never_makes_them_compliant(self) -> None:
        a = self.pano(self.kitchen)
        # the ✓ on a "?" tile: dismissed with no reason
        self.check(a, [person("compliant"), person("not_judgeable", "dismissed")])
        t = self.summary()["totals"]
        self.assertEqual((t["people"], t["compliant"], t["not_judgeable"]), (2, 1, 1))
        self.assertTrue(t["incomplete"])

    def test_hazards_are_left_out(self) -> None:
        a = self.pano(self.kitchen)
        self.check(a, [person("compliant"),
                       SafetyFinding(kind="hazard", ai_status="hazard", review_status="open", lon=0, lat=0, size_deg=3)])
        t = self.summary()["totals"]
        self.assertEqual((t["people"], t["awaiting_review"]), (1, 0))
        self.assertFalse(t["incomplete"])
        self.assertEqual(t["compliance"], 1.0)

    def test_rooms_with_gaps_are_incomplete_and_nobody_decided_means_no_rate(self) -> None:
        self.check(self.pano(self.kitchen), [person("compliant")], unchecked=["front"])
        failed_pano = self.pano(self.lobby)
        self.check(failed_pano, [person("compliant")], minutes=0)
        self.check(failed_pano, [], minutes=5, status="failed")
        rooms = {r["room_slug"]: r for r in self.summary()["rooms"]}
        self.assertTrue(rooms["kitchen"]["incomplete"])
        self.assertEqual(rooms["kitchen"]["views_unchecked"], 1)
        self.assertTrue(rooms["lobby"]["incomplete"])
        self.assertEqual(rooms["lobby"]["checks_failed"], 1)
        self.assertEqual(rooms["lobby"]["compliant"], 1, "the last finished check still counts")

        empty = self.pano(self.kitchen, name="q.jpg")
        self.check(empty, [person("not_judgeable")], minutes=20)
        by_date = self.summary()["by_date"]
        self.assertEqual(len(by_date), 1)

    def test_awaiting_list_and_alert_counts_follow_reviews(self) -> None:
        a = self.pano(self.kitchen)
        c = self.check(a, [person("uncertain", "open"), person("suspected", "open", hard_hat="no", vest="yes")])
        s = self.summary()
        self.assertEqual([x["ai_status"] for x in s["awaiting"]], ["suspected", "uncertain"])
        self.assertEqual(s["awaiting"][0]["file"]["id"], a.id)
        self.assertEqual(s["awaiting"][0]["room_slug"], "kitchen")
        alerts = self.client.get(f"/api/safety/projects/{self.project.id}/alerts").json()
        self.assertEqual((alerts["awaiting_review"], alerts["suspected"]), (2, 1))

        flagged = [f for f in c.findings if f.ai_status == "suspected"][0]
        flagged.review_status = "confirmed"
        self.db.commit()
        alerts = self.client.get(f"/api/safety/projects/{self.project.id}/alerts").json()
        self.assertEqual((alerts["awaiting_review"], alerts["suspected"]), (1, 0))
        self.assertEqual(self.summary()["totals"]["violations"], 1)

    def test_non_members_are_refused(self) -> None:
        self.user = self.stranger
        for path in ("summary", "alerts"):
            r = self.client.get(f"/api/safety/projects/{self.project.id}/{path}")
            self.assertEqual(r.status_code, 403, path)
        self.assertEqual(self.client.get("/api/safety/projects/nope/summary").status_code, 404)

    def test_awaiting_items_say_where_the_person_is(self) -> None:
        a = self.pano(self.kitchen)
        self.check(a, [SafetyFinding(kind="person", ai_status="suspected", review_status="open",
                                     lon=-42.5, lat=7.25, size_deg=5.0)])
        item = self.summary()["awaiting"][0]
        self.assertEqual((item["lon"], item["lat"]), (-42.5, 7.25))

    # --- per robot trip (BPMN 11 "Close mission and compute PPE compliance per room") ----------

    def mission(self, status="succeeded", safety=True, schedule=None, minutes=0):
        robot = User(username=f"robot-{minutes}-{status}", password_hash="x", is_robot=True)
        self.db.add(robot)
        self.db.flush()
        m = RobotMission(robot_user_id=robot.id, robot_username=robot.username, project_id=self.project.id,
                         status=status, capture_mode="panorama", capture_date=date(2026, 12, 8), waypoints_json=[],
                         robot_meta_json={"capture_outputs": ["image"], **({"safety_check": True} if safety else {})},
                         schedule_id=schedule.id if schedule else None,
                         created_at=T0 - timedelta(hours=1) + timedelta(minutes=minutes))
        self.db.add(m)
        self.db.commit()
        return m

    def missions(self):
        r = self.client.get(f"/api/safety/projects/{self.project.id}/missions")
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def test_trip_compliance_is_per_room_and_only_its_own_panoramas(self) -> None:
        trip = self.mission()
        self.check(self.pano(self.kitchen, name="k.jpg", mission=trip),
                   [person("compliant"), person("suspected", "confirmed")])
        self.check(self.pano(self.lobby, name="l.jpg", mission=trip), [person("compliant"), person("compliant")])
        self.check(self.pano(self.lobby, name="hand.jpg"), [person("suspected", "confirmed")])   # not from the trip
        [m] = self.missions()
        self.assertEqual(m["mission_id"], trip.id)
        self.assertEqual(m["panoramas"], 2)
        self.assertEqual((m["totals"]["people"], m["totals"]["compliant"], m["totals"]["violations"]), (4, 3, 1))
        rooms = {r["room_slug"]: r for r in m["rooms"]}
        self.assertAlmostEqual(rooms["kitchen"]["compliance"], 0.5)
        self.assertEqual(rooms["lobby"]["compliance"], 1.0)
        self.assertTrue(m["trip_over"])
        self.assertTrue(m["final"])

    def test_trip_is_not_final_while_checks_run_or_people_await_review(self) -> None:
        trip = self.mission(status="running")
        self.check(self.pano(self.kitchen, name="k.jpg", mission=trip), [person("compliant")])
        m = self.missions()[0]
        self.assertFalse(m["trip_over"])
        self.assertFalse(m["final"])

        trip.status = "succeeded"
        self.db.commit()
        running = self.check(self.pano(self.lobby, name="l.jpg", mission=trip), [], status="running")
        running.started_at = datetime.utcnow()   # an old "running" check counts as failed (stale)
        self.db.commit()
        m = self.missions()[0]
        self.assertEqual(m["totals"]["checks_running"], 1)
        self.assertFalse(m["final"])

    def test_an_upload_with_no_check_keeps_the_trip_incomplete(self) -> None:
        trip = self.mission()
        self.check(self.pano(self.kitchen, name="k.jpg", mission=trip), [person("compliant")])
        self.pano(self.lobby, name="l.jpg", mission=trip)   # uploaded, never checked
        m = self.missions()[0]
        self.assertEqual(m["panoramas_without_check"], 1)
        self.assertTrue({r["room_slug"]: r for r in m["rooms"]}["lobby"]["incomplete"])
        self.assertTrue(m["totals"]["incomplete"])
        self.assertFalse(m["final"])

    def test_lasting_gaps_dont_block_final_but_stay_visible(self) -> None:
        trip = self.mission()
        self.check(self.pano(self.kitchen, name="k.jpg", mission=trip), [person("compliant"), person("not_judgeable")])
        m = self.missions()[0]
        self.assertTrue(m["final"])
        self.assertTrue(m["totals"]["incomplete"])
        self.assertEqual(m["totals"]["not_judgeable"], 1)

    def test_a_trip_without_photos_is_never_final(self) -> None:
        self.mission()
        m = self.missions()[0]
        self.assertEqual(m["panoramas"], 0)
        self.assertFalse(m["final"])

    def test_only_trips_with_the_switch_are_listed_but_any_trip_can_be_asked(self) -> None:
        schedule = RobotMissionSchedule(
            name="Morning round", robot_user_id=self.viewer.id, robot_username="r", project_id=self.project.id,
            enabled=True, timezone="UTC", local_time="08:00", weekdays_json=[0], capture_point_ids_json=["x"],
            capture_mode="panorama", retry_policy_json={}, robot_meta_json={}, busy_policy="skip",
            auto_connect=True, max_lateness_minutes=30)
        self.db.add(schedule)
        self.db.commit()
        on = self.mission(schedule=schedule, minutes=1)
        off = self.mission(safety=False, minutes=2)
        self.assertEqual([(m["mission_id"], m["name"]) for m in self.missions()], [(on.id, "Morning round")])
        r = self.client.get(f"/api/safety/missions/{off.id}")
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["panoramas"], 0)
        self.assertEqual(self.client.get("/api/safety/missions/nope").status_code, 404)
        self.user = self.stranger
        self.assertEqual(self.client.get(f"/api/safety/missions/{on.id}").status_code, 403)

    def test_an_empty_project_has_no_rate(self) -> None:
        t = self.summary()["totals"]
        self.assertIsNone(t["compliance"])
        self.assertFalse(t["incomplete"])


if __name__ == "__main__":
    unittest.main()
