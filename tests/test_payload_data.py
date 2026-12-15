"""Flexible payload data, Phase 1: shapes, capture records, measurements, robot uploads.

See PAYLOAD_DATA_PLAN.md. "Done when" for Phase 1:
  * an unknown-type robot upload is stored (Download only) with its payload and stop,
  * ten measurements for one waypoint come back as a time series,
  * existing photo / point cloud uploads behave exactly as before.
"""

import io
import json
import math
import os
import unittest
from datetime import date, datetime
from unittest import mock

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, inspect, select, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.deps import get_current_user
from app.api.files.common import _media_key
from app.database import Base, get_db
from app.main import app
from app.models import (
    Capture,
    FileAsset,
    Measurement,
    MeasurementThreshold,
    Project,
    ProjectMember,
    RobotMission,
    RobotMissionStep,
    Room,
    User,
)
from app.services import captures as capture_service
from app.services.shapes import GROUPS, SHAPES, group_for, registry_payload

JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"fake-jpeg" * 10


class _ApiCase(unittest.TestCase):
    """In-memory SQLite app with a fake MinIO and a switchable logged-in user."""

    def setUp(self) -> None:
        self.engine = create_engine(
            "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
        )
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine, autocommit=False, autoflush=False)
        self.db = self.Session()

        self.project = Project(name="Site A", slug="site-a")
        self.other_project = Project(name="Site B", slug="site-b")
        self.room = Room(name="Lobby", slug="lobby", project=self.project)
        self.other_room = Room(name="Hall", slug="hall", project=self.other_project)
        self.robot = User(username="robot-1", password_hash="x", is_robot=True)
        self.viewer = User(username="viewer", password_hash="x")
        self.editor = User(username="editor", password_hash="x")
        self.outsider = User(username="outsider", password_hash="x")
        self.db.add_all([
            self.project, self.other_project, self.room, self.other_room,
            self.robot, self.viewer, self.editor, self.outsider,
        ])
        self.db.flush()
        self.db.add_all([
            ProjectMember(project_id=self.project.id, user_id=self.robot.id, role="editor"),
            ProjectMember(project_id=self.project.id, user_id=self.viewer.id, role="viewer"),
            ProjectMember(project_id=self.project.id, user_id=self.editor.id, role="editor"),
        ])
        self.db.commit()
        self.current_user = self.robot

        def override_db():
            db = self.Session()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_db
        app.dependency_overrides[get_current_user] = lambda: self.Session().get(User, self.current_user.id)
        self.patches = [
            mock.patch("app.api.upload.single.storage_service"),
            mock.patch("app.api.upload.single.generate_and_cache_ai_description"),
            mock.patch("app.api.upload.single.submit_conversion"),
            mock.patch("app.api.upload.single.generate_media_thumbnail", return_value=None),
        ]
        mocks = [p.start() for p in self.patches]
        self.storage = mocks[0]
        self.storage.generate_thumbnail.return_value = b"thumb"
        self.client = TestClient(app)

    def tearDown(self) -> None:
        for p in self.patches:
            p.stop()
        app.dependency_overrides.clear()
        self.db.close()
        self.engine.dispose()

    def as_user(self, user: User) -> None:
        self.current_user = user

    def robot_upload(self, name: str, content: bytes, media_type: str, **fields):
        data = {
            "project_slug": "site-a",
            "room_slug": "lobby",
            "media_type": media_type,
            "capture_date": "2026-11-30",
        }
        data.update({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in fields.items()})
        return self.client.post(
            "/api/upload/robot", data=data, files={"file": (name, io.BytesIO(content))}
        )

    def open_capture(self, **body):
        payload = {"project_slug": "site-a", "room_slug": "lobby", "waypoint_name": "WP-1"}
        payload.update(body)
        return self.client.post("/api/robot/captures", json=payload)

    def fresh(self) -> Session:
        return self.Session()


# ---------------------------------------------------------------------------
# Shape registry
# ---------------------------------------------------------------------------


class ShapeRegistryTests(unittest.TestCase):
    def test_original_four_types_keep_their_groups(self) -> None:
        # Characterisation: these keys are what the explorer has always returned.
        self.assertEqual(_media_key("image"), "images")
        self.assertEqual(_media_key("video"), "videos")
        self.assertEqual(_media_key("pointcloud"), "pointclouds")
        self.assertEqual(_media_key("pdf"), "pdfs")

    def test_new_shapes_and_unknown_values(self) -> None:
        self.assertEqual(group_for("image360"), "images")
        self.assertEqual(group_for("video360"), "videos")
        self.assertEqual(group_for("audio"), "audio")
        self.assertEqual(group_for("other"), "other")
        # Unknown values used to fall into Images; they are now Download only.
        self.assertEqual(group_for("thermal_raw"), "other")
        self.assertEqual(group_for(None), "other")

    def test_every_shape_has_a_group_and_only_other_has_no_viewer(self) -> None:
        for shape in SHAPES.values():
            self.assertIn(shape.group, GROUPS)
        self.assertEqual([s.key for s in SHAPES.values() if not s.has_viewer], ["other"])
        self.assertTrue(GROUPS["other"].download_only)

    def test_stored_values_fit_the_column(self) -> None:
        for key in SHAPES:
            self.assertLessEqual(len(key), 30)  # file_assets.media_type is String(30)

    def test_registry_payload_is_json(self) -> None:
        payload = registry_payload()
        json.dumps(payload)
        self.assertEqual(
            [g["key"] for g in payload["groups"] if g["always_show"]],
            ["images", "videos", "pointclouds", "pdfs"],
        )


# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------


class CleaningTests(unittest.TestCase):
    def test_finite_number_rejects_bools_none_nan_and_strings(self) -> None:
        self.assertEqual(capture_service.finite_number(3), 3.0)
        self.assertEqual(capture_service.finite_number(2.5), 2.5)
        for bad in (True, False, None, float("nan"), float("inf"), "4", [1]):
            self.assertIsNone(capture_service.finite_number(bad), bad)

    def test_timestamps_become_naive_utc(self) -> None:
        parsed = capture_service.parse_timestamp("2026-11-30T20:15:00+04:00")
        self.assertEqual(parsed, datetime(2026, 11, 30, 16, 15))
        self.assertIsNone(parsed.tzinfo)
        self.assertEqual(capture_service.parse_timestamp("2026-11-30T16:15:00Z"), datetime(2026, 11, 30, 16, 15))
        self.assertIsNone(capture_service.parse_timestamp("not a date"))
        self.assertIsNone(capture_service.parse_timestamp(True))
        self.assertEqual(capture_service.parse_timestamp(0), datetime(1970, 1, 1))

    def test_clean_measurements_skips_bad_rows_and_clamps(self) -> None:
        rows, skipped = capture_service.clean_measurements(
            [
                {"name": "temperature_max", "value": 64.2, "unit": "°C"},
                {"name": "flag", "value": True},
                {"name": "missing", "value": None},
                {"name": "nan", "value": math.nan},
                {"value": 1},
                "nope",
                {"name": "n" * 300, "value": 1, "unit": "u" * 100, "x": 0.5, "y": "bad"},
            ]
        )
        self.assertEqual([r["name"][:5] for r in rows], ["tempe", "nnnnn"])
        self.assertEqual(len(rows[1]["name"]), capture_service.NAME_MAX)
        self.assertEqual(len(rows[1]["unit"]), capture_service.UNIT_MAX)
        self.assertEqual(rows[1]["image_x"], 0.5)
        self.assertIsNone(rows[1]["image_y"])
        self.assertEqual(len(skipped), 5)

    def test_clean_measurements_rejects_non_list_and_huge_batches(self) -> None:
        with self.assertRaises(capture_service.CaptureInputError):
            capture_service.clean_measurements({"name": "x"})
        with self.assertRaises(capture_service.CaptureInputError):
            capture_service.clean_measurements([{"name": "x", "value": 1}] * 501)


# ---------------------------------------------------------------------------
# Robot uploads
# ---------------------------------------------------------------------------


class RobotUploadTests(_ApiCase):
    def test_old_style_photo_upload_is_unchanged(self) -> None:
        resp = self.robot_upload("x4.jpg", JPEG_BYTES, "image", robot_meta={"mission_id": "m1"})
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["media_type"], "image")
        self.assertIsNone(body["capture_id"])
        self.assertEqual(body["notes"], [])
        with self.fresh() as db:
            asset = db.get(FileAsset, body["id"])
            self.assertEqual(asset.media_type, "image")
            self.assertIsNone(asset.payload_json)
            self.assertIsNone(asset.capture_id)
            self.assertEqual(asset.metadata_json["robot"], {"mission_id": "m1"})
            self.assertIsNotNone(asset.thumbnail_object_name)
            self.assertTrue(asset.display_name.endswith(".jpg"))

    def test_old_style_small_pointcloud_upload_is_unchanged(self) -> None:
        resp = self.robot_upload("scan.laz", b"LASF" + b"\0" * 64, "pointcloud")
        self.assertEqual(resp.status_code, 200, resp.text)
        with self.fresh() as db:
            asset = db.get(FileAsset, resp.json()["id"])
            self.assertEqual(asset.media_type, "pointcloud")
            self.assertEqual(asset.metadata_json["conversion_status"], "pending")
            self.assertIsNone(asset.capture_id)

    def test_unknown_type_is_stored_as_download_only_never_rejected(self) -> None:
        resp = self.robot_upload(
            "frame.rjpg", b"radiometric-bytes-1", "thermal_raw",
            payload={"id": "lepton35", "kind": "thermal_camera", "model": "Lepton 3.5"},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["media_type"], "other")
        self.assertEqual(body["requested_media_type"], "thermal_raw")
        with self.fresh() as db:
            asset = db.get(FileAsset, body["id"])
            self.assertEqual(asset.media_type, "other")
            self.assertTrue(asset.display_name.endswith(".rjpg"))
            self.assertIsNone(asset.thumbnail_object_name)
            self.assertIsNone(asset.ai_description_status)
            self.assertEqual(asset.payload_json["kind"], "thermal_camera")
            self.assertEqual(asset.payload_json["requested_media_type"], "thermal_raw")

    def test_only_camera_photos_get_the_ai_description(self) -> None:
        # A thermal picture is stored as an "image" too, but it is not a site photo.
        with mock.patch("app.api.upload.single.generate_and_cache_ai_description") as queued:
            thermal = self.robot_upload("t.png", b"PNG thermal bytes", "image",
                                        payload={"id": "thermal", "kind": "thermal_camera"}).json()
            photo = self.robot_upload("p.jpg", JPEG_BYTES + b"p", "image",
                                      payload={"id": "camera", "kind": "camera_360"}).json()
            old_agent = self.robot_upload("o.jpg", JPEG_BYTES + b"o", "image").json()
        queued_ids = {call.args[0] for call in queued.call_args_list}
        self.assertEqual(queued_ids, {photo["id"], old_agent["id"]})
        with self.fresh() as db:
            self.assertIsNone(db.get(FileAsset, thermal["id"]).ai_description_status)
            self.assertEqual(db.get(FileAsset, photo["id"]).ai_description_status, "generating")

    def test_file_that_does_not_fit_its_shape_becomes_other(self) -> None:
        resp = self.robot_upload("VID_001.insv", b"insv-bytes", "image")
        self.assertEqual(resp.json()["media_type"], "other")
        resp = self.robot_upload("data.bin", b"not-a-pdf", "pdf")
        self.assertEqual(resp.json()["media_type"], "other")
        resp = self.robot_upload("clip.mp4", b"mp4-bytes", "video360")
        self.assertEqual(resp.json()["media_type"], "video360")

    def test_upload_links_to_capture_with_payload_and_measurements(self) -> None:
        capture_id = self.open_capture().json()["id"]
        resp = self.robot_upload(
            "x4.jpg", JPEG_BYTES, "image",
            capture_id=capture_id,
            payload={"id": "insta360_x4", "kind": "camera_360"},
            measurements=[
                {"name": "blur_laplacian_var", "value": 120.5},
                {"name": "mean_luminance", "value": 110, "unit": "0-255"},
                {"name": "broken", "value": None},
            ],
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(body["capture_id"], capture_id)
        self.assertTrue(any("skipped measurements" in n for n in body["notes"]))
        with self.fresh() as db:
            rows = db.scalars(select(Measurement).order_by(Measurement.name)).all()
            self.assertEqual([m.name for m in rows], ["blur_laplacian_var", "mean_luminance"])
            self.assertTrue(all(m.file_id == body["id"] for m in rows))
            self.assertTrue(all(m.payload_id == "insta360_x4" for m in rows))
            self.assertTrue(all(m.waypoint_key == "WP-1" for m in rows))

    def test_capture_id_and_payload_may_ride_in_robot_meta(self) -> None:
        capture_id = self.open_capture().json()["id"]
        resp = self.robot_upload(
            "x4b.jpg", JPEG_BYTES + b"2", "image",
            robot_meta={"capture_id": capture_id, "payload": {"id": "insta360_x4"}},
        )
        self.assertEqual(resp.json()["capture_id"], capture_id)
        with self.fresh() as db:
            self.assertEqual(db.get(FileAsset, resp.json()["id"]).payload_json, {"id": "insta360_x4"})

    def test_unknown_or_foreign_capture_keeps_the_file(self) -> None:
        resp = self.robot_upload("a.jpg", JPEG_BYTES + b"a", "image", capture_id="does-not-exist")
        self.assertEqual(resp.status_code, 200)
        self.assertIsNone(resp.json()["capture_id"])
        self.assertTrue(resp.json()["notes"])

        foreign = Capture(project_id=self.other_project.id, capture_date=date(2026, 11, 30))
        self.db.add(foreign)
        self.db.commit()
        resp = self.robot_upload("b.jpg", JPEG_BYTES + b"b", "image", capture_id=foreign.id)
        self.assertEqual(resp.status_code, 200)
        self.assertIsNone(resp.json()["capture_id"])
        self.assertIn("another project", resp.json()["notes"][0])

    def test_malformed_json_fields_are_400(self) -> None:
        resp = self.robot_upload("a.jpg", JPEG_BYTES, "image", measurements="{not json")
        self.assertEqual(resp.status_code, 400)
        resp = self.robot_upload("a.jpg", JPEG_BYTES, "image", payload="[1, 2]")
        self.assertEqual(resp.status_code, 400)

    def test_human_single_upload_accepts_registry_shapes_but_not_garbage(self) -> None:
        self.as_user(self.editor)
        data = {"room_id": self.room.id, "capture_date": "2026-11-30"}
        resp = self.client.post(
            "/api/upload/single", data={**data, "media_type": "other"},
            files={"file": ("notes.xyz", io.BytesIO(b"human-other"))},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        resp = self.client.post(
            "/api/upload/single", data={**data, "media_type": "bogus"},
            files={"file": ("x.bin", io.BytesIO(b"bogus"))},
        )
        self.assertEqual(resp.status_code, 400)


# ---------------------------------------------------------------------------
# Capture records and measurements
# ---------------------------------------------------------------------------


class CaptureApiTests(_ApiCase):
    def _mission(self, robot: User) -> RobotMission:
        mission = RobotMission(
            robot_user_id=robot.id, robot_username=robot.username, project_id=self.project.id,
            capture_date=date(2026, 11, 30), status="running", waypoints_json=[], robot_meta_json={},
        )
        self.db.add(mission)
        self.db.flush()
        self.db.add(RobotMissionStep(mission_id=mission.id, sequence_index=1, waypoint_name="WP-1"))
        self.db.commit()
        return mission

    def test_only_robots_that_can_upload_may_open_captures(self) -> None:
        self.as_user(self.editor)
        self.assertEqual(self.open_capture().status_code, 403)  # not a robot account
        stranger = User(username="robot-2", password_hash="x", is_robot=True)
        self.db.add(stranger)
        self.db.commit()
        self.as_user(stranger)
        self.assertEqual(self.open_capture().status_code, 403)  # robot, not a member
        self.as_user(self.robot)
        self.assertEqual(self.open_capture(project_slug="nope").status_code, 404)

    def test_open_capture_links_mission_step_and_normalises_time(self) -> None:
        mission = self._mission(self.robot)
        resp = self.open_capture(
            mission_id=mission.id, step_index=1, captured_at="2026-11-30T20:00:00+04:00",
            pose={"x": 1.5, "y": -2, "yaw": 0.3, "bad": True}, payloads=[{"id": "insta360_x4"}],
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        body = resp.json()
        self.assertEqual(body["mission_id"], mission.id)
        self.assertEqual(body["room_slug"], "lobby")
        self.assertEqual(body["pose"], {"x": 1.5, "y": -2.0, "yaw": 0.3})
        self.assertTrue(body["captured_at"].startswith("2026-11-30T16:00:00"))
        with self.fresh() as db:
            step = db.scalar(select(RobotMissionStep).where(RobotMissionStep.mission_id == mission.id))
            self.assertEqual(step.capture_id, body["id"])

    def test_someone_elses_mission_is_not_linked_but_remembered(self) -> None:
        other_robot = User(username="robot-9", password_hash="x", is_robot=True)
        self.db.add(other_robot)
        self.db.commit()
        mission = self._mission(other_robot)
        body = self.open_capture(mission_id=mission.id, step_index=1).json()
        self.assertIsNone(body["mission_id"])
        with self.fresh() as db:
            capture = db.get(Capture, body["id"])
            self.assertEqual(capture.metadata_json["reported_mission_id"], mission.id)
            step = db.scalar(select(RobotMissionStep).where(RobotMissionStep.mission_id == mission.id))
            self.assertIsNone(step.capture_id)

    def test_unknown_room_is_not_fatal(self) -> None:
        resp = self.open_capture(room_slug="no-such-room")
        self.assertEqual(resp.status_code, 201)
        self.assertIsNone(resp.json()["room_id"])

    def test_measurements_endpoint_stores_and_reports_skips(self) -> None:
        capture_id = self.open_capture().json()["id"]
        resp = self.client.post(
            f"/api/robot/captures/{capture_id}/measurements",
            json={
                "measurements": [
                    {"name": "temperature_max", "value": 64.2, "unit": "°C", "x": 0.4, "y": 0.6},
                    {"name": "temperature_min", "value": "cold"},
                ],
                "payload": {"id": "lepton35", "kind": "thermal_camera"},
                "file_id": "not-in-this-capture",
            },
        )
        self.assertEqual(resp.status_code, 201, resp.text)
        body = resp.json()
        self.assertEqual(body["stored"], 1)
        self.assertEqual(len(body["skipped"]), 2)
        m = body["measurements"][0]
        self.assertEqual((m["payload_id"], m["payload_kind"], m["unit"]), ("lepton35", "thermal_camera", "°C"))
        self.assertIsNone(m["file_id"])
        self.assertEqual(self.client.post("/api/robot/captures/nope/measurements", json={}).status_code, 404)

    def test_get_capture_is_for_members_only(self) -> None:
        capture_id = self.open_capture().json()["id"]
        self.robot_upload("x.jpg", JPEG_BYTES, "image", capture_id=capture_id)
        self.robot_upload("y.wav", b"RIFF-audio", "audio", capture_id=capture_id)
        self.as_user(self.viewer)
        resp = self.client.get(f"/api/captures/{capture_id}")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(sorted(f["type"] for f in resp.json()["files"]), ["audio", "image"])
        self.as_user(self.outsider)
        self.assertEqual(self.client.get(f"/api/captures/{capture_id}").status_code, 403)

    def test_ten_measurements_make_a_time_series_with_threshold(self) -> None:
        for i in range(10):
            capture_id = self.open_capture(
                capture_point_id=None, captured_at=f"2026-11-{10 + i:02d}T12:00:00Z"
            ).json()["id"]
            self.client.post(
                f"/api/robot/captures/{capture_id}/measurements",
                json={"measurements": [
                    {"name": "temperature_max", "value": 40 + i, "unit": "°C"},
                    {"name": "sound_peak", "value": 70 + i, "unit": "dB"},
                ]},
            )
        self.as_user(self.viewer)
        series = self.client.get(
            "/api/projects/site-a/waypoints/WP-1/measurements", params={"name": "temperature_max"}
        ).json()
        self.assertEqual([p["value"] for p in series["points"]], [40.0 + i for i in range(10)])
        self.assertEqual([n["name"] for n in series["names"]], ["sound_peak", "temperature_max"])
        self.assertEqual(series["names"][1]["last_value"], 49.0)
        # Without a name: the measurement with most visits (a tie here, so alphabetical).
        default = self.client.get("/api/projects/site-a/waypoints/WP-1/measurements").json()
        self.assertEqual(default["name"], "sound_peak")
        self.assertFalse(series["can_edit_threshold"])

        url = "/api/projects/site-a/waypoints/WP-1/measurement-thresholds/temperature_max"
        self.assertEqual(self.client.put(url, json={"max_value": 45}).status_code, 403)
        self.as_user(self.editor)
        self.assertEqual(self.client.put(url, json={"min_value": 50, "max_value": 45}).status_code, 400)
        self.assertEqual(self.client.put(url, json={"max_value": 45}).json()["max_value"], 45)
        self.assertEqual(self.client.put(url, json={"max_value": 47}).json()["max_value"], 47)
        series = self.client.get(
            f"/api/projects/{self.project.id}/waypoints/WP-1/measurements", params={"name": "temperature_max"}
        ).json()
        self.assertEqual(series["threshold"]["max_value"], 47)
        self.assertTrue(series["can_edit_threshold"])
        self.assertIsNone(self.client.put(url, json={}).json())
        with self.fresh() as db:
            self.assertEqual(db.scalars(select(MeasurementThreshold)).all(), [])

        self.as_user(self.outsider)
        self.assertEqual(
            self.client.get("/api/projects/site-a/waypoints/WP-1/measurements").status_code, 403
        )

    def test_waypoint_list_and_date_filter(self) -> None:
        a = self.open_capture(waypoint_name="Boiler", captured_at="2026-11-29T10:00:00Z").json()["id"]
        b = self.open_capture(waypoint_name="Pump/2", captured_at="2026-11-30T10:00:00Z").json()["id"]
        for cid in (a, b):
            self.client.post(f"/api/robot/captures/{cid}/measurements",
                             json={"measurements": [{"name": "leak_rate", "value": 1.5, "unit": "l/min"}]})
        self.as_user(self.viewer)
        everything = self.client.get("/api/projects/site-a/measurements/waypoints").json()
        self.assertEqual([w["waypoint_key"] for w in everything], ["Boiler", "Pump/2"])
        self.assertEqual(everything[0]["room_name"], "Lobby")
        that_day = self.client.get(
            "/api/projects/site-a/measurements/waypoints", params={"capture_date": "2026-11-30"}
        ).json()
        self.assertEqual([w["waypoint_key"] for w in that_day], ["Pump/2"])
        # Waypoint names with a slash still resolve.
        series = self.client.get("/api/projects/site-a/waypoints/Pump/2/measurements").json()
        self.assertEqual(series["points"][0]["value"], 1.5)
        self.assertEqual(
            self.client.get("/api/projects/site-a/waypoints/none/measurements").status_code, 404
        )

    def test_waypoint_visits_newest_first_with_what_was_captured(self) -> None:
        first = self.open_capture(waypoint_name="Boiler", captured_at="2026-11-28T10:00:00Z").json()["id"]
        second = self.open_capture(waypoint_name="Boiler", captured_at="2026-11-30T10:00:00Z").json()["id"]
        self.robot_upload("v.jpg", JPEG_BYTES + b"v", "image", capture_id=second,
                          payload={"id": "camera", "name": "Insta360 X4"})
        self.client.post(f"/api/robot/captures/{second}/measurements",
                         json={"measurements": [{"name": "temperature_max", "value": 50}]})
        self.as_user(self.viewer)
        visits = self.client.get("/api/projects/site-a/waypoints/Boiler/captures").json()
        self.assertEqual([v["capture_id"] for v in visits], [second, first])
        self.assertEqual((visits[0]["file_count"], visits[0]["measurement_count"]), (1, 1))
        self.assertTrue(visits[0]["thumbnail"].endswith("/thumbnail"))
        self.assertEqual(visits[0]["payload_names"], ["Insta360 X4"])
        self.assertEqual(self.client.get("/api/projects/site-a/waypoints/Nowhere/captures").json(), [])
        self.as_user(self.outsider)
        self.assertEqual(self.client.get("/api/projects/site-a/waypoints/Boiler/captures").status_code, 403)

    def test_file_details_show_payload_and_stop(self) -> None:
        capture_id = self.open_capture(waypoint_name="Boiler").json()["id"]
        file_id = self.robot_upload(
            "t.rjpg", b"thermal-details", "thermal_raw", capture_id=capture_id,
            payload={"id": "lepton35", "kind": "thermal_camera"},
            measurements=[{"name": "temperature_max", "value": 61.0, "unit": "°C"}],
        ).json()["id"]
        self.as_user(self.viewer)
        details = self.client.get(f"/api/files/{file_id}/details").json()
        self.assertEqual(details["media_type"], "other")
        self.assertEqual(details["payload"]["requested_media_type"], "thermal_raw")
        self.assertEqual(details["capture"]["waypoint_name"], "Boiler")
        self.assertEqual(details["capture"]["measurement_count"], 1)

    def test_shapes_endpoint(self) -> None:
        self.as_user(self.viewer)
        body = self.client.get("/api/shapes").json()
        self.assertIn("other", [s["key"] for s in body["shapes"]])


# ---------------------------------------------------------------------------
# Explorer
# ---------------------------------------------------------------------------


class ExplorerShapeTests(_ApiCase):
    def _asset(self, db: Session, media_type: str, name: str, capture_date=date(2026, 11, 30), **kw) -> FileAsset:
        asset = FileAsset(
            room_id=self.room.id, media_type=media_type, capture_date=capture_date,
            original_name=name, display_name=name, bucket_name="images", object_name=name, **kw,
        )
        db.add(asset)
        return asset

    def test_explorer_by_date_keeps_core_groups_and_adds_extra(self) -> None:
        with self.fresh() as db:
            for media_type, name in [
                ("image", "a.jpg"), ("video", "b.mp4"), ("pointcloud", "c.laz"), ("pdf", "d.pdf"),
                ("image360", "e.jpg"), ("audio", "f.wav"), ("other", "g.insv"), ("legacy_weird", "h.dat"),
            ]:
                self._asset(db, media_type, name)
            capture = Capture(project_id=self.project.id, room_id=self.room.id,
                              capture_date=date(2026, 11, 30), waypoint_key="WP")
            db.add(capture)
            db.flush()
            db.add_all([Measurement(project_id=self.project.id, capture_id=capture.id, name="n", value=1.0)
                        for _ in range(3)])
            db.commit()

        self.as_user(self.viewer)
        body = self.client.get("/api/files/explorer/date/2026-11-30").json()
        lobby = body["rooms"]["Lobby"]
        self.assertEqual([f["file_name"] for f in lobby["images"]], ["a.jpg", "e.jpg"])
        self.assertEqual(len(lobby["videos"]), 1)
        self.assertEqual(len(lobby["pointclouds"]), 1)
        self.assertEqual(len(lobby["pdfs"]), 1)
        self.assertEqual([f["file_name"] for f in lobby["extra"]["audio"]], ["f.wav"])
        self.assertEqual(sorted(f["file_name"] for f in lobby["extra"]["other"]), ["g.insv", "h.dat"])
        self.assertEqual(lobby["measurement_count"], 3)
        self.assertEqual(body["rooms"]["Hall"]["extra"], {})

        counts = self.client.get("/api/files/explorer/dates").json()["dates"]["2026-11-30"]
        self.assertEqual((counts["images"], counts["videos"], counts["pointclouds"], counts["pdfs"]), (2, 1, 1, 1))
        self.assertEqual(counts["extra"], {"audio": 1, "other": 2})

        by_room = self.client.get("/api/files/explorer/room/lobby", params={"project_id": self.project.id}).json()
        self.assertEqual(by_room["dates"]["2026-11-30"]["measurement_count"], 3)
        self.assertEqual(len(by_room["dates"]["2026-11-30"]["extra"]["other"]), 2)

    def test_explorer_serialises_payload_summary_and_size(self) -> None:
        with self.fresh() as db:
            self._asset(db, "other", "x.rjpg", file_size=1234, content_type="application/octet-stream",
                        payload_json={"id": "lepton35", "kind": "thermal_camera", "settings": {"gain": "high"}})
            db.commit()
        self.as_user(self.viewer)
        item = self.client.get("/api/files/explorer/date/2026-11-30").json()["rooms"]["Lobby"]["extra"]["other"][0]
        self.assertEqual(item["payload"], {"id": "lepton35", "kind": "thermal_camera", "settings": {"gain": "high"}})
        self.assertEqual(item["file_size"], 1234)


# ---------------------------------------------------------------------------
# Chunked point cloud upload (large clouds) carries the capture link too
# ---------------------------------------------------------------------------


class ChunkedPointcloudLinkTests(_ApiCase):
    def test_capture_id_in_robot_meta_links_chunked_upload(self) -> None:
        capture_id = self.open_capture().json()["id"]
        init = self.client.post(
            "/api/upload/pointcloud/init",
            data={
                "room_id": self.room.id, "capture_date": "2026-11-30", "filename": "big.laz",
                "file_size": "10", "robot_meta": json.dumps({"capture_id": capture_id,
                                                             "payload": {"id": "livox_mid360", "kind": "lidar"}}),
            },
        )
        self.assertEqual(init.status_code, 200, init.text)
        upload_id = init.json()["upload_id"]
        self.client.post(
            "/api/upload/pointcloud/chunk",
            data={"upload_id": upload_id, "chunk_index": "0"},
            files={"chunk": ("c", io.BytesIO(b"0123456789"))},
        )
        with mock.patch("app.api.upload.pointcloud_chunked.threading.Thread"):
            done = self.client.post(
                "/api/upload/pointcloud/complete", data={"upload_id": upload_id, "total_chunks": "1"}
            )
        self.assertEqual(done.status_code, 200, done.text)
        self.assertEqual(done.json()["capture_id"], capture_id)
        with self.fresh() as db:
            asset = db.get(FileAsset, done.json()["id"])
            self.assertEqual(asset.payload_json["kind"], "lidar")


# ---------------------------------------------------------------------------
# Mission status reports carry the capture id per step
# ---------------------------------------------------------------------------


class StepResultTests(_ApiCase):
    """The robot's mission status report carries each step's capture id."""

    def _mission(self):
        mission = RobotMission(
            robot_user_id=self.robot.id, robot_username=self.robot.username, project_id=self.project.id,
            capture_date=date(2026, 11, 30), status="running", waypoints_json=[], robot_meta_json={},
        )
        self.db.add(mission)
        self.db.flush()
        self.db.add(RobotMissionStep(mission_id=mission.id, sequence_index=1, waypoint_name="WP-1"))
        self.db.commit()
        return mission

    def _report(self, mission_id, steps, status="running"):
        return self.client.post(
            f"/api/robot/missions/{mission_id}/status", json={"status": status, "result": {"steps": steps}}
        )

    def _step(self, mission_id):
        with self.fresh() as db:
            return db.scalar(select(RobotMissionStep).where(RobotMissionStep.mission_id == mission_id))

    def test_status_report_links_step_to_its_capture(self) -> None:
        mission = self._mission()
        capture_id = self.open_capture().json()["id"]  # no mission given: linked by the report
        file_id = self.robot_upload("s.jpg", JPEG_BYTES + b"s", "image", capture_id=capture_id).json()["id"]
        resp = self._report(mission.id, [{"waypoint_index": 1, "status": "SUCCEEDED", "id": file_id,
                                          "capture_id": capture_id}])
        self.assertEqual(resp.status_code, 200, resp.text)
        step = self._step(mission.id)
        self.assertEqual((step.uploaded_file_id, step.capture_id), (file_id, capture_id))
        # An old-format report (no capture_id) does not erase the link.
        self._report(mission.id, [{"waypoint_index": 1, "status": "SUCCEEDED", "id": file_id}], status="succeeded")
        self.assertEqual(self._step(mission.id).capture_id, capture_id)

    def test_unknown_or_foreign_capture_id_is_ignored_not_fatal(self) -> None:
        mission = self._mission()
        foreign = Capture(project_id=self.other_project.id, capture_date=date(2026, 11, 30))
        self.db.add(foreign)
        self.db.commit()
        for bogus in ("missing-capture", foreign.id, 12345, "x" * 80):
            resp = self._report(mission.id, [{"waypoint_index": 1, "status": "SUCCEEDED", "capture_id": bogus}])
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertIsNone(self._step(mission.id).capture_id)


# ---------------------------------------------------------------------------
# Database: migrations and foreign keys
# ---------------------------------------------------------------------------


class MigrationTests(unittest.TestCase):
    def test_migrations_add_columns_to_an_old_database_and_are_idempotent(self) -> None:
        from app.services.db_migrations import (
            ensure_file_assets_payload_columns,
            ensure_robot_mission_steps_capture_id,
        )

        engine = create_engine("sqlite://")
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE file_assets (id VARCHAR(36) PRIMARY KEY, media_type VARCHAR(30))"))
            conn.execute(text("CREATE TABLE robot_mission_steps (id VARCHAR(36) PRIMARY KEY)"))
            conn.execute(text("INSERT INTO file_assets (id, media_type) VALUES ('old', 'image')"))
        for _ in range(2):
            ensure_file_assets_payload_columns(engine)
            ensure_robot_mission_steps_capture_id(engine)
        cols = {c["name"] for c in inspect(engine).get_columns("file_assets")}
        self.assertTrue({"payload_json", "capture_id"} <= cols)
        self.assertIn("capture_id", {c["name"] for c in inspect(engine).get_columns("robot_mission_steps")})
        self.assertIn("ix_file_assets_capture_id", {i["name"] for i in inspect(engine).get_indexes("file_assets")})
        with engine.begin() as conn:
            row = conn.execute(text("SELECT media_type, payload_json, capture_id FROM file_assets")).one()
        self.assertEqual(tuple(row), ("image", None, None))  # old rows untouched

    def test_migrations_skip_missing_tables(self) -> None:
        from app.services.db_migrations import (
            ensure_file_assets_payload_columns,
            ensure_robot_mission_steps_capture_id,
        )

        engine = create_engine("sqlite://")
        ensure_file_assets_payload_columns(engine)
        ensure_robot_mission_steps_capture_id(engine)


class ForeignKeyTests(unittest.TestCase):
    """SQLite only enforces foreign keys with PRAGMA foreign_keys=ON (Postgres always does)."""

    def setUp(self) -> None:
        self.engine = create_engine("sqlite://")

        @event.listens_for(self.engine, "connect")
        def _fk_on(dbapi_conn, _record):
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine)
        self.project = Project(name="P", slug="p")
        self.room = Room(name="R", slug="r", project=self.project)
        self.robot = User(username="bot", password_hash="x", is_robot=True)
        self.db.add_all([self.project, self.room, self.robot])
        self.db.flush()
        self.mission = RobotMission(robot_user_id=self.robot.id, robot_username="bot", project_id=self.project.id,
                                    capture_date=date(2026, 11, 30), status="done", waypoints_json=[], robot_meta_json={})
        self.db.add(self.mission)
        self.db.flush()
        self.capture = Capture(project_id=self.project.id, room_id=self.room.id, mission_id=self.mission.id,
                               capture_date=date(2026, 11, 30), waypoint_key="WP")
        self.db.add(self.capture)
        self.db.flush()
        self.asset = FileAsset(room_id=self.room.id, media_type="image", capture_date=date(2026, 11, 30),
                               original_name="a", display_name="a", bucket_name="b", object_name="o",
                               capture_id=self.capture.id)
        self.db.add(self.asset)
        self.db.flush()
        self.step = RobotMissionStep(mission_id=self.mission.id, sequence_index=1, waypoint_name="WP",
                                     capture_id=self.capture.id, uploaded_file_id=self.asset.id)
        self.measurement = Measurement(project_id=self.project.id, capture_id=self.capture.id, name="n",
                                       value=1.0, file_id=self.asset.id)
        self.db.add_all([self.step, self.measurement])
        self.db.commit()

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()

    def _sql(self, statement: str, **params) -> None:
        with self.engine.begin() as conn:
            conn.execute(text(statement), params)

    def _scalar(self, statement: str, **params):
        with self.engine.begin() as conn:
            return conn.execute(text(statement), params).scalar()

    def test_deleting_a_file_keeps_its_measurements(self) -> None:
        self._sql("DELETE FROM file_assets WHERE id = :id", id=self.asset.id)
        self.assertIsNone(self._scalar("SELECT file_id FROM measurements"))
        self.assertEqual(self._scalar("SELECT count(*) FROM captures"), 1)

    def test_deleting_a_mission_keeps_the_capture(self) -> None:
        self._sql("DELETE FROM robot_mission_steps")
        self._sql("DELETE FROM robot_missions")
        self.assertIsNone(self._scalar("SELECT mission_id FROM captures"))
        self.assertEqual(self._scalar("SELECT count(*) FROM measurements"), 1)

    def test_deleting_a_capture_removes_its_measurements_and_unlinks_files(self) -> None:
        self._sql("DELETE FROM captures")
        self.assertEqual(self._scalar("SELECT count(*) FROM measurements"), 0)
        self.assertIsNone(self._scalar("SELECT capture_id FROM file_assets"))
        self.assertIsNone(self._scalar("SELECT capture_id FROM robot_mission_steps"))

    def test_deleting_a_project_removes_its_captures_and_measurements(self) -> None:
        self._sql("DELETE FROM robot_mission_steps")
        self._sql("DELETE FROM robot_missions")
        self._sql("DELETE FROM file_assets")
        self._sql("DELETE FROM rooms")
        self.assertIsNone(self._scalar("SELECT room_id FROM captures"))
        self._sql("DELETE FROM projects")
        self.assertEqual(self._scalar("SELECT count(*) FROM captures"), 0)
        self.assertEqual(self._scalar("SELECT count(*) FROM measurements"), 0)


# ---------------------------------------------------------------------------
# Video / audio thumbnails (ffmpeg is optional)
# ---------------------------------------------------------------------------


class MediaThumbnailTests(unittest.TestCase):
    def test_no_ffmpeg_means_no_thumbnail(self) -> None:
        from app.services import media_thumbnails

        with mock.patch.object(media_thumbnails, "ffmpeg_binary", return_value=None):
            self.assertIsNone(media_thumbnails.generate_media_thumbnail("x.mp4", "video"))

    def test_ffmpeg_frame_is_turned_into_a_jpeg(self) -> None:
        from app.services import media_thumbnails

        def fake_run(cmd, **_kw):
            with open(cmd[-1], "wb") as fh:
                fh.write(b"png")
            return mock.Mock(returncode=0)

        with mock.patch.object(media_thumbnails, "ffmpeg_binary", return_value="ffmpeg"), \
             mock.patch.object(media_thumbnails.subprocess, "run", side_effect=fake_run) as run, \
             mock.patch("app.services.storage.storage_service.generate_thumbnail", return_value=b"jpeg"):
            self.assertEqual(media_thumbnails.generate_media_thumbnail("x.wav", "audio"), b"jpeg")
            self.assertIn("showwavespic=s=800x600:colors=#f59e0b", run.call_args[0][0])

    def test_short_video_retries_from_the_first_frame(self) -> None:
        from app.services import media_thumbnails

        calls = []

        def fake_run(cmd, **_kw):
            calls.append(cmd)
            if "-ss" in cmd:
                return mock.Mock(returncode=1)
            with open(cmd[-1], "wb") as fh:
                fh.write(b"png")
            return mock.Mock(returncode=0)

        with mock.patch.object(media_thumbnails, "ffmpeg_binary", return_value="ffmpeg"), \
             mock.patch.object(media_thumbnails.subprocess, "run", side_effect=fake_run), \
             mock.patch("app.services.storage.storage_service.generate_thumbnail", return_value=b"jpeg"):
            self.assertEqual(media_thumbnails.generate_media_thumbnail("x.mp4", "video"), b"jpeg")
        self.assertEqual(len(calls), 2)

    def test_ffmpeg_failure_is_not_fatal(self) -> None:
        from app.services import media_thumbnails

        with mock.patch.object(media_thumbnails, "ffmpeg_binary", return_value="ffmpeg"), \
             mock.patch.object(media_thumbnails.subprocess, "run", side_effect=OSError("boom")):
            self.assertIsNone(media_thumbnails.generate_media_thumbnail("x.mp4", "video"))


if __name__ == "__main__":
    unittest.main()
