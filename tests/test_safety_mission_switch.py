"""The safety check as a switch on a robot trip or schedule (BPMN 11: "Safety check on for this
mission?"). The switch lives in robot_meta.safety_check; a robot upload from a mission with the
switch on starts a check even when SAFETY_CHECK_AUTO is off."""
import io
import os
import unittest
from datetime import date, datetime
from unittest import mock

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from fastapi import HTTPException
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api import safety as safety_api
from app.api.robot_missions import (
    create_robot_mission,
    create_robot_mission_schedule,
    update_robot_mission_schedule,
)
from app.database import Base
from app.models import (
    FileAsset,
    Project,
    ProjectMember,
    RobotCapturePoint,
    RobotMission,
    RobotMissionSchedule,
    Room,
    SafetyCheck,
    User,
)
from app.schemas import (
    RobotMissionCreateRequest,
    RobotMissionScheduleCreateRequest,
    RobotMissionScheduleUpdateRequest,
)
from app.services.robot_schedules import materialize_schedule


def _jpeg(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (128, 128, 128)).save(buf, "JPEG")
    return buf.getvalue()


PANORAMA = _jpeg(360, 180)


class _SwitchFixture(unittest.TestCase):
    """A project with a robot, one capture point and one room; checks are counted, not run."""

    def setUp(self) -> None:
        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine, expire_on_commit=False)
        self.operator = User(username="operator", password_hash="x", is_admin=True)
        self.robot = User(username="robot-1", password_hash="x", is_robot=True)
        self.project = Project(name="Demo", slug="demo")
        self.other_project = Project(name="Other", slug="other")
        self.db.add_all([self.operator, self.robot, self.project, self.other_project])
        self.db.flush()
        self.db.add(ProjectMember(project_id=self.project.id, user_id=self.robot.id, role="editor"))
        self.db.add(ProjectMember(project_id=self.other_project.id, user_id=self.robot.id, role="editor"))
        self.point = RobotCapturePoint(project_id=self.project.id, name="kitchen", map_x=1.0, map_y=2.0, metadata_json={})
        self.room = Room(project_id=self.project.id, name="Kitchen", slug="kitchen")
        self.db.add_all([self.point, self.room])
        self.db.commit()
        # The check itself is not under test here: only whether one is started.
        patcher = mock.patch.object(safety_api, "_start_background")
        self.started = patcher.start()
        self.addCleanup(patcher.stop)
        auto = mock.patch.object(safety_api.settings, "safety_check_auto", False)
        auto.start()
        self.addCleanup(auto.stop)

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()

    # helpers

    def trip(self, robot_meta: dict, capture_mode: str = "panorama"):
        return create_robot_mission(
            RobotMissionCreateRequest(robot_id="robot-1", project_slug="demo", capture_point_ids=[self.point.id],
                                      capture_date=date(2026, 12, 8), capture_mode=capture_mode,
                                      robot_meta=robot_meta),
            current_user=self.operator, db=self.db,
        )

    def schedule(self, robot_meta: dict):
        return create_robot_mission_schedule(
            RobotMissionScheduleCreateRequest(name="morning", robot_id="robot-1", project_slug="demo",
                                              capture_point_ids=[self.point.id], local_time="08:00",
                                              robot_meta=robot_meta),
            current_user=self.operator, db=self.db,
        )

    def upload_from(self, mission_id: str | None, raw: bytes = PANORAMA) -> str | None:
        robot = {"sensor": "insta360"}
        if mission_id is not None:
            robot["mission_id"] = mission_id
        asset = FileAsset(room_id=self.room.id, media_type="image", capture_date=date(2026, 12, 8),
                          original_name="pano.jpg", display_name="pano.jpg", bucket_name="img",
                          object_name=f"pano-{mission_id}.jpg", metadata_json={"robot": robot})
        self.db.add(asset)
        self.db.commit()
        return safety_api.start_check_for_upload(self.db, asset, raw, self.robot)


class SafetyMissionSwitchTests(_SwitchFixture):
    # the switch on trips and schedules

    def test_trip_stores_the_switch_as_a_strict_bool(self) -> None:
        on = self.trip({"capture_outputs": ["image"], "safety_check": "true"})
        off = self.trip({"capture_outputs": ["image"], "safety_check": "no"})
        plain = self.trip({"capture_outputs": ["image"]})
        self.assertIs(self.db.get(RobotMission, on.id).robot_meta_json["safety_check"], True)
        self.assertIs(self.db.get(RobotMission, off.id).robot_meta_json["safety_check"], False)
        self.assertNotIn("safety_check", self.db.get(RobotMission, plain.id).robot_meta_json)

    def test_safety_check_needs_the_360_image(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            self.trip({"capture_outputs": ["pointcloud"], "safety_check": True}, capture_mode="pointcloud")
        self.assertEqual(ctx.exception.status_code, 422)
        self.assertIn("360° image", ctx.exception.detail)
        with self.assertRaises(HTTPException):
            self.schedule({"capture_outputs": ["pointcloud"], "safety_check": True})
        # Off is fine without the image.
        self.trip({"capture_outputs": ["pointcloud"], "safety_check": False}, capture_mode="pointcloud")

    def test_orders_from_the_payload_list_carry_the_switch_too(self) -> None:
        both = {"payloads": [{"id": "camera", "outputs": ["image"]}, {"id": "lidar", "outputs": ["pointcloud"]}]}
        meta = self.db.get(RobotMission, self.trip({**both, "safety_check": True}).id).robot_meta_json
        self.assertIs(meta["safety_check"], True)
        self.assertEqual(meta["capture_outputs"], ["image", "pointcloud"])
        schedule = self.schedule({**both, "safety_check": True})
        update_robot_mission_schedule(schedule.id, RobotMissionScheduleUpdateRequest(robot_meta=both),
                                      current_user=self.operator, db=self.db)
        meta = self.db.get(RobotMissionSchedule, schedule.id).robot_meta_json
        self.assertIs(meta["safety_check"], True)
        self.assertEqual([p["id"] for p in meta["payloads"]], ["camera", "lidar"])
        with self.assertRaises(HTTPException):
            self.trip({"payloads": [{"id": "lidar", "outputs": ["pointcloud"]}], "safety_check": True}, "payloads")

    def test_schedule_runs_carry_the_switch(self) -> None:
        schedule = self.schedule({"capture_outputs": ["image"], "safety_check": True})
        row = self.db.get(RobotMissionSchedule, schedule.id)
        mission = materialize_schedule(self.db, schedule=row, scheduled_for=datetime(2026, 12, 8, 8))
        self.assertIsNotNone(mission)
        self.assertIs(mission.robot_meta_json["safety_check"], True)

    def test_schedule_edits_keep_or_change_the_switch(self) -> None:
        schedule = self.schedule({"capture_outputs": ["image"], "safety_check": True})
        update_robot_mission_schedule(schedule.id, RobotMissionScheduleUpdateRequest(name="renamed"),
                                      current_user=self.operator, db=self.db)
        self.assertIs(self.db.get(RobotMissionSchedule, schedule.id).robot_meta_json["safety_check"], True)
        update_robot_mission_schedule(
            schedule.id, RobotMissionScheduleUpdateRequest(robot_meta={"capture_outputs": ["image"], "safety_check": False}),
            current_user=self.operator, db=self.db)
        self.assertIs(self.db.get(RobotMissionSchedule, schedule.id).robot_meta_json["safety_check"], False)

    def test_schedule_edit_without_the_key_keeps_the_switch(self) -> None:
        # An older client (or another form) sends robot_meta without safety_check.
        schedule = self.schedule({"capture_outputs": ["image"], "safety_check": True})
        update_robot_mission_schedule(
            schedule.id, RobotMissionScheduleUpdateRequest(robot_meta={"capture_outputs": ["image", "pointcloud"]}),
            current_user=self.operator, db=self.db)
        meta = self.db.get(RobotMissionSchedule, schedule.id).robot_meta_json
        self.assertEqual(meta["capture_outputs"], ["image", "pointcloud"])
        self.assertIs(meta["safety_check"], True)

    def test_schedule_cannot_drop_the_image_while_the_switch_is_on(self) -> None:
        schedule = self.schedule({"capture_outputs": ["image"], "safety_check": True})
        with self.assertRaises(HTTPException) as ctx:
            update_robot_mission_schedule(
                schedule.id, RobotMissionScheduleUpdateRequest(robot_meta={"capture_outputs": ["pointcloud"], "safety_check": True}),
                current_user=self.operator, db=self.db)
        self.assertEqual(ctx.exception.status_code, 422)

    # the upload hook

    def test_upload_from_a_mission_with_the_switch_on_starts_a_check(self) -> None:
        mission = self.trip({"capture_outputs": ["image"], "safety_check": True})
        check_id = self.upload_from(mission.id)
        self.assertIsNotNone(check_id)
        self.started.assert_called_once_with(check_id)
        self.assertEqual(self.db.get(SafetyCheck, check_id).status, "running")

    def test_no_check_when_the_switch_is_off_or_missing(self) -> None:
        off = self.trip({"capture_outputs": ["image"], "safety_check": False})
        plain = self.trip({"capture_outputs": ["image"]})
        self.assertIsNone(self.upload_from(off.id))
        self.assertIsNone(self.upload_from(plain.id))
        self.assertIsNone(self.upload_from(None))
        self.started.assert_not_called()

    def test_unknown_or_foreign_mission_ids_start_nothing_and_never_raise(self) -> None:
        self.assertIsNone(self.upload_from("20261208T080000Z"))  # CLI runs use a timestamp id
        foreign = RobotMission(robot_user_id=self.robot.id, robot_username="robot-1", project_id=self.other_project.id,
                               capture_date=date(2026, 12, 8), waypoints_json=[], robot_meta_json={"safety_check": True})
        self.db.add(foreign)
        self.db.commit()
        self.assertIsNone(self.upload_from(foreign.id), "a mission of another project does not count")
        self.started.assert_not_called()

    def test_switch_on_still_skips_photos_that_are_not_panoramas(self) -> None:
        mission = self.trip({"capture_outputs": ["image"], "safety_check": True})
        self.assertIsNone(self.upload_from(mission.id, raw=_jpeg(400, 300)))
        self.started.assert_not_called()

    def test_global_auto_still_checks_every_panorama(self) -> None:
        plain = self.trip({"capture_outputs": ["image"]})
        with mock.patch.object(safety_api.settings, "safety_check_auto", True):
            self.assertIsNotNone(self.upload_from(plain.id))
        self.assertEqual(len(self.db.scalars(select(SafetyCheck)).all()), 1)


class RobotUploadEndpointTests(_SwitchFixture):
    """The same gate reached the real way: the robot posts a panorama to POST /api/upload/robot
    with its mission id in robot_meta (as robot/robot_agent.py does)."""

    def setUp(self) -> None:
        super().setUp()
        from fastapi.testclient import TestClient

        from app.api.deps import get_current_user
        from app.api.upload import single
        from app.database import get_db
        from app.main import app

        storage = mock.MagicMock()
        storage.generate_thumbnail.return_value = b"thumb"
        for patch in (mock.patch.object(single, "storage_service", storage),
                      mock.patch.object(single, "generate_and_cache_ai_description", lambda *_: None)):
            patch.start()
            self.addCleanup(patch.stop)

        def override_db():
            yield self.db

        app.dependency_overrides[get_db] = override_db
        app.dependency_overrides[get_current_user] = lambda: self.robot
        self.addCleanup(app.dependency_overrides.clear)
        self.client = TestClient(app)

    def post(self, mission_id: str, name: str, **form: str) -> None:
        # A different picture each time: the same bytes twice are refused as a duplicate.
        buf = io.BytesIO()
        Image.new("RGB", (360, 180), (len(name) * 10 % 256, 90, 90)).save(buf, "JPEG")
        response = self.client.post(
            "/api/upload/robot",
            data={"project_slug": "demo", "room_slug": "kitchen", "media_type": "image",
                  "capture_date": "2026-12-08",
                  "robot_meta": f'{{"mission_id": "{mission_id}", "sensor": "insta360"}}', **form},
            files={"file": (name, buf.getvalue(), "image/jpeg")},
        )
        self.assertEqual(response.status_code, 200, response.text)

    def test_robot_upload_on_a_safety_mission_starts_a_check(self) -> None:
        on = self.trip({"capture_outputs": ["image"], "safety_check": True})
        off = self.trip({"capture_outputs": ["image"]})
        self.post(off.id, "off.jpg")
        self.started.assert_not_called()
        self.post(on.id, "on-mission.jpg")
        self.started.assert_called_once()
        checks = self.db.scalars(select(SafetyCheck)).all()
        self.assertEqual(len(checks), 1)
        self.assertEqual(self.db.get(FileAsset, checks[0].file_id).original_name, "on-mission.jpg")

    def test_a_thermal_picture_is_never_checked(self) -> None:
        on = self.trip({"capture_outputs": ["image"], "safety_check": True})
        self.post(on.id, "thermal.jpg", payload='{"id": "thermal", "kind": "thermal_camera"}')
        self.started.assert_not_called()
        self.post(on.id, "from-camera.jpg", payload='{"id": "camera", "kind": "camera_360"}')
        self.started.assert_called_once()


if __name__ == "__main__":
    unittest.main()
