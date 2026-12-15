"""Payload catalogue from driver manifests (flexible payload data, Phase 2)."""

import os
import unittest

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.models import RobotPresence
from app.services.payload_catalog import (
    OrderError,
    clean_manifest,
    legacy_outputs_for,
    normalize_payload_order,
    order_from_legacy,
    payload_catalog,
)

CAMERA_OK = {"id": "camera", "output": "image", "detected": True, "name": "Insta360 X4", "detail": "USB 2e1a:0002"}
LIDAR_MISSING = {"id": "lidar", "output": "pointcloud", "detected": False, "name": "LiDAR",
                 "detail": "No point cloud arrived on /livox/lidar in 5 s."}

CAMERA_MANIFEST = {
    "id": "camera", "kind": "camera_360", "name": "Insta360 X4", "connected": True, "detail": "USB 2e1a:0002",
    "outputs": [{"id": "image", "shape": "image", "label": "360° image"}],
    "settings": [],
}
THERMAL_MANIFEST = {
    "id": "thermal", "kind": "thermal_camera", "name": "FLIR Lepton 3.5", "connected": True,
    "outputs": [
        {"id": "thermal_image", "shape": "image", "label": "thermal image"},
        {"id": "radiometric", "shape": "flir_radiometric", "label": "radiometric frame"},
    ],
    "settings": [
        {"key": "palette", "label": "Colour palette", "type": "enum",
         "options": ["iron", {"value": "rainbow", "label": "Rainbow"}], "default": "iron"},
        {"key": "frames", "label": "Frames to average", "type": "integer", "min": 1, "max": 30},
        {"key": "radiometric_raw", "label": "Raw frames", "type": "boolean", "default": True,
         "outputs": ["radiometric"]},
    ],
}


def presence(heartbeat):
    p = RobotPresence(robot_user_id="r", robot_username="robot-1", status="idle")
    p.payload_json = {"heartbeat": heartbeat} if heartbeat is not None else None
    return p


class GenerationTests(unittest.TestCase):
    def test_oldest_robot_without_reports_keeps_camera_and_lidar(self) -> None:
        catalog = payload_catalog(presence({"status": "idle"}))
        self.assertEqual([p["id"] for p in catalog], ["camera", "lidar"])
        self.assertTrue(all(p["available"] and not p["reported"] for p in catalog))
        self.assertEqual(payload_catalog(None)[0]["outputs"][0]["id"], "image")

    def test_todays_report_maps_to_the_same_two_payloads(self) -> None:
        catalog = payload_catalog(presence({"payloads": [CAMERA_OK, LIDAR_MISSING]}))
        camera, lidar = catalog
        self.assertEqual((camera["name"], camera["available"], camera["detail"]), ("Insta360 X4", True, "USB 2e1a:0002"))
        self.assertEqual((lidar["available"], lidar["reason"]), (False, LIDAR_MISSING["detail"]))
        only_camera = payload_catalog(presence({"payloads": [CAMERA_OK]}))
        self.assertIn("no payload for a point cloud", only_camera[1]["reason"])

    def test_manifests_replace_the_fixed_list(self) -> None:
        unplugged = dict(THERMAL_MANIFEST, connected=False, detail="No UVC device 1e4e:0100")
        catalog = payload_catalog(presence({"payloads": [CAMERA_OK], "payload_drivers": [CAMERA_MANIFEST, unplugged]}))
        self.assertEqual([p["id"] for p in catalog], ["camera", "thermal"])
        thermal = catalog[1]
        self.assertEqual((thermal["status"], thermal["reason"]), ("unavailable", "No UVC device 1e4e:0100"))
        self.assertEqual(thermal["required_settings"], ["frames"])

    def test_output_without_viewer_is_offered_as_download_only(self) -> None:
        thermal = payload_catalog(presence({"payload_drivers": [THERMAL_MANIFEST]}))[0]
        self.assertEqual(thermal["status"], "download_only")
        self.assertTrue(thermal["available"])
        self.assertIn("kept for download", thermal["download_only_note"])
        radiometric = thermal["outputs"][1]
        self.assertEqual((radiometric["shape"], radiometric["declared_shape"], radiometric["has_viewer"]),
                         ("other", "flir_radiometric", False))

    def test_broken_manifests_are_dropped_not_fatal(self) -> None:
        bad = [None, "x", {"id": "Bad Id!", "outputs": [{"id": "a", "shape": "image"}]},
               {"id": "no_outputs", "outputs": []},
               {"id": "bad_default", "outputs": [{"id": "a", "shape": "image"}],
                "settings": [{"key": "n", "type": "number", "min": 1, "default": 0}]}]
        catalog = payload_catalog(presence({"payload_drivers": bad + [CAMERA_MANIFEST, CAMERA_MANIFEST]}))
        # Unusable manifests are dropped; a setting with an invalid default is dropped on its own.
        self.assertEqual([p["id"] for p in catalog], ["bad_default", "camera"])
        self.assertEqual(catalog[0]["settings"], [])
        manifest = clean_manifest({"id": "x", "outputs": [{"id": "o", "shape": "audio"}],
                                   "settings": [{"key": "ok", "type": "boolean", "default": False},
                                                {"key": "weird", "type": "colour"}]})
        self.assertEqual([s["key"] for s in manifest["settings"]], ["ok"])


class MountTests(unittest.TestCase):
    """Where a payload points, so its images line up over the 360 photo (Phase 3)."""

    def test_mount_is_kept_cleaned_and_defaulted(self) -> None:
        manifest = clean_manifest(dict(THERMAL_MANIFEST, mount={"yaw_deg": -30, "hfov_deg": 57, "vfov_deg": 44,
                                                                "extra": 1}))
        self.assertEqual(manifest["mount"], {"yaw_deg": -30.0, "hfov_deg": 57.0, "vfov_deg": 44.0, "pitch_deg": 0.0})

    def test_unusable_mounts_are_dropped(self) -> None:
        for mount in (None, "front", {"yaw_deg": 10}, {"hfov_deg": 0, "vfov_deg": 40},
                      {"hfov_deg": 57, "vfov_deg": 44, "pitch_deg": 120}):
            manifest = clean_manifest(dict(THERMAL_MANIFEST, mount=mount))
            self.assertTrue(manifest["mount"] is None or "pitch_deg" in manifest["mount"], mount)
        self.assertIsNone(clean_manifest(dict(THERMAL_MANIFEST, mount={"yaw_deg": 10}))["mount"])
        bad_pitch = clean_manifest(dict(THERMAL_MANIFEST, mount={"hfov_deg": 57, "vfov_deg": 44, "pitch_deg": 120}))
        self.assertEqual(bad_pitch["mount"]["pitch_deg"], 0.0)  # out-of-range value dropped, default used


class OrderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = payload_catalog(presence({"payload_drivers": [CAMERA_MANIFEST, THERMAL_MANIFEST]}))

    def test_defaults_are_filled_and_types_coerced(self) -> None:
        order = normalize_payload_order(self.catalog, [{"id": "thermal", "settings": {"frames": "5"}}])
        self.assertEqual(order, [{"id": "thermal", "outputs": ["thermal_image", "radiometric"],
                                  "settings": {"palette": "iron", "frames": 5, "radiometric_raw": True}}])

    def test_setting_for_an_output_not_ordered_is_left_out(self) -> None:
        order = normalize_payload_order(
            self.catalog, [{"id": "thermal", "outputs": ["thermal_image"], "settings": {"frames": 2}}])
        self.assertNotIn("radiometric_raw", order[0]["settings"])

    def test_plain_english_errors(self) -> None:
        cases = [
            ([], "at least one payload"),
            ([{"id": "sonar"}], "no payload called 'sonar'"),
            ([{"id": "thermal"}], "Choose frames to average for the FLIR Lepton 3.5."),
            ([{"id": "thermal", "settings": {"frames": 0}}], "at least 1"),
            ([{"id": "thermal", "settings": {"frames": 2.5}}], "whole number"),
            ([{"id": "thermal", "settings": {"frames": 2, "palette": "neon"}}], "one of: iron, rainbow"),
            ([{"id": "thermal", "settings": {"frames": 2, "gain": 3}}], "no setting called: gain"),
            ([{"id": "thermal", "outputs": ["video"], "settings": {"frames": 2}}], "can't produce: video"),
            ([{"id": "camera"}, {"id": "camera"}], "listed twice"),
        ]
        for requested, message in cases:
            with self.assertRaises(OrderError, msg=requested) as raised:
                normalize_payload_order(self.catalog, requested)
            self.assertIn(message, str(raised.exception))

    def test_unavailable_payload_is_refused_with_the_reason(self) -> None:
        catalog = payload_catalog(presence({"payload_drivers": [dict(CAMERA_MANIFEST, connected=False,
                                                                       detail="Camera unplugged")]}))
        with self.assertRaises(OrderError) as raised:
            normalize_payload_order(catalog, [{"id": "camera"}])
        self.assertIn("Camera unplugged", str(raised.exception))
        self.assertEqual(normalize_payload_order(catalog, [{"id": "camera"}], check_available=False)[0]["id"], "camera")

    def test_the_camera_can_gain_an_output_with_settings(self) -> None:
        from tests.test_assistant_payloads import CAMERA_WITH_VIDEO

        catalog = payload_catalog(presence({"payload_drivers": [CAMERA_WITH_VIDEO]}))
        direction = next(s for s in catalog[0]["settings"] if s["key"] == "direction")
        self.assertIn("Which direction", direction["question"])
        order = normalize_payload_order(catalog, [{"id": "camera", "outputs": ["image", "video"],
                                                   "settings": {"direction": "front"}}])
        self.assertEqual(order[0]["settings"], {"duration_s": 10, "direction": "front"})
        self.assertEqual(legacy_outputs_for(order), ["image"])
        # Photos alone need no video settings.
        self.assertEqual(normalize_payload_order(catalog, [{"id": "camera", "outputs": ["image"]}])[0]["settings"], {})
        with self.assertRaises(OrderError) as raised:
            normalize_payload_order(catalog, [{"id": "camera", "outputs": ["video"]}])
        self.assertIn("Choose direction", str(raised.exception))

    def test_legacy_round_trip(self) -> None:
        legacy_catalog = payload_catalog(None)
        order = order_from_legacy(legacy_catalog, ["panorama", "lidar"])
        self.assertEqual(order, [{"id": "camera", "outputs": ["image"], "settings": {}},
                                 {"id": "lidar", "outputs": ["pointcloud"], "settings": {}}])
        self.assertEqual(legacy_outputs_for(order), ["image", "pointcloud"])
        thermal_order = normalize_payload_order(self.catalog, [{"id": "thermal", "settings": {"frames": 1}}])
        self.assertEqual(legacy_outputs_for(thermal_order), [])


# ---------------------------------------------------------------------------
# API: heartbeat generations, catalogue endpoint, orders
# ---------------------------------------------------------------------------

from datetime import date, datetime  # noqa: E402

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app.api.deps import get_current_user  # noqa: E402
from app.api.robot_missions import (  # noqa: E402
    create_robot_mission,
    create_robot_mission_schedule,
    update_robot_mission_schedule,
)
from app.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models import Project, ProjectMember, RobotCapturePoint, RobotMission, RobotMissionSchedule, User  # noqa: E402
from app.schemas import (  # noqa: E402
    RobotMissionCreateRequest,
    RobotMissionScheduleCreateRequest,
    RobotMissionScheduleUpdateRequest,
)
from app.services.robot_schedules import materialize_schedule  # noqa: E402

LIDAR_MANIFEST = {"id": "lidar", "kind": "lidar", "name": "LiDAR", "connected": True,
                  "outputs": [{"id": "pointcloud", "shape": "pointcloud", "label": "point cloud"}], "settings": []}


class _ApiFixture(unittest.TestCase):
    """A robot, an operator and a project behind the real API."""

    def setUp(self) -> None:
        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine, expire_on_commit=False)
        self.operator = User(username="operator", password_hash="x", is_admin=True)
        self.robot = User(username="robot-1", password_hash="x", is_robot=True)
        self.project = Project(name="Demo", slug="demo")
        self.db.add_all([self.operator, self.robot, self.project])
        self.db.flush()
        self.db.add(ProjectMember(project_id=self.project.id, user_id=self.robot.id, role="editor"))
        self.point = RobotCapturePoint(project_id=self.project.id, name="boiler", map_x=1.0, map_y=2.0, metadata_json={})
        self.db.add(self.point)
        self.db.commit()

        def override_db():
            with Session(self.engine) as db:
                yield db

        self.user = self.robot
        app.dependency_overrides[get_db] = override_db
        app.dependency_overrides[get_current_user] = lambda: self.user
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        self.db.close()
        self.engine.dispose()

    def heartbeat(self, **fields) -> None:
        self.user = self.robot
        response = self.client.post("/api/robots/robot-1/heartbeat", json={"robot_id": "robot-1", "status": "idle", **fields})
        self.assertEqual(response.status_code, 200, response.text)
        self.db.expire_all()

    def catalog(self) -> dict:
        self.user = self.operator
        response = self.client.get("/api/robots/robot-1/payloads")
        self.assertEqual(response.status_code, 200, response.text)
        return {p["id"]: p for p in response.json()}

    def mission(self, robot_meta: dict, capture_mode: str = "panorama"):
        return create_robot_mission(
            RobotMissionCreateRequest(robot_id="robot-1", project_slug="demo", capture_point_ids=[self.point.id],
                                      capture_date=date(2026, 11, 30), capture_mode=capture_mode, robot_meta=robot_meta),
            current_user=self.operator, db=self.db,
        )

    def schedule(self, robot_meta: dict):
        return create_robot_mission_schedule(
            RobotMissionScheduleCreateRequest(name="s", robot_id="robot-1", project_slug="demo",
                                              capture_point_ids=[self.point.id], local_time="08:00",
                                              robot_meta=robot_meta),
            current_user=self.operator, db=self.db,
        )


class ManifestApiTests(_ApiFixture):
    def test_three_generations_of_robots(self) -> None:
        self.heartbeat()  # oldest: nothing reported
        self.assertEqual(sorted(self.catalog()), ["camera", "lidar"])
        self.heartbeat(payloads=[CAMERA_OK, LIDAR_MISSING])  # today's report
        catalog = self.catalog()
        self.assertEqual((catalog["camera"]["status"], catalog["lidar"]["status"]), ("available", "unavailable"))
        self.heartbeat(payloads=[CAMERA_OK], payload_drivers=[CAMERA_MANIFEST, LIDAR_MANIFEST, THERMAL_MANIFEST])
        catalog = self.catalog()
        self.assertEqual(list(catalog), ["camera", "lidar", "thermal"])
        thermal = catalog["thermal"]
        self.assertEqual(thermal["status"], "download_only")
        frames = next(s for s in thermal["settings"] if s["key"] == "frames")
        palette = next(s for s in thermal["settings"] if s["key"] == "palette")
        self.assertEqual((frames["has_default"], palette["has_default"], palette["default"]), (False, True, "iron"))
        # Robot list carries the same catalogue and one capability per output.
        robots = self.client.get("/api/robots").json()
        self.assertEqual([p["id"] for p in robots[0]["payloads"]], ["camera", "lidar", "thermal"])
        outputs = {c["output"]: c for c in robots[0]["capture_capabilities"]}
        self.assertEqual(list(outputs), ["image", "pointcloud", "thermal_image", "radiometric"])
        self.assertFalse(outputs["radiometric"]["has_viewer"])
        self.assertEqual(outputs["thermal_image"]["payload_id"], "thermal")

    def test_manifests_survive_a_heartbeat_without_them(self) -> None:
        self.heartbeat(payload_drivers=[CAMERA_MANIFEST, THERMAL_MANIFEST])
        self.heartbeat()
        self.assertIn("thermal", self.catalog())

    def test_switching_drivers_off_forgets_the_manifests(self) -> None:
        self.heartbeat(payloads=[CAMERA_OK], payload_drivers=[CAMERA_MANIFEST, THERMAL_MANIFEST])
        self.heartbeat(payloads=[CAMERA_OK])  # the agent's payload_drivers switch is now off
        self.assertEqual(sorted(self.catalog()), ["camera", "lidar"])

    def test_a_broken_manifest_never_costs_the_heartbeat(self) -> None:
        self.heartbeat(payload_drivers=[{"id": "!!"}, "nonsense", CAMERA_MANIFEST])
        self.assertEqual(list(self.catalog()), ["camera"])

    def test_unknown_robot_is_404(self) -> None:
        self.user = self.operator
        self.assertEqual(self.client.get("/api/robots/nobody/payloads").status_code, 404)

    def test_payload_order_is_validated_and_defaults_filled(self) -> None:
        self.heartbeat(payload_drivers=[CAMERA_MANIFEST, LIDAR_MANIFEST, THERMAL_MANIFEST])
        mission = self.mission({"payloads": [{"id": "camera"}, {"id": "thermal", "settings": {"frames": 4}}]})
        meta = mission.robot_meta
        self.assertEqual(meta["payloads"][1], {"id": "thermal", "outputs": ["thermal_image", "radiometric"],
                                               "settings": {"palette": "iron", "frames": 4, "radiometric_raw": True}})
        # Agents without drivers still read capture_outputs.
        self.assertEqual(meta["capture_outputs"], ["image"])
        thermal_only = self.mission({"payloads": [{"id": "thermal", "settings": {"frames": 1}}]}, capture_mode="payloads")
        self.assertNotIn("capture_outputs", thermal_only.robot_meta)

        for bad, message in [
            ({"payloads": [{"id": "thermal"}]}, "frames to average"),
            ({"payloads": [{"id": "sonar"}]}, "no payload called 'sonar'"),
            ({"payloads": [{"id": "thermal", "settings": {"frames": 99}}]}, "at most 30"),
        ]:
            with self.assertRaises(HTTPException) as raised:
                self.mission(bad)
            self.assertEqual(raised.exception.status_code, 422)
            self.assertIn(message, raised.exception.detail)

    def test_unplugged_payload_is_refused_and_old_orders_still_work(self) -> None:
        unplugged = dict(THERMAL_MANIFEST, connected=False, detail="No UVC device")
        self.heartbeat(payload_drivers=[CAMERA_MANIFEST, LIDAR_MANIFEST, unplugged])
        with self.assertRaises(HTTPException) as raised:
            self.mission({"payloads": [{"id": "thermal", "settings": {"frames": 1}}]})
        self.assertIn("No UVC device", raised.exception.detail)
        old = self.mission({"capture_outputs": ["image", "pointcloud"]})
        self.assertEqual(old.robot_meta, {"capture_outputs": ["image", "pointcloud"], "capture_point_ids": [self.point.id]})

    def test_schedules_store_and_repeat_capture_settings(self) -> None:
        self.heartbeat(payload_drivers=[CAMERA_MANIFEST, THERMAL_MANIFEST])
        schedule = self.schedule({"payloads": [{"id": "thermal", "outputs": ["thermal_image"],
                                                "settings": {"frames": 3, "palette": "rainbow"}}]})
        self.assertEqual(schedule.robot_meta["payloads"][0]["settings"], {"palette": "rainbow", "frames": 3})
        row = self.db.get(RobotMissionSchedule, schedule.id)
        mission = materialize_schedule(self.db, schedule=row, scheduled_for=datetime(2026, 12, 1, 8))
        self.assertEqual(mission.robot_meta_json["payloads"][0]["settings"], {"palette": "rainbow", "frames": 3})
        # Edit the settings; a bad edit is refused.
        updated = update_robot_mission_schedule(
            schedule.id, RobotMissionScheduleUpdateRequest(robot_meta={"payloads": [
                {"id": "thermal", "outputs": ["thermal_image"], "settings": {"frames": 10}}]}),
            current_user=self.operator, db=self.db)
        self.assertEqual(updated.robot_meta["payloads"][0]["settings"]["frames"], 10)
        with self.assertRaises(HTTPException):
            update_robot_mission_schedule(
                schedule.id, RobotMissionScheduleUpdateRequest(robot_meta={"payloads": [{"id": "thermal"}]}),
                current_user=self.operator, db=self.db)
        # The thermal camera is unplugged later: the scheduled run is skipped with the reason.
        mission.status = "succeeded"  # the first run has finished
        self.db.commit()
        self.heartbeat(payload_drivers=[CAMERA_MANIFEST, dict(THERMAL_MANIFEST, connected=False, detail="Unplugged")])
        row = self.db.get(RobotMissionSchedule, schedule.id)
        self.assertIsNone(materialize_schedule(self.db, schedule=row, scheduled_for=datetime(2026, 12, 2, 8)))
        self.assertIn("Unplugged", row.last_error)


if __name__ == "__main__":
    unittest.main()


class NewPayloadTests(_ApiFixture):
    """Payloads panel: SiteScope remembers what each robot had, and points out what is new."""

    def test_first_report_is_the_baseline_and_a_later_payload_is_new(self) -> None:
        self.heartbeat()  # an agent with no report adds nothing to the history
        self.assertFalse(any(p["is_new"] for p in self.catalog().values()))
        self.heartbeat(payloads=[CAMERA_OK, LIDAR_MISSING])  # first report: baseline, nothing new
        catalog = self.catalog()
        self.assertFalse(catalog["camera"]["is_new"])
        self.assertIsNotNone(catalog["camera"]["first_seen_at"])
        # Drivers switched on: camera and LiDAR are the same payloads, only the thermal is new.
        self.heartbeat(payload_drivers=[CAMERA_MANIFEST, LIDAR_MANIFEST, THERMAL_MANIFEST])
        catalog = self.catalog()
        self.assertEqual({k for k, p in catalog.items() if p["is_new"]}, {"thermal"})
        first_seen = catalog["thermal"]["first_seen_at"]
        # Later heartbeats keep the first sighting; robots list carries the same flags.
        self.heartbeat(payload_drivers=[CAMERA_MANIFEST, LIDAR_MANIFEST, dict(THERMAL_MANIFEST, connected=False)])
        self.assertEqual(self.catalog()["thermal"]["first_seen_at"], first_seen)
        robots = self.client.get("/api/robots").json()
        self.assertTrue(next(p for p in robots[0]["payloads"] if p["id"] == "thermal")["is_new"])

    def test_new_flag_expires_after_a_week(self) -> None:
        from datetime import datetime, timedelta, timezone

        from app.services.payload_history import annotate, record_sightings

        history: dict = {}
        record_sightings(history, [{"id": "camera", "name": "Camera", "reported": True}], datetime.now(timezone.utc))
        record_sightings(history, [{"id": "thermal", "name": "Thermal", "reported": True}],
                         datetime.now(timezone.utc) - timedelta(days=8))
        record_sightings(history, [{"id": "sonar", "name": "Sonar", "reported": True}], datetime.now(timezone.utc))
        p = presence(None)
        p.payload_json = history
        flags = {e["id"]: e["is_new"] for e in annotate(
            [{"id": "camera"}, {"id": "thermal"}, {"id": "sonar"}, {"id": "never"}], p, datetime.now(timezone.utc))}
        self.assertEqual(flags, {"camera": False, "thermal": False, "sonar": True, "never": False})

    def test_history_is_capped(self) -> None:
        from datetime import datetime, timezone

        from app.services.payload_history import MAX_HISTORY, record_sightings

        history: dict = {}
        many = [{"id": f"p{i}", "name": f"P{i}", "reported": True} for i in range(MAX_HISTORY + 20)]
        record_sightings(history, many, datetime.now(timezone.utc))
        self.assertEqual(len(history["payload_history"]), MAX_HISTORY)


class OutputClashTests(_ApiFixture):
    def test_a_driver_reusing_a_built_in_output_name_is_shown_but_never_ordered(self) -> None:
        usb = {"id": "usb_camera", "kind": "camera", "name": "USB camera", "connected": True,
               "outputs": [{"id": "image", "shape": "image", "label": "photo"}], "settings": []}
        # Listed first by the robot, but the built-in camera still keeps "image".
        self.heartbeat(payload_drivers=[usb, CAMERA_MANIFEST, LIDAR_MANIFEST])
        catalog = self.catalog()
        self.assertEqual(list(catalog), ["usb_camera", "camera", "lidar"])
        self.assertTrue(catalog["camera"]["available"])
        clash = catalog["usb_camera"]
        self.assertFalse(clash["available"])
        self.assertIn("same name", clash["reason"])
        self.assertIn("Insta360 X4", clash["reason"])
        with self.assertRaises(HTTPException) as raised:
            self.mission({"payloads": [{"id": "usb_camera"}]}, capture_mode="payloads")
        self.assertEqual(raised.exception.status_code, 422)
        # The photo order still goes to the 360 camera.
        self.assertEqual(self.mission({"capture_outputs": ["image"]}).robot_meta["capture_outputs"], ["image"])
