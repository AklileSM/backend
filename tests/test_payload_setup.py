import os
import unittest
from datetime import datetime, timedelta, timezone

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api.deps import get_current_user
from app.database import Base, get_db
from app.main import app
from app.models import (
    Project, ProjectActivity, ProjectMember, RobotCommand, RobotMission, RobotMissionSchedule, RobotPresence, User,
)
from app.services.robot_schedules import _queue_connect_if_needed

GAS = {"driver": "serial_sensor", "name": "Gas sensor"}


class PayloadSetupTests(unittest.TestCase):
    """The "Add payload" form: who may use it, and that it never disturbs Connect or missions."""

    def setUp(self) -> None:
        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine, expire_on_commit=False)
        self.people = {name: User(username=name, password_hash="x", is_admin=name == "admin")
                       for name in ("admin", "owner", "editor", "stranger")}
        self.robot = User(username="robot-1", password_hash="x", is_robot=True)
        self.project = Project(name="Demo", slug="demo")
        self.other = Project(name="Other", slug="other")
        self.db.add_all([*self.people.values(), self.robot, self.project, self.other])
        self.db.flush()
        for user, project, role in ((self.robot, self.project, "editor"), (self.people["owner"], self.project, "owner"),
                                    (self.people["editor"], self.project, "editor"),
                                    (self.people["stranger"], self.other, "owner")):
            self.db.add(ProjectMember(project_id=project.id, user_id=user.id, role=role))
        self.presence = RobotPresence(robot_user_id=self.robot.id, robot_username="robot-1", last_seen_at=self.now(),
                                      payload_json={"heartbeat": {"payload_setup": True}})
        self.db.add(self.presence)
        self.db.commit()

        def override_db():
            with Session(self.engine) as db:
                yield db

        self.user = self.people["owner"]
        app.dependency_overrides[get_db] = override_db
        app.dependency_overrides[get_current_user] = lambda: self.user
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        self.db.close()
        self.engine.dispose()

    @staticmethod
    def now() -> datetime:
        return datetime.now(timezone.utc).replace(tzinfo=None)

    def start(self, action="scan", project=None, **params):
        return self.client.post("/api/robots/robot-1/payload-setup", json={
            "project_id": (project or self.project).id, "action": action, "params": params})

    def as_robot(self, call):
        before, self.user = self.user, self.robot
        try:
            return call()
        finally:
            self.user = before

    def answer(self, command_id, **body):
        return self.as_robot(lambda: self.client.post(f"/api/robot/commands/{command_id}/status", json=body))

    def read(self, command_id, project=None):
        return self.client.get(f"/api/robots/robot-1/payload-setup/{command_id}",
                               params={"project_id": (project or self.project).id})

    def test_only_the_owner_or_an_admin(self) -> None:
        command_id = self.start().json()["id"]
        for name, code in (("owner", 200), ("admin", 200), ("editor", 403), ("stranger", 403)):
            with self.subTest(name=name):
                self.user = self.people[name]
                self.assertEqual(self.read(command_id).status_code, code)
                access = self.client.get("/api/robots/robot-1/payload-setup", params={"project_id": self.project.id}).json()
                self.assertEqual(access["allowed"], code == 200)
                if code == 403:
                    self.assertEqual(self.start().status_code, 403)
        # Owning a project the robot doesn't work in gives nothing.
        self.user = self.people["stranger"]
        self.assertEqual(self.start(project=self.other).status_code, 403)
        self.assertEqual(self.read(command_id, project=self.other).status_code, 403)

    def test_a_step_from_request_to_answer(self) -> None:
        step = self.start("test", device=GAS).json()
        self.assertEqual((step["action"], step["status"]), ("test", "queued"))
        claimed = self.as_robot(lambda: self.client.get("/api/robots/robot-1/commands/next")).json()
        self.assertEqual((claimed["kind"], claimed["params"]["device"]), ("payload_test", GAS))
        self.assertEqual(self.answer(step["id"], status="running").json()["status"], "running")
        self.answer(step["id"], status="succeeded", result={"measurements": [{"name": "co2", "value": 612}]})
        done = self.read(step["id"]).json()
        self.assertEqual((done["status"], done["result"]["measurements"][0]["value"]), ("succeeded", 612))
        # The next step drops the old answer: test pictures aren't kept.
        self.start("save", device=GAS)
        self.assertIsNone(self.read(step["id"]).json()["result"])

    def test_the_general_command_route_shows_nothing_and_accepts_nothing(self) -> None:
        self.start("save", device=GAS)
        self.assertEqual(self.client.get("/api/robots/robot-1/commands/latest").status_code, 204)
        refused = self.client.post("/api/robot/commands", json={"robot_id": "robot-1", "kind": "payload_save"})
        self.assertEqual(refused.status_code, 422)

    def test_a_second_step_is_refused_not_swallowed(self) -> None:
        self.start("save", device=GAS)
        again = self.start("save", device={**GAS, "name": "Other sensor"})
        self.assertEqual(again.status_code, 409)
        self.assertIn("payload being set up", again.json()["detail"])

    def test_refused_when_the_robot_cannot_answer(self) -> None:
        def reason():
            response = self.start()
            self.assertEqual(response.status_code, 409)
            return response.json()["detail"]

        self.presence.payload_json = {"heartbeat": {}}
        self.db.commit()
        self.assertIn("newer robot agent", reason())
        self.presence.payload_json = {"heartbeat": {"payload_setup": True}}
        self.db.add(RobotMission(robot_user_id=self.robot.id, robot_username="robot-1", project_id=self.project.id,
                                 status="running", capture_mode="panorama", capture_date=self.now().date(),
                                 waypoints_json=[], room_slug_map_json={}))
        self.db.commit()
        self.assertIn("running a capture", reason())
        self.presence.last_seen_at = self.now() - timedelta(minutes=5)
        self.db.commit()
        self.assertIn("offline", reason())

    def test_connect_waits_for_a_step_but_never_for_ever(self) -> None:
        step = self.start().json()
        connect = {"robot_id": "robot-1", "kind": "connect"}
        blocked = self.client.post("/api/robot/commands", json=connect)
        self.assertEqual(blocked.status_code, 409)
        self.assertIn("payload being set up", blocked.json()["detail"])
        self.db.get(RobotCommand, step["id"]).created_at = self.now() - timedelta(minutes=6)
        self.db.commit()
        self.assertEqual(self.client.post("/api/robot/commands", json=connect).status_code, 201)
        self.assertIn("didn't answer", self.read(step["id"]).json()["detail"])
        # An answer that comes after all doesn't bring the step back.
        self.assertEqual(self.answer(step["id"], status="running").json()["status"], "failed")

    def test_cancelling_a_step_says_nothing_about_the_connection(self) -> None:
        for route in ("/api/robots/robot-1/payload-setup/{id}/cancel", "/api/robot/commands/{id}/cancel"):
            step = self.start().json()
            response = self.client.post(route.format(id=step["id"]), params={"project_id": self.project.id})
            self.assertEqual(response.json()["status"], "cancelled")
            self.db.expire_all()
            self.assertIsNone(self.db.get(RobotCommand, step["id"]).connection)

    def schedule(self, **extra) -> RobotMissionSchedule:
        schedule = RobotMissionSchedule(
            name="Nightly", robot_user_id=self.robot.id, robot_username="robot-1", project_id=self.project.id,
            timezone="UTC", local_time="20:00", weekdays_json=[0], capture_point_ids_json=[], **extra)
        self.db.add(schedule)
        self.db.commit()
        return schedule

    def test_schedules_still_know_if_the_robot_is_connected(self) -> None:
        schedule = self.schedule()

        def connects():
            return len(self.db.scalars(select(RobotCommand).where(RobotCommand.kind == "connect")).all())

        self.db.add(RobotCommand(robot_user_id=self.robot.id, robot_username="robot-1", kind="connect",
                                 status="succeeded", connection="connected", created_at=self.now() - timedelta(hours=1)))
        self.db.commit()
        step = self.start().json()
        self.answer(step["id"], status="succeeded", result={})
        _queue_connect_if_needed(self.db, schedule)
        self.assertEqual(connects(), 1)  # still connected: not connected a second time
        self.db.scalars(select(RobotCommand).where(RobotCommand.kind == "connect")).one().connection = "disconnected"
        self.db.commit()
        self.start()  # a step in progress must not swallow the connect either
        _queue_connect_if_needed(self.db, schedule)
        self.assertEqual(connects(), 2)

    def test_schedules_that_order_a_payload(self) -> None:
        self.schedule(robot_meta_json={"payloads": [{"id": "gas", "outputs": []}]})
        url = "/api/robots/robot-1/payloads/{}/schedules"
        self.assertEqual(self.client.get(url.format("gas")).json(), {"names": ["Nightly"], "hidden": 0})
        self.assertEqual(self.client.get(url.format("radar")).json()["names"], [])
        self.user = self.people["stranger"]
        self.assertEqual(self.client.get(url.format("gas")).json(), {"names": [], "hidden": 1})

    def test_saving_is_written_in_the_project_activity(self) -> None:
        step = self.start("save", device=GAS).json()
        self.answer(step["id"], status="succeeded", result={"id": "gas_sensor"})
        row = self.db.scalars(select(ProjectActivity)).one()
        self.assertEqual((row.action, row.metadata_json["payload_name"]), ("robot.payload_save", "Gas sensor"))


if __name__ == "__main__":
    unittest.main()
