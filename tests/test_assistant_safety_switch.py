"""The robot assistant and the per-mission PPE safety check (BPMN 11: "safety check on/off" on a trip or a
schedule). The switch is only set when the user asks for it, needs 360° photos, and changing it on a saved
schedule keeps the schedule's other settings."""
import os
import unittest

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.database import Base
from app.models import Project, ProjectMember, RobotCapturePoint, RobotMission, RobotMissionSchedule, User
from app.services.robot_assistant import detect_safety, handle_message


def tool(tool_name: str, /, **args) -> dict:
    return {"content": "", "tool_calls": [{"function": {"name": tool_name, "arguments": args}}]}


def text(reply: str) -> dict:
    return {"content": reply}


class DetectSafetyTests(unittest.TestCase):
    def test_asked_for(self) -> None:
        for said in ("go to room1, photo, with a safety check", "and do a PPE check", "check for hard hats too",
                     "run a safety inspection", "checking the hi-vis"):
            with self.subTest(said=said):
                self.assertIs(detect_safety(said), True)

    def test_said_without(self) -> None:
        for said in ("without the safety check", "no safety check please", "skip the PPE check",
                     "turn off the safety check", "safety check off"):
            with self.subTest(said=said):
                self.assertIs(detect_safety(said), False)

    def test_not_mentioned(self) -> None:
        for said in ("go to room1 and take a photo", "a safety walk at 8", "make it safe"):
            with self.subTest(said=said):
                self.assertIsNone(detect_safety(said))


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine, expire_on_commit=False)
        self.operator = User(username="operator", password_hash="x", is_admin=True)
        self.robot = User(username="robot-1", password_hash="x", is_robot=True)
        self.project = Project(name="Demo", slug="demo")
        self.db.add_all([self.operator, self.robot, self.project])
        self.db.flush()
        self.db.add(ProjectMember(project_id=self.project.id, user_id=self.robot.id, role="editor"))
        self.points = {}
        for name in ["room1", "room2", "lobby"]:
            point = RobotCapturePoint(project_id=self.project.id, name=name, map_x=0.0, map_y=0.0)
            self.db.add(point)
            self.db.flush()
            self.points[name] = point
        self.db.commit()
        self.state = None
        self.readings: dict[str, dict] = {}

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()

    def parser(self, message: str, _question):
        reading = {"intent": "answer", "waypoints": [], "time": None, "weekdays": [], "name": None, "yes_no": None}
        reading.update(self.readings.get(message, {"intent": "unknown"}))
        return reading

    def say(self, message: str) -> str:
        result = handle_message(
            db=self.db, user=self.operator, project_slug="demo", robot_id="robot-1", message=message,
            state=self.state, timezone="Asia/Dubai", robot_connected=True, voice=False,
            history=[{"role": "user", "text": "earlier message"}], parser=self.parser, chatter=lambda *_a: None,
        )
        self.state, self.action = result.state, result.action
        return result.reply

    def missions(self) -> list[RobotMission]:
        return list(self.db.scalars(select(RobotMission)).all())

    def schedules(self) -> list[RobotMissionSchedule]:
        return list(self.db.scalars(select(RobotMissionSchedule)).all())

    def make_schedule(self, name: str, capture: list[str], mode: str = "panorama", **meta) -> RobotMissionSchedule:
        schedule = RobotMissionSchedule(
            name=name, robot_user_id=self.robot.id, robot_username=self.robot.username, project_id=self.project.id,
            requested_by_user_id=self.operator.id, enabled=True, timezone="Asia/Dubai", local_time="19:00",
            weekdays_json=list(range(7)), capture_point_ids_json=[self.points["room1"].id], capture_mode=mode,
            retry_policy_json={}, robot_meta_json={"capture_outputs": capture, "trigger": "web", **meta},
            busy_policy="skip", auto_connect=True, max_lateness_minutes=30,
        )
        self.db.add(schedule)
        self.db.commit()
        return schedule


class RuleAssistantTests(_Base):
    def test_trip_with_the_safety_check(self) -> None:
        message = "go to room1 and take a photo with the safety check"
        self.readings = {message: {"intent": "go_to", "waypoints": ["room1"]}}
        self.assertEqual(self.say(message), "Going to room1 and capturing a 360° image, with the safety check.")
        [mission] = self.missions()
        self.assertIs(mission.robot_meta_json["safety_check"], True)

    def test_trip_without_it_has_no_switch(self) -> None:
        message = "go to room1 and take a photo"
        self.readings = {message: {"intent": "go_to", "waypoints": ["room1"]}}
        self.say(message)
        [mission] = self.missions()
        self.assertNotIn("safety_check", mission.robot_meta_json)

    def test_safety_check_on_a_scan_only_trip_is_explained_not_refused(self) -> None:
        message = "go to room2, point cloud, with a safety check"
        self.readings = {message: {"intent": "go_to", "waypoints": ["room2"]}}
        reply = self.say(message)
        self.assertEqual(reply, "Going to room2 and capturing a point cloud. "
                                "The safety check needs 360° photos, so it's off for this one.")
        [mission] = self.missions()
        self.assertNotIn("safety_check", mission.robot_meta_json)

    def test_safety_check_said_while_answering_is_kept(self) -> None:
        self.readings = {"go to room1": {"intent": "go_to", "waypoints": ["room1"]}}
        self.say("go to room1")
        self.assertEqual(self.say("photos, and do a PPE check"),
                         "Going to room1 and capturing a 360° image, with the safety check.")
        self.assertIs(self.missions()[0].robot_meta_json["safety_check"], True)

    def test_schedule_with_the_safety_check(self) -> None:
        message = "create a schedule called morning sweep for room1 at 8am every day with a safety check"
        self.readings = {message: {"intent": "create_schedule", "name": "morning sweep", "waypoints": ["room1"],
                                   "time": "08:00", "weekdays": list(range(7))}}
        self.say(message)
        reply = self.say("images")
        self.assertIn("capturing 360° images, with the safety check.", reply)
        [schedule] = self.schedules()
        self.assertIs(schedule.robot_meta_json["safety_check"], True)

    def test_a_schedule_named_ppe_is_not_a_request(self) -> None:
        message = "create a schedule called PPE check for room1 at 8am every day"
        self.readings = {message: {"intent": "create_schedule", "name": "PPE check", "waypoints": ["room1"],
                                   "time": "08:00", "weekdays": list(range(7))}}
        self.say(message)
        self.say("images")
        [schedule] = self.schedules()
        self.assertNotIn("safety_check", schedule.robot_meta_json)

    def test_switch_a_saved_schedule_on_and_off(self) -> None:
        schedule = self.make_schedule("Morning sweep", ["image"])
        reply = self.say("turn on the safety check for the morning sweep schedule")
        self.assertEqual(reply, 'Turned on the safety check for "Morning sweep". '
                                "Its 360° photos will be checked for hard hats and hi-vis.")
        self.db.refresh(schedule)
        self.assertEqual(schedule.robot_meta_json,
                         {"capture_outputs": ["image"], "trigger": "web", "safety_check": True})
        self.assertTrue(schedule.enabled)   # switching the check never pauses or resumes the schedule
        self.assertEqual(self.say("turn on the safety check for the morning sweep schedule"),
                         'The safety check on "Morning sweep" is already on.')
        self.assertEqual(self.say("turn off the safety check for the morning sweep schedule"),
                         'Turned off the safety check for "Morning sweep".')
        self.db.refresh(schedule)
        self.assertIs(schedule.robot_meta_json["safety_check"], False)
        self.assertTrue(schedule.enabled)

    def test_scan_only_schedule_is_refused_in_words(self) -> None:
        schedule = self.make_schedule("Night scan", ["pointcloud"], mode="pointcloud")
        reply = self.say("turn on the safety check for the night scan schedule")
        self.assertIn("doesn't capture 360° photos", reply)
        self.db.refresh(schedule)
        self.assertNotIn("safety_check", schedule.robot_meta_json)

    def test_questions_and_runs_never_switch_it(self) -> None:
        schedule = self.make_schedule("Morning sweep", ["image"])
        self.say("does the morning sweep schedule have a safety check?")
        self.db.refresh(schedule)
        self.assertNotIn("safety_check", schedule.robot_meta_json)
        reply = self.say("run the morning sweep schedule now with the safety check")
        self.assertEqual(reply, 'Running "Morning sweep" now: room1.')
        self.db.refresh(schedule)
        self.assertNotIn("safety_check", schedule.robot_meta_json)

    def test_a_name_answer_is_a_name(self) -> None:
        self.readings = {"create a schedule": {"intent": "create_schedule"}}
        self.assertEqual(self.say("create a schedule"), "What should I call this schedule?")
        self.say("PPE check")
        self.assertEqual(self.state["name"], "PPE check")
        self.assertNotIn("safety_check", self.state)

    def test_pause_still_pauses(self) -> None:
        schedule = self.make_schedule("Morning sweep", ["image"], safety_check=True)
        self.assertEqual(self.say("pause the morning sweep schedule"),
                         'Paused "Morning sweep". It won\'t run until you resume it.')
        self.db.refresh(schedule)
        self.assertFalse(schedule.enabled)
        self.assertIs(schedule.robot_meta_json["safety_check"], True)


class AgentAssistantTests(_Base):
    """ASSISTANT_AGENT=all: the model passes safety_check through the tools; the code decides."""

    def setUp(self) -> None:
        super().setUp()
        self.script: list[dict] = []

    def model(self, messages, tools):
        return self.script.pop(0) if self.script else text("(script ran out)")

    def say(self, message: str, *script: dict) -> str:
        self.script = list(script)
        result = handle_message(
            db=self.db, user=self.operator, project_slug="demo", robot_id="robot-1", message=message,
            state=self.state, timezone="Asia/Dubai", robot_connected=True, voice=False,
            parser=lambda _m, _q: None, chatter=lambda *_a: None,
            agent_model=self.model, agent_mode="all", history=[],
        )
        self.state, self.action = result.state, result.action
        return result.reply

    def test_trip(self) -> None:
        reply = self.say("go to the lobby, photo, with a safety check",
                         tool("start_trip", waypoints=["lobby"], capture=["image"], safety_check=True))
        self.assertEqual(reply, "Going to lobby and capturing a 360° image, with the safety check.")
        self.assertIs(self.missions()[0].robot_meta_json["safety_check"], True)

    def test_schedule_read_back_and_created_with_the_check(self) -> None:
        reply = self.say("create a schedule called Sweep, room1 at 6pm on Monday, photos, with a safety check",
                         tool("set_fields", name="Sweep", waypoints=["room1"], time="18:00", weekdays=["Monday"],
                              capture=["image"], safety_check=True),
                         tool("propose_schedule"))
        self.assertIn("capturing 360° images, with the safety check", reply)
        reply = self.say("yes", tool("create_schedule", enable=True))
        self.assertIn("Its 360° photos will get the safety check.", reply)
        self.assertIs(self.schedules()[0].robot_meta_json["safety_check"], True)

    def test_schedule_without_it(self) -> None:
        self.say("create a schedule called Sweep, room1 at 6pm on Monday, photos",
                 tool("set_fields", name="Sweep", waypoints=["room1"], time="18:00", weekdays=["Monday"],
                      capture=["image"]),
                 tool("propose_schedule"))
        self.say("yes", tool("create_schedule", enable=True))
        self.assertNotIn("safety_check", self.schedules()[0].robot_meta_json)

    def test_manage_schedule_switches_it(self) -> None:
        schedule = self.make_schedule("Morning sweep", ["image"])
        reply = self.say("turn on the safety check on morning sweep",
                         tool("manage_schedule", action="safety_on", schedule="Morning sweep"))
        self.assertIn('Turned on the safety check for "Morning sweep"', reply)
        self.db.refresh(schedule)
        self.assertIs(schedule.robot_meta_json["safety_check"], True)
        self.assertEqual(schedule.robot_meta_json["capture_outputs"], ["image"])


if __name__ == "__main__":
    unittest.main()
