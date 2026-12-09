"""The assistant on every page of the app: "open the files page", and the robot tools from anywhere."""
import os
import unittest
from datetime import date

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.database import Base
from app.models import Project, ProjectMember, RobotCapturePoint, RobotMission, User
from app.services.robot_assistant import handle_message
from tests.test_assistant_agent import ScriptedModel, text, tool


class PageTests(unittest.TestCase):
    """Rule mode (ASSISTANT_AGENT=off): opening pages is coded, so it works without any model."""

    mode = "off"

    def setUp(self) -> None:
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine, expire_on_commit=False)
        self.operator = User(username="operator", password_hash="x", is_admin=True)
        self.member = User(username="member", password_hash="x", is_admin=False)
        self.robot = User(username="robot-1", password_hash="x", is_robot=True)
        self.project = Project(name="Demo", slug="demo")
        self.other_project = Project(name="Annex", slug="annex")
        self.db.add_all([self.operator, self.member, self.robot, self.project, self.other_project])
        self.db.flush()
        for project in (self.project, self.other_project):
            self.db.add(ProjectMember(project_id=project.id, user_id=self.robot.id, role="editor"))
        for name in ["room1", "lobby", "kitchen"]:
            self.db.add(RobotCapturePoint(project_id=self.project.id, name=name, map_x=0.0, map_y=0.0))
        self.db.commit()
        self.model = ScriptedModel()
        self.user = self.operator
        self.state = None
        self.result = None
        self.page: str | None = "compare"
        self.project_slug = "demo"
        self.connected = True

    def tearDown(self) -> None:
        self.db.close()
        self.engine.dispose()

    def say(self, message: str, *script: dict | None) -> str:
        self.model.script = list(script)
        self.result = handle_message(
            db=self.db, user=self.user, project_slug=self.project_slug, robot_id="robot-1", message=message,
            state=self.state, timezone="Asia/Dubai", robot_connected=self.connected, voice=False,
            parser=lambda _message, _question: {"intent": "unknown"}, chatter=lambda *_args: None,
            agent_model=self.model if self.mode != "off" else None, agent_mode=self.mode, page=self.page,
            view_room=getattr(self, "view_room", None), view_date=getattr(self, "view_date", None),
        )
        self.state = self.result.state
        return self.result.reply

    def add_point(self, name: str) -> None:
        self.db.add(RobotCapturePoint(project_id=self.project.id, name=name, map_x=0.0, map_y=0.0))
        self.db.commit()

    def missions(self) -> list[RobotMission]:
        return list(self.db.scalars(select(RobotMission)).all())

    def add_running_mission(self) -> RobotMission:
        mission = RobotMission(
            robot_user_id=self.robot.id, robot_username=self.robot.username, project_id=self.project.id,
            requested_by_user_id=self.operator.id, status="running", capture_mode="panorama",
            capture_date=date(2026, 12, 8), waypoints_json=[{"name": "room1"}],
        )
        self.db.add(mission)
        self.db.commit()
        return mission

    # --- opening pages ---------------------------------------------------------------------

    def test_pages_open_by_name(self) -> None:
        cases = {
            "open the files page": "files",
            "take me to the compare view": "compare",
            "show me the room explorer": "room_explorer",
            "open the project home page": "home",
            "take me to the robot missions page": "robots",
            "can you open my profile?": "profile",
            "open the admin panel": "admin",
        }
        self.page = "other"
        for message, page in cases.items():
            with self.subTest(message=message):
                self.say(message)
                self.assertEqual(self.result.action, {"type": "open_page", "page": page})
                self.assertTrue(self.result.reply.startswith("Opened the "), self.result.reply)
        self.assertEqual(self.missions(), [])
        self.assertEqual(self.model.calls, [])

    def test_words_that_mean_something_else_need_page(self) -> None:
        # "home" and "robot" are things the robot does or is, not pages, unless "page" says so.
        for message in ["go to the home", "show me the robot", "how do I open the files page?"]:
            with self.subTest(message=message):
                self.say(message, text("OK."))
                self.assertNotEqual((self.result.action or {}).get("type"), "open_page")

    def test_the_page_they_are_on_is_not_opened_again(self) -> None:
        self.page = "files"
        self.assertEqual(self.say("open the files page"), "You're on the Files page already.")
        self.assertIsNone(self.result.action)

    def test_only_admins_open_the_admin_panel(self) -> None:
        self.user = self.member
        self.assertEqual(self.say("open the admin panel"), "Only admins can open the Admin panel.")
        self.assertIsNone(self.result.action)

    # --- a page that is also a waypoint ----------------------------------------------------

    def test_a_name_that_is_both_is_asked_about(self) -> None:
        self.add_point("files")
        reply = self.say("go to the files")
        self.assertEqual(reply, 'Do you mean the Files page, or should the robot go to the files waypoint? '
                                'Say "open the Files page" or "send the robot to files".')
        self.assertIsNone(self.result.action)
        self.assertEqual(self.missions(), [])
        self.assertEqual(self.model.calls, [])

    def test_saying_page_settles_it(self) -> None:
        self.add_point("files")
        self.say("open the Files page")
        self.assertEqual(self.result.action, {"type": "open_page", "page": "files"})

    def test_robot_words_make_it_a_trip(self) -> None:
        self.add_point("files")
        self.say("go to the files and take a photo", tool("start_trip", waypoints=["files"], capture=["image"]))
        self.assertNotEqual((self.result.action or {}).get("type"), "open_page")
        self.assertNotIn("Do you mean", self.result.reply)

    # --- compound requests -----------------------------------------------------------------

    def test_page_and_a_robot_request_do_both_when_only_one_acts(self) -> None:
        # Connected already: "connect" says so and does nothing, so the page opens.
        reply = self.say("open the files page and connect the robot", tool("connect_robot"))
        self.assertEqual(self.result.action, {"type": "open_page", "page": "files"})
        self.assertTrue(reply.startswith("Opened the Files page. "), reply)

    def test_the_robot_action_wins_when_both_act(self) -> None:
        self.connected = False
        reply = self.say("open the files page and connect the robot", tool("connect_robot"))
        self.assertEqual(self.result.action["type"], "robot_connecting")
        self.assertIn('Say "open the Files page" when you want it.', reply)

    # --- the robot from any page -----------------------------------------------------------

    def test_stop_works_from_any_page_and_project(self) -> None:
        # The chat may be on another project's page; stop goes to the robot, whatever it's running.
        mission = self.add_running_mission()
        self.page, self.project_slug = "files", "annex"
        self.say("stop")
        self.db.refresh(mission)
        self.assertEqual(self.result.action, {"type": "mission_cancelled", "mission_id": mission.id})
        self.assertEqual(self.model.calls, [])

    def test_stop_mentioning_a_page_still_stops(self) -> None:
        mission = self.add_running_mission()
        self.say("stop and open the files page")
        self.assertEqual(self.result.action, {"type": "mission_cancelled", "mission_id": mission.id})


class AllModePageTests(PageTests):
    """ASSISTANT_AGENT=all: plain page requests still skip the model; the model can open pages too."""

    mode = "all"

    def test_the_model_can_open_a_page(self) -> None:
        self.say("where are the drawings kept?", tool("open_page", page="files"), text(""))
        self.assertEqual(self.result.action, {"type": "open_page", "page": "files"})
        self.assertEqual(self.result.reply, "Opened the Files page.")

    def test_the_model_cannot_open_the_admin_panel_for_others(self) -> None:
        self.user = self.member
        self.say("where do I manage users?", tool("open_page", page="admin"), text("Only admins can open that."))
        self.assertIn("Only admins", self.model.tool_results()[0]["error"])
        self.assertIsNone(self.result.action)

    def test_the_model_cannot_turn_a_page_into_a_trip(self) -> None:
        self.add_point("files")
        # A cancel in front keeps the coded page check out of it, so the model gets the message.
        self.say("cancel that and open the files page", tool("start_trip", waypoints=["files"]),
                 tool("open_page", page="files"), text(""))
        self.assertIn("Call open_page instead", self.model.calls[1][-1]["content"])
        self.assertEqual(self.missions(), [])
        self.assertEqual(self.result.action, {"type": "open_page", "page": "files"})

    def test_the_model_knows_the_page(self) -> None:
        self.say("hello", text("Hi."))
        self.assertIn("The user is looking at the Compare view.", self.model.calls[-1][0]["content"])

    def test_a_draft_survives_opening_a_page(self) -> None:
        self.say("create a schedule called sketch", tool("set_fields", name="sketch"), text("Which waypoints?"))
        draft = dict(self.state["draft"])
        self.say("open the files page")
        self.assertEqual(self.result.action, {"type": "open_page", "page": "files"})
        self.assertEqual(self.state["draft"], draft)


if __name__ == "__main__":
    unittest.main()
