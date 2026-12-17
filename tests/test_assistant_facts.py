"""Questions the assistant used to answer with "I don't know": what it can look up now, when it is
told, who may hear it, and what happens when the model still has no answer."""
import os
import unittest
from datetime import date, datetime, timedelta

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.models import (
    FileAsset, Measurement, ProjectActivity, ProjectMember, Report, RobotMission, RobotMissionSchedule,
    RobotMissionStep, Room,
)
from app.services import assistant_agent, assistant_facts
from tests import test_assistant_pages as page_tests
from tests.test_assistant_agent import text, tool

TODAY = date(2026, 12, 16)  # a Wednesday
NOW = datetime(2026, 12, 16, 13, 30)  # 17:30 in Dubai


class FactTests(unittest.TestCase):
    """mode 'all'. Borrows the page tests' set-up without re-running their tests."""

    mode = "all"
    setUp_pages = page_tests.PageTests.setUp
    tearDown = page_tests.PageTests.tearDown
    say = page_tests.PageTests.say
    missions = page_tests.PageTests.missions

    def setUp(self) -> None:
        self.setUp_pages()
        self.page = "files"
        self.project.location = "Saadiyat Island"
        self.project.owner_id = self.operator.id
        self.db.add(ProjectMember(project_id=self.project.id, user_id=self.member.id, role="editor"))
        self.rooms = {}
        for number in (1, 2):
            self.rooms[number] = Room(project_id=self.project.id, name=f"Room {number}", slug=f"room-{number}",
                                      sort_order=number)
            self.db.add(self.rooms[number])
        self.db.flush()
        self.file = FileAsset(
            room_id=self.rooms[2].id, media_type="image", capture_date=date(2026, 12, 15), original_name="a.jpg",
            display_name="room2-001.jpg", bucket_name="files", object_name="a.jpg",
            metadata_json={"uploaded_by_username": "member"}, created_at=NOW - timedelta(days=1))
        self.db.add(self.file)
        self.db.commit()

    def lines(self, user=None, now: datetime = NOW, today: date = TODAY) -> str:
        return "\n".join(assistant_facts.project_lines(self.db, self.project, user or self.operator, "Asia/Dubai",
                                                       today, now))

    def add_schedule(self, name: str = "Night patrol", **values) -> None:
        self.db.add(RobotMissionSchedule(**{**dict(
            name=name, robot_user_id=self.robot.id, robot_username="robot-1", project_id=self.project.id,
            requested_by_user_id=self.member.id, enabled=True, timezone="Asia/Dubai", local_time="21:00",
            weekdays_json=[0, 1, 2, 3, 4], capture_point_ids_json=[]), **values}))
        self.db.commit()

    def add_trip(self, when: datetime, status: str, stops: list[tuple[str, str, str | None]], project=None) -> None:
        mission = RobotMission(robot_user_id=self.robot.id, robot_username="robot-1",
                               project_id=(project or self.project).id, requested_by_user_id=self.member.id,
                               status=status, capture_date=when.date(), waypoints_json=[], created_at=when, started_at=when)
        self.db.add(mission)
        self.db.flush()
        for index, (name, state, error) in enumerate(stops):
            self.db.add(RobotMissionStep(mission_id=mission.id, sequence_index=index, waypoint_name=name, status=state,
                                         error_message=error))
        self.db.commit()

    # --- what is looked up -------------------------------------------------------------------------

    def test_the_time_is_the_persons_own(self) -> None:
        self.assertIn("It is now 17:30 on Wednesday 16 December 2026", self.lines())

    def test_the_next_run_is_worked_out(self) -> None:
        # On the live model, "when is the next scheduled run?" on a Wednesday was answered "Monday".
        self.add_schedule()
        self.assertIn("Next scheduled runs, soonest first: Night patrol today at 21:00.", self.lines())
        after = datetime(2026, 12, 16, 17, 30)  # 21:30 in Dubai: tonight's has gone
        self.assertIn("Night patrol tomorrow at 21:00", self.lines(now=after))

    def test_a_schedule_that_is_off_has_no_next_run(self) -> None:
        self.add_schedule(enabled=False)
        self.assertIn("none, no schedule is switched on", self.lines())

    def test_trips_say_when_where_how_and_who(self) -> None:
        self.add_trip(NOW - timedelta(days=1), "succeeded", [("lobby", "succeeded", None), ("kitchen", "succeeded", None)])
        self.add_trip(NOW - timedelta(hours=2), "failed", [("room1", "failed", "path blocked")])
        self.add_trip(NOW, "succeeded", [("secret", "succeeded", None)], project=self.other_project)
        said = self.lines()
        self.assertIn("yesterday at 17:30: lobby, kitchen, finished, sent by member", said)
        self.assertIn("today at 15:30: room1, failed, problem at room1: path blocked, sent by member", said)
        self.assertIn("today no files, 1 robot trip;", said)
        self.assertIn("yesterday 1 image, 1 robot trip;", said)
        self.assertNotIn("secret", said)  # another project's trip

    def test_people_rooms_uploads_and_place(self) -> None:
        said = self.lines()
        self.assertIn("People on the project: operator (owner), member (editor).", said)
        self.assertNotIn("robot-1 (editor)", said)
        self.assertIn("Rooms (2), which are not waypoints: Room 1, Room 2.", said)
        self.assertIn("Rooms with no captures yet: Room 1.", said)
        self.assertIn("room2-001.jpg in Room 2, captured 15 December 2026, added yesterday at 17:30 by member", said)
        self.assertIn("Project location: Saadiyat Island.", said)

    def test_reports_readings_and_activity(self) -> None:
        self.db.add(Report(file_id=self.file.id, label="Crack in wall", created_by=self.operator.id, created_at=NOW))
        self.db.add(Report(file_id=self.file.id, label="Not theirs", created_by=self.member.id, created_at=NOW))
        for value, hours in ((21.5, 1), (19.0, 30)):
            self.db.add(Measurement(project_id=self.project.id, waypoint_name="kitchen", waypoint_key="k",
                                    name="temperature_avg", value=value, unit="°C", captured_at=NOW - timedelta(hours=hours)))
        self.db.add(ProjectActivity(project_id=self.project.id, username="operator", action="annotation.create",
                                    metadata_json={"file_name": "room2-001.jpg", "room_name": "Room 2"}, created_at=NOW))
        self.db.add(ProjectActivity(project_id=self.project.id, username="operator", action="something.new",
                                    metadata_json={}, created_at=NOW))
        self.db.commit()
        said = self.lines()
        self.assertIn("Published reports: 2 in the project, 1 by the user, latest Crack in wall (Room 2), today at 17:30.", said)
        self.assertIn("kitchen temperature avg 21.5 °C (today at 16:30)", said)
        self.assertNotIn("19", said.split("readings")[1].split("\n")[0])  # only the latest value
        self.assertIn("today at 17:30 operator annotated room2-001.jpg in Room 2", said)
        self.assertNotIn("something.new", said)

    def test_an_empty_project_is_said_plainly(self) -> None:
        said = "\n".join(assistant_facts.project_lines(self.db, self.other_project, self.operator, "nowhere/else", TODAY, NOW))
        for words in ("People on the project: none added yet", "Rooms (0)", "none yet", "It is now 13:30"):
            self.assertIn(words, said)

    def test_people_outside_the_project_hear_nothing_about_it(self) -> None:
        self.db.delete(self.db.get(ProjectMember, (self.project.id, self.member.id)))
        self.db.commit()
        said = self.lines(user=self.member)
        self.assertIn("It is now 17:30", said)
        self.assertIn("no access", said)
        for private in ("operator", "room2-001", "Room 1", "Saadiyat"):
            self.assertNotIn(private, said)

    def test_viewers_hear_no_names_of_who_did_what(self) -> None:
        # As in the app, where the activity feed is for editors and owners.
        self.db.get(ProjectMember, (self.project.id, self.member.id)).role = "viewer"
        self.add_schedule(requested_by_user_id=self.operator.id)
        self.add_trip(NOW, "succeeded", [("lobby", "succeeded", None)])
        said = self.lines(user=self.member)
        self.assertIn("lobby, finished", said)
        self.assertIn("the user is a viewer", said)
        for names in ("sent by", "by member", "by operator", "Schedules were created"):
            self.assertNotIn(names, said)

    def test_how_to_steps_fit_the_question(self) -> None:
        for message, words in {
            "how do I upload files?": '"Upload"', "where can I add a waypoint": '"New point"',
            "how do I make a report?": '"Publish PDF"', "how do I invite someone to the project?": '"Members"',
            "how do I compare two dates?": '"Compare"', "how can I change my password": "Forgot password?",
            "can I rename a file?": "can't be renamed", "what's the robot's battery level?": "battery level",
            "how far along is the project?": "percent-complete", "where is the robot right now?": "Live map",
            "what can you do?": "What you can do",
        }.items():
            with self.subTest(message=message):
                lines = assistant_facts.how_to_lines(message)
                self.assertIn(words, " ".join(lines))
                self.assertLessEqual(len(lines), 5)
        self.assertEqual(assistant_facts.how_to_lines("who is on this project?"), [])
        self.assertGreater(len(assistant_facts.how_to_lines("hm", everything=True)), 20)

    # --- when the model is told ----------------------------------------------------------------------

    def system_prompt(self, call: int = -1) -> str:
        return self.model.calls[call][0]["content"]

    def test_questions_come_with_the_facts(self) -> None:
        for message in ("what time is it?", "who uploaded the latest photos", "hey, do you know who is on this project?",
                        "can you tell me when the next run is", "why did the last capture fail?", "any news from today?",
                        "ok so when did the robot last go out"):
            with self.subTest(message=message):
                self.state = None
                self.say(message, text("Here you go."))
                self.assertIn("People on the project:", self.system_prompt())

    def test_requests_and_drafts_do_not(self) -> None:
        # Facts beside a request changed how the model read it: trips stopped being trips.
        for message in ("go to the kitchen and take a photo", "can you stop by the lobby and take a photo?",
                        "pause the night patrol", "scan it", "create a schedule called sketch",
                        "can the robot go to the lobby and scan it"):
            with self.subTest(message=message):
                self.state = None
                self.say(message, text("OK."))
                self.assertFalse(self.model.calls and "People on the project:" in self.system_prompt())
        self.state = None
        self.say("create a schedule called sketch", tool("set_fields", name="sketch"), text("Which waypoints?"))
        self.say("what time is good?", text("Morning is best. Which waypoints?"))
        self.assertNotIn("People on the project:", self.system_prompt())

    # --- "I don't know" ---------------------------------------------------------------------------

    def test_i_dont_know_gets_a_second_look(self) -> None:
        reply = self.say("battery?", text("I don't know."),
                         text("SiteScope doesn't show the battery level, but the robot is connected and idle."))
        self.assertEqual(reply, "SiteScope doesn't show the battery level, but the robot is connected and idle.")
        self.assertEqual(len(self.model.calls), 2)
        self.assertIn("People on the project:", self.system_prompt())  # everything, whatever was asked

    def test_a_second_dead_end_is_never_shown(self) -> None:
        for second in (text("I don't know."), text("I'm not sure."), text(""), None,
                       text("I've sent the robot to the kitchen.")):
            with self.subTest(second=second):
                self.state = None
                self.assertEqual(self.say("battery?", text("I don't know."), second), assistant_agent.NOT_IN_SITESCOPE)
        self.assertEqual(self.missions(), [])

    def test_good_answers_take_one_call(self) -> None:
        for reply in ("It's 17:30.", "I'm not sure what you mean. Which room?", "SiteScope doesn't show that."):
            with self.subTest(reply=reply):
                self.state = None
                self.assertEqual(self.say("what time is it?", text(reply)), reply)
                self.assertEqual(len(self.model.calls), 1)
                self.model.calls.clear()

    def test_a_draft_keeps_its_question_after_a_second_look(self) -> None:
        self.say("create a schedule called sketch", tool("set_fields", name="sketch"), text("Which waypoints?"))
        reply = self.say("who is on this project?", text("I don't know."), text("operator and member are. Anyone else?"))
        self.assertEqual(reply, "operator and member are. Which waypoints should it visit, in order?")
        self.assertEqual(self.result.draft["name"], "Sketch")

    def test_dead_ends(self) -> None:
        for reply in ("I don't know.", "I’m not sure how to upload files.", "I don't have access to the weather.",
                      "Sorry, I do not have that information.", "I can't see who uploaded it.",
                      "I'm not able to tell from here.", "I don't have a tool to delete files."):
            self.assertTrue(assistant_facts.is_dead_end(reply), reply)
        for reply in ("It's 5.", "There's no waypoint called roof.", "I can't find a schedule called roof check.",
                      "SiteScope doesn't show the battery level.", "I'm not sure which room you mean."):
            self.assertFalse(assistant_facts.is_dead_end(reply), reply)


if __name__ == "__main__":
    unittest.main()
