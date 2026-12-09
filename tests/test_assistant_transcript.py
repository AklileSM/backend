"""Fixes from a conversation on site (ASSISTANT_AGENT=all), its lines kept as they were said."""
import os
import unittest

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.models import ProjectMember, User
from app.services import robot_assistant as ra
from tests import test_assistant_agent as agent_tests
from tests.test_assistant_agent import text, tool


class SiteTranscriptTests(unittest.TestCase):
    """Borrows the all-mode set-up without re-running its tests."""

    setUp_agent = agent_tests.ScheduleAgentTests.setUp
    tearDown = agent_tests.ScheduleAgentTests.tearDown
    say = agent_tests.AllModeTests.say
    add_schedule = agent_tests.AllModeTests.add_schedule
    schedules = agent_tests.ScheduleAgentTests.schedules

    def setUp(self) -> None:
        self.setUp_agent()
        self.connected = True

    def tab(self) -> str | None:
        action = self.result.action or {}
        return action.get("tab") if action.get("type") == "open_tab" else None

    # --- "go to the history page" was answered "OK." and nothing opened -------------------------

    def test_a_tab_named_as_a_page_opens_without_the_model(self) -> None:
        for message, tab in {"go to the history page": "history", "open the progress tab": "progress",
                             "take me to the schedules page": "schedules"}.items():
            with self.subTest(message=message):
                self.state = None
                self.model.calls.clear()
                self.say(message, text("OK."))
                self.assertEqual(self.tab(), tab)
                self.assertEqual(self.model.calls, [])

    def test_a_question_about_a_tab_is_not_a_request(self) -> None:
        self.say("how do I get to the history page?", text("Open the Robot missions page and pick History."))
        self.assertIsNone(self.tab())

    def test_a_tab_and_whats_going_on_gives_the_status(self) -> None:
        reply = self.say("go to progress page and show me what's going on", tool("open_tab", tab="live"))
        self.assertEqual(self.tab(), "progress")
        self.assertTrue(reply.startswith("Opened the Progress tab. The robot is idle"), reply)
        self.assertEqual(self.model.calls, [])

    def test_the_named_tab_wins_over_one_the_rest_seems_to_ask_for(self) -> None:
        # On site the model took "show me …" as the Live map and the Progress tab was only offered.
        reply = self.say("go to the progress page and show me where the robot is", tool("open_tab", tab="live"),
                         text(""))
        self.assertEqual(self.tab(), "progress")
        self.assertEqual(reply, 'Opened the Progress tab. Say "open the Live map tab" when you want it.')

    def test_the_rest_of_a_tab_request_still_goes_through(self) -> None:
        reply = self.say("open the history tab and tell me a joke", text("Why did the robot cross the site?"))
        self.assertEqual(self.tab(), "history")
        self.assertEqual(reply, "Opened the History tab. Why did the robot cross the site?")

    # --- "delete that and go to the history tab": the tab was dropped ---------------------------

    def test_a_delete_with_a_tab_asks_and_opens_the_tab(self) -> None:
        self.add_schedule("College demo free")
        reply = self.say("OK delete that and go to the history tab",
                         tool("manage_schedule", action="delete", schedule="College demo free"))
        self.assertEqual(self.tab(), "history")
        self.assertIn('Delete the schedule "College demo free"?', reply)
        self.assertEqual(len(self.schedules()), 1)

    def test_confirming_with_a_tab_deletes_and_offers_the_tab(self) -> None:
        self.add_schedule("College demo free")
        self.say("delete the college demo free schedule",
                 tool("manage_schedule", action="delete", schedule="College demo free"))
        reply = self.say("yes delete it I am sure and go to the history page")
        self.assertEqual(self.schedules(), [])
        self.assertEqual(reply, 'Deleted "College demo free". Say "open the History tab" when you want it.')
        self.assertNotIn("Opened", reply)  # it never claims a tab it didn't open

    # --- "is that the only robot authenticated to my project?" -> "I don't know." ---------------

    def test_the_model_knows_the_projects_robots(self) -> None:
        other = User(username="go2w_002", password_hash="x", is_robot=True)
        self.db.add(other)
        self.db.flush()
        self.db.add(ProjectMember(project_id=self.project.id, user_id=other.id, role="editor"))
        self.db.commit()
        self.say("is that the only robot authenticated to my project?", text("No, there's also go2w_002."))
        facts = self.model.calls[-1][0]["content"]
        self.assertIn("Robots added to this project (2): go2w_002, robot-1 (the one this chat uses).", facts)

    # --- "Monday Tuesday and Sunday … everyday": every day was used, then quietly switched back ---

    CLASH = ("create a schedule for Monday Tuesday and Sunday and college demo free and then run its only for "
             "pictures on midnight everyday")

    def test_days_and_every_day_together_are_asked_about(self) -> None:
        self.say(self.CLASH,
                 tool("set_fields", name="college demo free", time="00:00", weekdays=["Monday", "Tuesday", "Sunday"]),
                 tool("set_fields", weekdays=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
                                              "Sunday"]),
                 text("Monday, Tuesday and Sunday, or every day?"))
        self.assertEqual(self.state["draft"]["weekdays"], [])  # neither reading is kept
        problems = self.model.tool_results()[-1]["problems"]
        self.assertIn("Ask which days they want: Monday, Tuesday and Sunday, or every day.", problems[-1])
        self.say("just those three days", tool("set_fields", weekdays=["Monday", "Tuesday", "Sunday"]),
                 text("Which waypoints?"))
        self.assertEqual(self.state["draft"]["weekdays"], [0, 1, 6])

    def test_the_days_question_is_asked_even_when_the_model_skips_it(self) -> None:
        reply = self.say(self.CLASH,
                         tool("set_fields", name="college demo free", time="00:00",
                              weekdays=["Monday", "Tuesday", "Sunday"], capture=["image"]),
                         text("Which waypoints should it visit?"))
        self.assertTrue(reply.endswith("Should it run on Monday, Tuesday and Sunday, or every day?"), reply)
        self.assertEqual(self.state["draft"]["weekdays"], [])

    def test_a_message_naming_no_days_keeps_the_days(self) -> None:
        self.say("make a schedule called college demo free at midnight every day, photos",
                 tool("set_fields", name="college demo free", time="00:00", weekdays=["every day"], capture=["image"]),
                 text("Which waypoints?"))
        self.assertEqual(self.state["draft"]["weekdays"], list(range(7)))
        self.say("ok let's do room on them",
                 tool("set_fields", waypoints=["room1"], weekdays=["Monday", "Tuesday", "Sunday"]),
                 text("Got it."))
        self.assertEqual(len(self.state["draft"]["waypoints"]), 1)  # the waypoint still went in
        self.assertEqual(self.state["draft"]["weekdays"], list(range(7)))

    def test_changing_the_days_still_works(self) -> None:
        self.say("make a schedule called demo at midnight every day, photos",
                 tool("set_fields", name="demo", time="00:00", weekdays=["every day"], capture=["image"]),
                 text("Which waypoints?"))
        self.say("actually only on Monday and Friday", tool("set_fields", weekdays=["Monday", "Friday"]), text("OK."))
        self.assertEqual(self.state["draft"]["weekdays"], [0, 4])
        self.say("make it every day instead of Monday", tool("set_fields", weekdays=["every day"]), text("OK."))
        self.assertEqual(self.state["draft"]["weekdays"], list(range(7)))

    def test_named_days_every_evening_mean_those_days(self) -> None:
        self.assertEqual(ra.parse_weekdays("Monday and Friday every evening"), [0, 4])
        self.assertEqual(ra.parse_weekdays("every evening"), list(range(7)))
        self.assertIsNone(ra.weekday_clash("every day except Sunday"))
        self.assertEqual(ra.weekday_clash(self.CLASH), [0, 1, 6])


if __name__ == "__main__":
    unittest.main()
