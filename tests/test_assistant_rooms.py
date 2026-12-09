"""Opening one room of the project from the chat: "open room 2" shows it in the Room explorer."""
import os
import unittest

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.models import Room
from tests.test_assistant_agent import text, tool
from tests import test_assistant_pages as page_tests


class RoomTests(unittest.TestCase):
    """Rule mode (ASSISTANT_AGENT=off). Borrows the page tests' set-up without re-running their tests."""

    mode = "off"
    setUp_pages = page_tests.PageTests.setUp
    tearDown = page_tests.PageTests.tearDown
    say = page_tests.PageTests.say
    missions = page_tests.PageTests.missions

    def setUp(self) -> None:
        self.setUp_pages()
        # As on site: rooms named "Room 1" … with slugs "room-1" …; the waypoint "room1" has no room.
        for number in (1, 2, 3, 10):
            self.db.add(Room(project_id=self.project.id, name=f"Room {number}", slug=f"room-{number}",
                             sort_order=number))
        self.db.commit()
        self.page = "files"

    def opened_room(self) -> str | None:
        action = self.result.action or {}
        if action.get("type") == "open_page" and action.get("page") == "room_explorer":
            return action.get("room")
        return None

    # --- the two sentences from the site, as speech recognition wrote them ----------------------

    def test_misheard_room_two_opens_room_two(self) -> None:
        self.say("Open the room to File Explorer")
        self.assertEqual(self.opened_room(), "room-2")
        self.assertEqual(self.result.reply, "Opened Room 2 in the Room explorer.")

    def test_files_page_for_a_room_opens_that_room(self) -> None:
        self.say("Said open the fans page for room 2")
        self.assertEqual(self.opened_room(), "room-2")
        self.assertEqual(self.missions(), [])

    # --- naming rooms ---------------------------------------------------------------------------

    def test_rooms_open_by_name_slug_or_number_word(self) -> None:
        cases = {
            "open room 1": "room-1",
            "open room 10": "room-10",
            "show me room three": "room-3",
            "open room-2": "room-2",
            "can you open the files for room 2?": "room-2",
            "open the files page for room 3": "room-3",
            "bring up room 2 in the room explorer": "room-2",
        }
        for message, room in cases.items():
            with self.subTest(message=message):
                self.state = None
                self.say(message)
                self.assertEqual(self.opened_room(), room)

    def test_two_rooms_named_are_asked_about(self) -> None:
        reply = self.say("open room 2 and room 3")
        self.assertIsNone(self.result.action)
        self.assertEqual(reply, "Which room should I open: Room 2 or Room 3?")

    def test_pages_without_a_room_still_open_the_page(self) -> None:
        self.say("open the files page")
        self.assertIsNone(self.result.action)  # on the Files page already
        self.say("open the room explorer")
        self.assertEqual(self.result.action, {"type": "open_page", "page": "room_explorer"})

    def test_a_question_about_a_room_is_not_a_request(self) -> None:
        self.say("how do I open room 2?")
        self.assertIsNone(self.opened_room())

    # --- the robot never moves on a guess -------------------------------------------------------

    def test_looking_at_photos_of_a_room_starts_nothing(self) -> None:
        self.say("show me the photos from room 2")
        self.assertEqual(self.opened_room(), "room-2")
        self.assertEqual(self.missions(), [])

    def test_go_to_a_room_the_robot_could_visit_is_left_to_the_robot(self) -> None:
        # There's a waypoint called room1: "go to room 1" stays a trip, which asks before it moves.
        self.say("go to room 1", tool("start_trip", waypoints=["room1"]))
        self.assertIsNone(self.opened_room())
        self.assertEqual(self.missions(), [])

    def test_go_to_a_room_the_robot_cant_visit_opens_it(self) -> None:
        self.say("take me to room 3")
        self.assertEqual(self.opened_room(), "room-3")

    def test_sending_the_robot_is_left_to_the_robot(self) -> None:
        self.say("send the robot to room 1")
        self.assertIsNone(self.opened_room())

    def test_go_to_a_room_on_the_robot_page_is_left_to_the_robot(self) -> None:
        self.page = "robots"
        self.say("go to room 1")
        self.assertIsNone(self.opened_room())

    def ask_for_a_trip(self) -> str:
        """Starts a trip the robot then asks about (what to capture); the script is for all mode."""
        self.page = "compare"
        self.say("send the robot to the kitchen", tool("start_trip", waypoints=["kitchen"]))
        question = self.state and (self.state.get("reask") or self.state.get("question"))
        self.assertTrue(question)
        return question

    def test_an_open_question_keeps_its_answer(self) -> None:
        self.ask_for_a_trip()
        self.say("go to room 1")  # an answer to the robot's question, not a page
        self.assertIsNone(self.opened_room())

    def test_opening_a_room_keeps_the_question_open(self) -> None:
        question = self.ask_for_a_trip()
        reply = self.say("open room 2")
        self.assertEqual(self.opened_room(), "room-2")
        self.assertIn(question, reply)
        self.assertEqual(self.missions(), [])

    # --- a room and something else in one message -----------------------------------------------

    def test_the_rest_of_the_message_is_not_lost(self) -> None:
        self.connected = False
        reply = self.say("open room 2 and connect the robot", tool("connect_robot"), text(""))
        self.assertEqual((self.result.action or {}).get("type"), "robot_connecting")
        self.assertIn('Say "open Room 2" when you want it.', reply)

    def test_a_trip_after_the_room_stays_a_trip(self) -> None:
        reply = self.say("open room 2 and send the robot to the kitchen", tool("start_trip", waypoints=["kitchen"]))
        # The trip only asks (what to capture), so the room opens and the question comes with it.
        self.assertEqual(self.opened_room(), "room-2")
        self.assertIn("Opened Room 2 in the Room explorer.", reply)
        self.assertEqual(self.missions(), [])
        self.assertIn("kitchen", reply)

    def test_a_schedule_naming_a_room_is_a_schedule(self) -> None:
        self.say("create a schedule called display check at room 2 every Monday",
                 tool("set_fields", name="Display check", waypoints=["room2"], weekdays=["Monday"]),
                 text("What time?"))
        self.assertIsNone(self.opened_room())

    def test_stop_still_stops(self) -> None:
        mission = page_tests.PageTests.add_running_mission(self)
        self.say("stop and open room 2")
        self.assertEqual(self.result.action, {"type": "mission_cancelled", "mission_id": mission.id})


class AllModeRoomTests(RoomTests):
    """ASSISTANT_AGENT=all: room requests skip the model; the model can open a room too."""

    mode = "all"

    def test_the_model_can_open_a_room(self) -> None:
        self.say("what did the second room look like last week?", tool("open_page", page="room_explorer",
                                                                         room="Room 2"), text(""))
        self.assertEqual(self.opened_room(), "room-2")
        self.assertEqual(self.result.reply, "Opened Room 2 in the Room explorer.")

    def test_the_model_cannot_open_a_room_that_isnt_there(self) -> None:
        self.say("what did the attic look like?", tool("open_page", page="room_explorer", room="attic"),
                 text("There's no attic room."))
        self.assertIsNone(self.result.action)
        self.assertIn("no single room called attic", self.model.tool_results()[0]["error"])

    def test_the_model_cannot_open_a_room_for_a_trip(self) -> None:
        # Waypoint room1 and room "Room 1" both exist: with the robot asked to go, it's the waypoint.
        self.say("go to room 1 and take a photo", tool("open_page", page="room_explorer", room="room 1"),
                 text("Sorry."))
        self.assertIsNone(self.opened_room())
        self.assertIn("means the waypoint room1 for the robot", self.model.tool_results()[0]["error"])

    def test_the_model_cannot_open_a_room_for_a_bare_answer(self) -> None:
        self.say("room 1", tool("open_page", page="room_explorer", room="room 1"), text("Which one?"))
        self.assertIsNone(self.opened_room())

    def test_the_model_cannot_open_a_room_while_a_schedule_is_drafted(self) -> None:
        self.say("create a schedule called sketch", tool("set_fields", name="Sketch"), text("Where should it go?"))
        self.say("I'd like to see room 1 first", tool("open_page", page="room_explorer", room="room 1"), text("OK."))
        self.assertIsNone(self.opened_room())

    def test_rooms_are_listed_only_for_looking(self) -> None:
        # A room list beside the waypoints pulls the model away from trips and schedule answers, so
        # it only comes with a message about looking at something. "Room 1" (beside room1) never does.
        self.say("can I see what's been captured in room three lately?", text("OK."))
        facts = self.model.calls[-1][0]["content"]
        self.assertIn("Rooms to look at in the Room explorer (screens, not places the robot goes): "
                      "Room 2, Room 3, Room 10.", facts)
        for message in ("hello", "go to the kitchen and take a photo"):
            with self.subTest(message=message):
                self.state = None
                self.say(message, text("OK."))
                self.assertNotIn("Rooms to look at", self.model.calls[-1][0]["content"])


if __name__ == "__main__":
    unittest.main()
