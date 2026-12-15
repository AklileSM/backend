"""The project's files from the chat: opening the Files page on a named day, and what the model is
told when someone asks about the files. Lines from a conversation on site are kept as they were said."""
import os
import unittest
from datetime import date
from unittest import mock

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.models import FileAsset, ProjectMember, Room
from app.services import assistant_files
from app.services import robot_assistant as ra
from tests.test_assistant_agent import text, tool
from tests import test_assistant_pages as page_tests

TODAY = date(2026, 12, 9)


class FileTests(unittest.TestCase):
    """Rule mode (ASSISTANT_AGENT=off). Borrows the page tests' set-up without re-running their tests."""

    mode = "off"
    setUp_pages = page_tests.PageTests.setUp
    tearDown_pages = page_tests.PageTests.tearDown
    say = page_tests.PageTests.say
    missions = page_tests.PageTests.missions

    def setUp(self) -> None:
        self.setUp_pages()
        self.today = mock.patch.object(ra, "_today", return_value=TODAY)
        self.today.start()
        self.rooms = {}
        for number in (2, 5):
            room = Room(project_id=self.project.id, name=f"Room {number}", slug=f"room-{number}", sort_order=number)
            self.db.add(room)
            self.rooms[number] = room
        self.db.flush()
        self.add_file(5, "image", date(2026, 10, 7), "room5-20261007-001.jpg")
        self.add_file(5, "image", date(2026, 10, 7), "room5-20261007-002.jpg")
        self.add_file(5, "pointcloud", date(2026, 10, 7), "room5-20261007-003.laz")
        self.add_file(2, "image", date(2026, 11, 20), "room2-20261120-001.jpg")
        self.db.commit()
        self.page = "room_explorer"

    def tearDown(self) -> None:
        self.today.stop()
        self.tearDown_pages()

    def add_file(self, room: int, kind: str, day: date, name: str) -> None:
        self.db.add(FileAsset(room_id=self.rooms[room].id, media_type=kind, capture_date=day, original_name=name,
                              display_name=name, bucket_name="files", object_name=f"x/{name}"))

    def opened_day(self) -> str | None:
        action = self.result.action or {}
        if action.get("type") == "open_page" and action.get("page") == "files":
            return action.get("date")
        return None

    # --- the lines from the site -----------------------------------------------------------------

    def test_a_named_day_opens_the_files_page_on_it(self) -> None:
        for message in ("go to the October 7:26 dates", "go to 7th of October 2026",
                        "open the date explorer on October 7th 2026"):
            with self.subTest(message=message):
                self.state = None
                self.say(message, text("I don't know how."))
                self.assertEqual(self.opened_day(), "2026-10-07")
                self.assertEqual(self.result.reply,
                                 "Opened the Files page on 7 October 2026: 2 images and 1 point cloud.")
                self.assertEqual(self.missions(), [])

    def test_files_from_other_payloads_are_named_and_opened(self) -> None:
        day = date(2026, 12, 1)
        for kind, name in (("audio", "a.wav"), ("image360", "b.jpg"), ("other", "c.dzt"), ("other", "d.dzt")):
            self.add_file(2, kind, day, name)
        self.db.commit()
        self.say("go to 1st of December 2026", text("I don't know how."))
        self.assertEqual(self.result.reply, "Opened the Files page on 1 December 2026: 1 audio recording, "
                                            "1 360° image and 2 download-only files.")
        self.say("open the last file from December 1", text("I don't know how."))
        self.assertTrue(self.result.reply.startswith("Opened d.dzt"), self.result.reply)
        self.say("open the first image from December 1", text("I don't know how."))  # a 360° one is an image too
        self.assertTrue(self.result.reply.startswith("Opened b.jpg"), self.result.reply)

    def test_opening_a_stored_picture_needs_no_payload(self) -> None:
        self.say("open the first image in room 5 from the thermal camera", text("I don't know how."))
        self.assertEqual(self.result.action["type"], "open_file")
        self.assertNotIn("can't collect", self.result.reply)
        self.state = None
        self.say("open room 5 and take a thermal image", text("I don't know how."))
        self.assertIn("can't collect thermal images", self.result.reply)

    def test_a_day_without_captures_names_the_closest_ones(self) -> None:
        self.say("go to the 1st of November 2026", text("I don't know how."))
        self.assertIsNone(self.result.action)
        self.assertEqual(self.result.reply, "There are no captures on 1 November 2026. The closest days with "
                                            "captures are 7 October 2026 and 20 November 2026. "
                                            'Say "open 7 October 2026" to see it.')

    def test_a_day_without_a_year_is_the_latest_one_not_to_come(self) -> None:
        self.say("show me October 7", text("I don't know how."))
        self.assertEqual(self.opened_day(), "2026-10-07")

    def test_a_day_still_to_come_has_no_captures(self) -> None:
        self.say("open the files for March 3rd 2027", text("I don't know how."))
        self.assertIsNone(self.result.action)
        self.assertEqual(self.result.reply, "3 March 2027 hasn't come yet, so there are no captures for it.")

    def test_only_people_in_the_project_see_its_files(self) -> None:
        self.user = self.member
        self.say("go to 7th of October 2026", text("I don't know how."))
        self.assertIsNone(self.result.action)
        self.assertEqual(self.result.reply, "You don't have access to this project's files.")
        self.db.add(ProjectMember(project_id=self.project.id, user_id=self.member.id, role="viewer"))
        self.db.commit()
        self.say("go to 7th of October 2026", text("I don't know how."))
        self.assertEqual(self.opened_day(), "2026-10-07")

    def test_the_date_explorer_is_the_files_page(self) -> None:
        self.say("open the date explorer")
        self.assertEqual((self.result.action or {}).get("page"), "files")

    def test_a_schedule_or_a_trip_on_a_day_is_not_a_page(self) -> None:
        for message in ("create a schedule called demo on October 7", "send the robot to the kitchen on October 7"):
            with self.subTest(message=message):
                self.state = None
                self.say(message, text("OK."))
                self.assertIsNone(self.opened_day())

    def test_a_question_about_a_day_is_not_opened(self) -> None:
        self.say("are there any files on October 7?", text("Yes, 3."))
        self.assertIsNone(self.opened_day())

    # --- "open the first image" -> "I don't know how to open an image." --------------------------

    def opened_file(self) -> str | None:
        action = self.result.action or {}
        return action.get("file_id") and self.db.get(FileAsset, action["file_id"]).display_name

    def test_the_first_image_of_the_room_on_screen_opens(self) -> None:
        self.view_room = "room-5"
        self.say("open the first image", text("I don't know how."))
        self.assertEqual(self.opened_file(), "room5-20261007-001.jpg")
        self.assertEqual(self.result.action["type"], "open_file")
        self.assertEqual((self.result.action["room"], self.result.action["date"]), ("room-5", "2026-10-07"))
        self.assertEqual(self.result.reply, "Opened room5-20261007-001.jpg (Room 5, 7 October 2026).")

    def test_ordinals_and_kinds_follow_the_page(self) -> None:
        self.view_room = "room-5"
        cases = {"show me the second photo": "room5-20261007-002.jpg",
                 "open the last image": "room5-20261007-002.jpg",
                 "open the first point cloud": "room5-20261007-003.laz",
                 "open the latest file": "room5-20261007-003.laz"}
        for message, name in cases.items():
            with self.subTest(message=message):
                self.say(message, text("I don't know how."))
                self.assertEqual(self.opened_file(), name)

    def test_the_files_page_day_is_used_there(self) -> None:
        self.page, self.view_date = "files", "2026-11-20"
        self.say("open the first image", text("I don't know how."))
        self.assertEqual(self.opened_file(), "room2-20261120-001.jpg")

    def test_a_named_room_or_day_wins_over_the_screen(self) -> None:
        self.view_room = "room-2"
        self.say("open the first image in room 5", text("I don't know how."))
        self.assertEqual(self.opened_file(), "room5-20261007-001.jpg")
        # On Room 2's page, a day named means that day: Room 2 has nothing on 7 October.
        self.say("open the first image from 7 October 2026", text("I don't know how."))
        self.assertEqual(self.opened_file(), "room5-20261007-001.jpg")

    # --- a day in a trip or next to another request ---------------------------------------------

    def test_a_trip_that_mentions_a_day_is_not_a_page(self) -> None:
        for message in ("go to the kitchen today", "go to room1 on October 7", "show me today"):
            with self.subTest(message=message):
                self.state = None
                self.say(message, text("OK."))
                self.assertIsNone(self.opened_day())
                self.assertNotIn("captures on", self.result.reply)

    def test_the_rest_after_a_day_is_its_own_request(self) -> None:
        self.say("go to October 7 2026 and open the history tab", text("OK."))
        self.assertEqual(self.result.action, {"type": "open_tab", "tab": "history"})
        self.assertEqual(self.result.reply, 'Opened the History tab. Say "open 7 October 2026" when you want it.')
        self.say("show me today's captures", text("OK."))
        self.assertIsNone(self.opened_day())  # today: none yet, so it names the closest day instead
        self.assertIn("There are no captures on 9 December 2026", self.result.reply)

    def test_nothing_is_opened_on_a_guess(self) -> None:
        self.page = "home"
        self.say("open the first image", text("I don't know how."))
        self.assertIsNone(self.result.action)
        self.assertTrue(self.result.reply.startswith("Which room or day?"), self.result.reply)
        self.page, self.view_room = "room_explorer", "room-5"
        self.say("open the third image", text("I don't know how."))
        self.assertIsNone(self.result.action)
        self.assertEqual(self.result.reply, "Room 5 has only 2 images.")
        self.view_room = "room-2"
        self.say("open the first video", text("I don't know how."))
        self.assertEqual(self.result.reply, "Room 2 has no videos.")

    def test_only_people_in_the_project_open_its_files(self) -> None:
        self.user, self.view_room = self.member, "room-5"
        self.say("open the first image", text("I don't know how."))
        self.assertIsNone(self.result.action)
        self.assertEqual(self.result.reply, "You don't have access to this project's files.")

    def test_taking_a_photo_is_not_opening_one(self) -> None:
        self.view_room = "room-5"
        self.say("take the first photo at the kitchen", text("OK."))
        self.assertNotEqual((self.result.action or {}).get("type"), "open_file")

    def test_dates_are_read_as_said(self) -> None:
        cases = {"October 7:26": date(2026, 10, 7), "oct 7 at 10 pm": date(2026, 10, 7),
                 "the 3rd of march, 2025": date(2025, 3, 3), "December 20": date(2025, 12, 20),
                 "2026-10-07": date(2026, 10, 7), "yesterday": date(2026, 12, 8)}
        for said, day in cases.items():
            with self.subTest(said=said):
                self.assertEqual(assistant_files.named_date(said, TODAY), day)
        for said in ("February 30", "October 2026", "open room 5"):
            with self.subTest(said=said):
                self.assertIsNone(assistant_files.named_date(said, TODAY))


class AllModeFileTests(FileTests):
    """ASSISTANT_AGENT=all: days are opened before the model; the model is told about the files."""

    mode = "all"

    def facts(self) -> str:
        return self.model.calls[-1][0]["content"]

    def test_a_question_about_a_rooms_files_gives_the_model_the_files(self) -> None:
        self.say("are there any files in room 5", text("Yes: 2 images and a point cloud."))
        facts = self.facts()
        self.assertIn("Today is 9 December 2026.", facts)
        self.assertIn("Room 5: 2 images and 1 point cloud, latest 7 October 2026", facts)
        self.assertIn("Room 2: 1 image, latest 20 November 2026", facts)

    def test_other_messages_dont_carry_the_files(self) -> None:
        self.say("connect the robot", tool("connect_robot"))
        self.assertNotIn("Files by room", self.model.calls[0][0]["content"])

    def test_no_files_for_someone_outside_the_project(self) -> None:
        self.user = self.member
        self.say("are there any files in room 5", text("I can't see them."))
        self.assertIn("The user has no access to this project's files.", self.facts())
        self.assertNotIn("Room 5:", self.facts())

    def test_the_model_can_open_a_day(self) -> None:
        self.say("what did the site look like in early October?", tool("open_page", page="files", date="2026-10-07"),
                 text(""))
        self.assertEqual(self.opened_day(), "2026-10-07")

    def test_the_model_cannot_open_an_empty_day(self) -> None:
        self.say("what did the site look like in early November?",
                 tool("open_page", page="files", date="2026-11-01"), text("Nothing that day."))
        self.assertIsNone(self.result.action)
        self.assertIn("no captures on 1 November 2026", self.model.tool_results()[0]["error"])


if __name__ == "__main__":
    unittest.main()
