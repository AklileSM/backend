"""The assistant and payloads beyond the camera and LiDAR (flexible payload data, Phase 2).

Agreed behaviour (PAYLOAD_DATA_HANDOFF.md, decision 7): it offers only what is available, asks
only for settings without defaults and names the defaults it used, says which payload is needed
and whether it is installed but unplugged, and never suggests a payload unprompted.
No live language model: FakeParser / FakeChat from the existing assistant tests.
"""

import os
import unittest
from datetime import datetime, timedelta

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from sqlalchemy import select

from app.models import RobotMission, RobotMissionSchedule, RobotPresence
from app.services.robot_assistant import detect_capture, handle_message
from tests.test_robot_assistant import ConversationBase

CAMERA = {"id": "camera", "kind": "camera_360", "name": "Insta360 X4", "connected": True,
          "outputs": [{"id": "image", "shape": "image", "label": "360° image"}], "settings": []}
LIDAR = {"id": "lidar", "kind": "lidar", "name": "LiDAR", "connected": True,
         "outputs": [{"id": "pointcloud", "shape": "pointcloud", "label": "point cloud"}], "settings": []}
THERMAL = {
    "id": "thermal", "kind": "thermal_camera", "name": "Thermal camera (simulated)", "connected": True,
    "outputs": [{"id": "thermal_image", "shape": "image", "label": "thermal image"},
                {"id": "radiometric", "shape": "flir_radiometric", "label": "radiometric frame"}],
    "settings": [
        {"key": "palette", "label": "Colour palette", "type": "enum",
         "options": [{"value": "iron", "label": "Iron"}, {"value": "rainbow", "label": "Rainbow"}],
         "default": "iron", "outputs": ["thermal_image"]},
        {"key": "frames", "label": "Frames to average", "type": "integer", "min": 1, "max": 30},
    ],
}


class _PayloadBase(ConversationBase):
    def report(self, *drivers) -> None:
        self.db.add(RobotPresence(robot_user_id=self.robot.id, robot_username="robot-1",
                                  payload_json={"heartbeat": {"payload_drivers": list(drivers)}}))
        self.db.commit()


class PayloadQuestionTests(_PayloadBase):
    """What the robot has and can capture is answered from its report, never by the model. Not
    connected, it can do nothing, and an old report is called old."""

    OFF = "The robot isn't connected, so it can't do anything right now."

    def ask(self, message: str, *, connected: bool = True, seen: timedelta | None = None, replies=("OK.",), state=None) -> str:
        presence = self.db.scalar(select(RobotPresence))
        if seen is not None and presence is not None:
            presence.last_seen_at = datetime.utcnow() - seen
            self.db.commit()
        self.told = []

        def model(messages, tools):
            self.told.append(messages[0]["content"])
            return {"content": replies[min(len(self.told), len(replies)) - 1]}

        return handle_message(db=self.db, user=self.operator, project_slug="demo", robot_id="robot-1", message=message,
                              state=state, timezone="Asia/Dubai", robot_connected=connected, voice=False,
                              agent_mode="all", agent_model=model).reply

    def test_off(self) -> None:
        self.report(CAMERA, dict(LIDAR, connected=False, detail="No data."), THERMAL)
        for message in ("what payloads are on the robot right now?", "what kind of data can be collected right now?",
                        "can you check the payloads?", "is the lidar working?", "can the robot take thermal images?",
                        "payloads?", "what can it capture?"):
            with self.subTest(message=message):
                reply = self.ask(message, connected=False, seen=timedelta(days=1))
                self.assertTrue(reply.startswith(self.OFF + " Its payload information hasn't been updated since yesterday at "), reply)
                self.assertTrue(reply.endswith("At that time it had Insta360 X4 and Thermal camera (simulated) connected, "
                                               "but not LiDAR."), reply)
                self.assertEqual(self.told, [])

    def test_on_but_not_connected_is_not_called_old(self) -> None:
        self.report(CAMERA, LIDAR)
        self.assertEqual(
            self.ask("what can be collected right now?", connected=False, seen=timedelta(seconds=20)),
            self.OFF + " Once it's connected, it can capture a 360° image, a point cloud, or both. "
                       "It has Insta360 X4 and LiDAR connected.")

    def test_never_reported(self) -> None:
        self.assertEqual(self.ask("what payloads does it have?", connected=False),
                         self.OFF + " It hasn't reported which payloads it has.")
        self.assertIn("I'm assuming a 360 camera and a LiDAR.", self.ask("what payloads does it have?"))

    def test_connected(self) -> None:
        self.report(CAMERA, LIDAR)
        self.assertEqual(self.ask("is the lidar working?"), "Payloads connected to the robot: Insta360 X4 and LiDAR. "
                                                            "I can capture a 360° image, a point cloud, or both.")

    def test_connected_with_one_unplugged(self) -> None:
        self.report(CAMERA, dict(LIDAR, connected=False, detail="Check its cable."))
        self.assertEqual(
            self.ask("what payloads are connected?"), "Payloads connected to the robot: Insta360 X4. Right now I can only "
            "capture a 360° image. A point cloud isn't possible right now: Check its cable.")

    def test_other_questions_and_requests_go_to_the_model(self) -> None:
        self.report(CAMERA, LIDAR)
        for message in ("how do I add a payload?", "go to room1 and take a photo", "create a schedule called sensor run",
                        "can you take a photo?", "what are the latest sensor readings?", "when was the camera last connected?",
                        "check the payloads and go to room1", "what payloads are connected and who is on the project?"):
            with self.subTest(message=message):
                self.ask(message, connected=False, seen=timedelta(hours=5))
                self.assertTrue(self.told)

    def test_the_model_is_told_too_but_only_beside_questions(self) -> None:
        self.report(CAMERA, LIDAR)
        old = "What the robot can capture right now: nothing."
        self.ask("who is on the project and is the lidar on?", connected=False, seen=timedelta(hours=5))
        self.assertIn(old, self.told[0])
        self.ask("hmm", connected=False, seen=timedelta(hours=5), replies=("I don't know.", "It isn't connected."))
        self.assertIn(old, self.told[1])
        # A trip offers to connect the robot, and a schedule can be made while it's off.
        for message in ("go to room1 and take a photo", "create a schedule called night run"):
            with self.subTest(message=message):
                self.ask(message, connected=False, seen=timedelta(hours=5))
                self.assertNotIn(old, self.told[0])

    def test_an_offline_robot_cannot_do_the_safety_check(self) -> None:
        self.report(CAMERA, LIDAR)
        for message in ("can the robot do a PPE check?", "can the robot do a safety check right now?",
                        "can it check for hard hats?", "can the robot scan for hi-vis vests?"):
            with self.subTest(message=message):
                reply = self.ask(message, connected=False, seen=timedelta(hours=5))
                self.assertTrue(reply.startswith("The robot isn't connected, so it can't do anything right now."), reply)
                self.assertIn("hard hats", reply)
                self.assertFalse(self.told)
        # Requests, schedules and a connected robot go to the model as before.
        for message, connected in (("can the robot do a safety check at room1?", False),
                                   ("can the robot do a safety check every day at 8?", False),
                                   ("can you turn on the safety check for Morning round?", False),
                                   ("can the robot do a PPE check?", True)):
            with self.subTest(message=message):
                self.ask(message, connected=connected, seen=timedelta(seconds=5))
                self.assertTrue(self.told)


class AssistantPayloadTests(_PayloadBase):

    def test_camera_and_lidar_wording_is_unchanged_with_manifests(self) -> None:
        self.report(CAMERA, LIDAR)
        self.parser.readings = {"go to room1": {"intent": "go_to", "waypoints": ["room1"]}}
        self.say("go to room1")
        self.assertEqual(self.say("yes"), "I can capture a 360° image, a point cloud, or both. Which one would you like?")

    def test_a_new_payload_is_offered_and_ordered_with_its_settings(self) -> None:
        self.report(CAMERA, LIDAR, THERMAL)
        self.parser.readings = {"go to room1": {"intent": "go_to", "waypoints": ["room1"]}}
        self.say("go to room1")
        self.assertEqual(
            self.say("yes"),
            "I can capture a 360° image, a point cloud, or a thermal image. Which one would you like?",
        )
        # Only the setting without a default is asked for.
        self.assertEqual(self.say("a thermal image please"),
                         "What frames to average should the Thermal camera (simulated) use (1 to 30)?")
        self.assertEqual(self.missions(), [])
        self.assertEqual(self.say("forty"), "Please give frames to average: 1 to 30.")
        reply = self.say("three")
        self.assertEqual(
            reply,
            "Going to room1 and capturing a thermal image and a radiometric frame. "
            "I used the default colour palette Iron.",
        )
        [mission] = self.missions()
        self.assertEqual(mission.robot_meta_json["payloads"], [
            {"id": "thermal", "outputs": ["thermal_image", "radiometric"], "settings": {"palette": "iron", "frames": 3}},
        ])
        self.assertNotIn("capture_outputs", mission.robot_meta_json)
        self.assertEqual(mission.capture_mode, "payloads")

    def test_thermal_image_is_not_also_a_photo(self) -> None:
        self.report(CAMERA, LIDAR, THERMAL)
        self.parser.readings = {"go to room2 and take a thermal image and a photo": {"intent": "go_to", "waypoints": ["room2"]}}
        self.say("go to room2 and take a thermal image and a photo")
        self.say("2")
        [mission] = self.missions()
        self.assertEqual([p["id"] for p in mission.robot_meta_json["payloads"]], ["camera", "thermal"])
        self.assertEqual(mission.robot_meta_json["capture_outputs"], ["image"])

    def test_installed_but_unplugged_says_which_payload_is_needed(self) -> None:
        self.report(CAMERA, LIDAR, dict(THERMAL, connected=False, detail="The USB cable is out."))
        message = "go to room1 and take a thermal image"
        self.parser.readings = {message: {"intent": "go_to", "waypoints": ["room1"]}}
        reply = self.say(message)
        self.assertTrue(reply.startswith(
            "That needs a thermal camera, and none is connected to robot-1. The USB cable is out. "), reply)
        self.assertIn("What should I capture at room1: a 360° image, a point cloud, or both?", reply)
        self.assertEqual(self.missions(), [])

    def test_no_such_payload_installed(self) -> None:
        self.report(CAMERA, LIDAR)
        message = "go to room1 and take a thermal image"
        self.parser.readings = {message: {"intent": "go_to", "waypoints": ["room1"]}}
        reply = self.say(message)
        self.assertTrue(reply.startswith("robot-1 can't collect thermal images: it has no thermal camera installed."), reply)
        # It asks what to capture instead of quietly taking a photo, and suggests nothing new.
        self.assertIn("What should I capture at room1?", reply)
        self.assertEqual(self.missions(), [])

    def test_both_only_means_photo_and_point_cloud(self) -> None:
        self.report(CAMERA, dict(LIDAR, connected=False, detail="LiDAR off"), THERMAL)
        self.parser.readings = {"go to room1": {"intent": "go_to", "waypoints": ["room1"]}}
        self.say("go to room1")
        reply = self.say("yes")
        self.assertEqual(reply, "I can capture a 360° image or a thermal image. A point cloud isn't possible "
                                "right now: LiDAR off. Which one would you like?")
        self.assertNotIn("both", reply)

    def test_a_waypoint_named_after_a_payload_is_just_a_waypoint(self) -> None:
        self.report(CAMERA, LIDAR)
        self.add_point("thermal room")
        self.db.commit()
        message = "go to thermal room and take a photo"
        self.parser.readings = {message: {"intent": "go_to", "waypoints": ["thermal room"]}}
        self.assertEqual(self.say(message), "Going to thermal room and capturing a 360° image.")

    def test_a_schedule_named_after_a_payload_is_just_a_name(self) -> None:
        self.report(CAMERA, LIDAR)
        message = "create a schedule called thermal check for room1 every day at 8am"
        self.parser.readings = {message: {"intent": "create_schedule", "name": "thermal check",
                                          "waypoints": ["room1"], "time": "08:00", "weekdays": [0, 1, 2, 3, 4, 5, 6]}}
        self.assertNotIn("can't collect", self.say(message))

    def test_display_name_words_dont_order_a_payload(self) -> None:
        usb = {"id": "usb_cam", "kind": "usb_camera", "name": "Front USB camera", "connected": True,
               "outputs": [{"id": "usb_image", "shape": "image", "label": "USB camera image"}], "settings": []}
        self.report(CAMERA, LIDAR, usb)
        message = "go to room1 and take a photo of the front"
        self.parser.readings = {message: {"intent": "go_to", "waypoints": ["room1"]}}
        self.assertEqual(self.say(message), "Going to room1 and capturing a 360° image.")

    def test_never_suggests_a_payload_unprompted(self) -> None:
        self.report(CAMERA, LIDAR)
        self.parser.readings = {"go to room1": {"intent": "go_to", "waypoints": ["room1"]}}
        reply = self.say("go to room1") + self.say("yes")
        self.assertNotIn("thermal", reply.lower())

    def test_schedules_store_the_settings(self) -> None:
        self.report(CAMERA, LIDAR, THERMAL)
        message = "create a schedule called heat check for room1 every day at 8am capturing thermal images"
        self.parser.readings = {message: {"intent": "create_schedule", "name": "heat check", "waypoints": ["room1"],
                                          "time": "08:00", "weekdays": [0, 1, 2, 3, 4, 5, 6]}}
        reply = self.say(message)
        self.assertIn("frames to average", reply)
        reply = self.say("5")
        self.assertIn("capturing thermal images and radiometric frames. I used the default colour palette Iron.", reply)
        schedule = self.db.scalars(select(RobotMissionSchedule)).one()
        self.assertEqual(schedule.robot_meta_json["payloads"][0]["settings"], {"palette": "iron", "frames": 5})

    def test_detect_capture_without_a_robot_is_unchanged(self) -> None:
        self.assertEqual(detect_capture("take a photo and a point cloud"), ["image", "pointcloud"])
        self.assertEqual(detect_capture("thermal please"), [])


class FinishedThermalMissionTests(_PayloadBase):
    def _thermal_mission(self) -> RobotMission:
        from datetime import date

        from app.models import RobotMissionStep

        mission = RobotMission(
            robot_user_id=self.robot.id, robot_username="robot-1", project_id=self.project.id,
            capture_date=date(2026, 11, 30), status="succeeded", capture_mode="payloads", waypoints_json=[],
            robot_meta_json={"payloads": [{"id": "thermal", "outputs": ["thermal_image"], "settings": {"frames": 1}}]},
        )
        self.db.add(mission)
        self.db.flush()
        self.db.add(RobotMissionStep(mission_id=mission.id, sequence_index=1, waypoint_name="room1", status="succeeded"))
        self.db.commit()
        return mission

    def test_the_finish_message_names_the_payload(self) -> None:
        self.report(CAMERA, LIDAR, THERMAL)
        mission = self._thermal_mission()
        from app.services.robot_assistant import handle_message

        result = handle_message(db=self.db, user=self.operator, project_slug="demo", robot_id="robot-1",
                                message="", state=None, timezone="Asia/Dubai", robot_connected=True, voice=False,
                                event="mission_finished", mission_id=mission.id, parser=self.parser, chatter=self.chat)
        self.assertEqual(result.reply, "Done. The robot captured a thermal image at room1.")

    def test_the_mission_csv_lists_the_payload_outputs(self) -> None:
        from app.api.files.mission_summary_export import _mission_outputs

        self.assertEqual(_mission_outputs(self._thermal_mission()), ("thermal_image",))


class AgentModePayloadTests(_PayloadBase):
    def test_the_model_cant_swap_a_thermal_image_for_a_photo(self) -> None:
        from app.services.robot_assistant import handle_message
        from tests.test_assistant_agent import ScriptedModel, text, tool

        self.report(CAMERA, LIDAR, THERMAL)
        model = ScriptedModel()
        model.script = [tool("start_trip", waypoints=["room1"], capture=["image"]),
                        text("I can't order a thermal image yet. What should I do?")]
        result = handle_message(db=self.db, user=self.operator, project_slug="demo", robot_id="robot-1",
                                message="go to room1 and take a thermal image", state=None, timezone="Asia/Dubai",
                                robot_connected=True, voice=False, parser=lambda *_a: None,
                                chatter=lambda *_a: None, agent_model=model, agent_mode="all")
        self.assertEqual(self.missions(), [])
        self.assertIn("thermal image", model.tool_results()[0]["problems"][0])

    def test_nor_for_data_no_payload_collects(self) -> None:
        from app.services.robot_assistant import handle_message
        from tests.test_assistant_agent import ScriptedModel, text, tool

        self.report(CAMERA, LIDAR)
        model = ScriptedModel()
        model.script = [tool("start_trip", waypoints=["room1"], capture=["image"]), text("I can't do that.")]
        result = handle_message(db=self.db, user=self.operator, project_slug="demo", robot_id="robot-1",
                                message="go to room1 and take a thermal image", state=None, timezone="Asia/Dubai",
                                robot_connected=True, voice=False, parser=lambda *_a: None,
                                chatter=lambda *_a: None, agent_model=model, agent_mode="all")
        self.assertEqual(self.missions(), [])
        self.assertIn("can't collect thermal images", result.reply)


class AgentModeOrdersPayloadsTests(_PayloadBase):
    """'all' mode (the model runs the conversation) orders other payloads like rule mode does.
    Tested with a scripted model only: no live language model."""

    def setUp(self) -> None:
        super().setUp()
        from tests.test_assistant_agent import ScriptedModel

        self.model = ScriptedModel()

    def agent_say(self, message: str, *script) -> str:
        from app.services.robot_assistant import handle_message

        self.model.script = list(script)
        result = handle_message(db=self.db, user=self.operator, project_slug="demo", robot_id="robot-1",
                                message=message, state=self.state, timezone="Asia/Dubai", robot_connected=True,
                                voice=False, parser=lambda *_a: None, chatter=lambda *_a: None,
                                agent_model=self.model, agent_mode="all")
        self.state = result.state
        self.last_draft = result.draft
        return result.reply

    def test_a_trip_with_a_thermal_image_asks_its_setting_then_starts(self) -> None:
        from tests.test_assistant_agent import tool

        self.report(CAMERA, LIDAR, THERMAL)
        # The facts name the output id the model should pass.
        reply = self.agent_say("go to room1 and take a thermal image",
                               tool("start_trip", waypoints=["room1"], capture=["thermal_image"]))
        facts = self.model.calls[0][0]["content"]
        self.assertIn("thermal_image = thermal image from the Thermal camera (simulated)", facts)
        self.assertEqual(reply, "What frames to average should the Thermal camera (simulated) use (1 to 30)?")
        self.assertEqual(self.missions(), [])
        reply = self.agent_say("three")
        self.assertIn("capturing a thermal image and a radiometric frame", reply)
        [mission] = self.missions()
        self.assertEqual(mission.robot_meta_json["payloads"], [
            {"id": "thermal", "outputs": ["thermal_image", "radiometric"], "settings": {"palette": "iron", "frames": 3}},
        ])

    def test_a_schedule_asks_the_missing_setting_and_stores_the_order(self) -> None:
        from tests.test_assistant_agent import text, tool

        self.report(CAMERA, LIDAR, THERMAL)
        fields = tool("set_fields", name="Heat check", waypoints=["room1"], time="08:00",
                      weekdays=["Monday", "Wednesday"], capture=["thermal_image"])
        reply = self.agent_say("make a schedule called heat check, room1 on monday and wednesday at 8am, "
                               "thermal images", fields, text(""))
        self.assertEqual(self.model.tool_results()[0]["ask_next"],
                         "What frames to average should the Thermal camera (simulated) use (1 to 30)?")
        # The model said nothing, so the code asks the setting itself.
        self.assertTrue(reply.startswith("Got it, "))  # what was understood, then the question
        self.assertTrue(reply.endswith("What frames to average should the Thermal camera (simulated) use (1 to 30)?"))
        self.assertEqual(self.last_draft["payloads"][0]["id"], "thermal")
        # The answer is read by the code; the schedule is then complete and read back.
        reply = self.agent_say("5", text("OK."))
        self.assertIn("capturing thermal images and radiometric frames "
                      "(Thermal camera (simulated): frames to average 5)", reply)
        reply = self.agent_say("yes", tool("create_schedule", enable=True))
        self.assertIn('Created "Heat check"', reply)
        self.assertIn("I used the default colour palette Iron.", reply)
        schedule = self.db.scalars(select(RobotMissionSchedule)).one()
        self.assertEqual(schedule.robot_meta_json["payloads"],
                         [{"id": "thermal", "outputs": ["thermal_image", "radiometric"],
                           "settings": {"palette": "iron", "frames": 5}}])
        self.assertEqual(schedule.capture_mode, "payloads")

    def test_settings_in_the_request_are_used_and_a_name_is_not_one(self) -> None:
        from tests.test_assistant_agent import tool

        self.report(CAMERA_WITH_VIDEO, LIDAR)
        fields = tool("set_fields", name="Front door check", waypoints=["room1"], time="08:00",
                      weekdays=["Friday"], capture=["video"])
        reply = self.agent_say("create a schedule called front door check, room1 friday 8am, "
                               "a 15 second left video", fields)
        # "front" is in the name, "left" is the direction said; the read-back says both settings.
        self.assertIn("(Insta360 X4: length 15 s, direction Left)", reply)
        self.agent_say("yes", tool("create_schedule", enable=True))
        schedule = self.db.scalars(select(RobotMissionSchedule)).one()
        self.assertEqual(schedule.robot_meta_json["payloads"],
                         [{"id": "camera", "outputs": ["video"], "settings": {"duration_s": 15, "direction": "left"}}])

    def test_an_unplugged_payload_is_refused_for_trips_and_schedules(self) -> None:
        from tests.test_assistant_agent import text, tool

        self.report(CAMERA, LIDAR, {**THERMAL, "connected": False})
        self.agent_say("go to room1 and take a thermal image",
                       tool("start_trip", waypoints=["room1"], capture=["thermal_image"]), text("It's unplugged."))
        self.assertIn("The robot can't capture a thermal image right now", self.model.tool_results()[0]["problems"][0])
        self.assertNotIn("thermal_image =", self.model.calls[0][0]["content"])  # not offered in the facts
        self.state = None
        fields = tool("set_fields", name="Heat check", waypoints=["room1"], time="08:00",
                      weekdays=["Monday"], capture=["thermal_image"])
        self.agent_say("schedule heat check, room1 monday 8am, thermal images", fields,
                       tool("create_schedule", enable=True), text("It's unplugged."))
        results = self.model.tool_results()
        self.assertIn("The robot can't capture a thermal image right now", results[0]["problems"][0])
        self.assertEqual(self.missions(), [])
        self.assertEqual(self.db.scalars(select(RobotMissionSchedule)).all(), [])

    def _schedule_waiting_for_frames(self) -> None:
        from tests.test_assistant_agent import text, tool

        self.report(CAMERA, LIDAR, THERMAL)
        fields = tool("set_fields", name="Heat check", waypoints=["room1"], time="08:00",
                      weekdays=["Monday"], capture=["thermal_image"])
        self.agent_say("schedule heat check, room1 monday 8am, thermal images", fields, text(""))
        self.assertEqual(self.state["asked_setting"], {"payload_id": "thermal", "key": "frames"})
        self.assertEqual(self.last_draft["focus"], "capture")

    def test_an_out_of_range_setting_is_asked_again(self) -> None:
        from tests.test_assistant_agent import text

        self._schedule_waiting_for_frames()
        self.agent_say("forty", text("That's too many: 1 to 30?"))
        # The model is told the setting is still missing and the question to ask.
        self.assertIn("Ask: What frames to average should the Thermal camera (simulated) use (1 to 30)?",
                      self.model.calls[-1][0]["content"])
        self.assertNotIn("thermal", self.state["draft"].get("payload_settings") or {})

    def test_a_time_change_is_not_the_setting_answer(self) -> None:
        from tests.test_assistant_agent import text, tool

        self._schedule_waiting_for_frames()
        self.agent_say("make it 9am instead", tool("set_fields", time="09:00"), text(""))
        self.assertEqual(self.state["draft"]["time"], "09:00")
        self.assertNotIn("thermal", self.state["draft"].get("payload_settings") or {})

    def test_photos_alone_are_still_the_old_order(self) -> None:
        from tests.test_assistant_agent import tool

        self.report(CAMERA, LIDAR, THERMAL)
        fields = tool("set_fields", name="Morning", waypoints=["room1"], time="08:00",
                      weekdays=["Friday"], capture=["image"])
        self.agent_say("make a schedule called morning, room1 friday 8am, photos", fields)
        self.agent_say("yes", tool("create_schedule", enable=True))
        schedule = self.db.scalars(select(RobotMissionSchedule)).one()
        self.assertEqual(schedule.robot_meta_json["capture_outputs"], ["image"])
        self.assertNotIn("payloads", schedule.robot_meta_json)
        self.assertEqual(schedule.capture_mode, "panorama")



# ---------------------------------------------------------------------------
# A built-in payload that gains an output: the 360 camera records video (Phase 4 slice).
# ---------------------------------------------------------------------------

CAMERA_WITH_VIDEO = {
    "id": "camera", "kind": "camera_360", "name": "Insta360 X4", "connected": True,
    "outputs": [{"id": "image", "shape": "image", "label": "360 image"},
                {"id": "video", "shape": "video", "label": "video"}],
    "settings": [
        {"key": "duration_s", "label": "Length", "type": "integer", "min": 1, "max": 120, "unit": "s",
         "default": 10, "outputs": ["video"]},
        {"key": "direction", "label": "Direction", "type": "enum", "outputs": ["video"],
         "options": [{"value": "front", "label": "Front"}, {"value": "back", "label": "Back"},
                     {"value": "left", "label": "Left"}, {"value": "right", "label": "Right"},
                     {"value": "full", "label": "Full 360"}],
         "question": "You have a 360 camera available. Which direction do you want the video from?"},
    ],
}


class CameraVideoTests(_PayloadBase):
    def test_settings_said_in_the_request_are_used(self) -> None:
        self.report(CAMERA_WITH_VIDEO, LIDAR)
        message = "go to room1 and room2 and take a 15-second front video"
        self.parser.readings = {message: {"intent": "go_to", "waypoints": ["room1", "room2"]}}
        reply = self.say(message)
        # Settings read from the request are said back, so a misheard one is noticed.
        self.assertEqual(reply, "Going to room1, then room2, capturing a video at each stop. "
                                "Using length 15 s and direction Front, as you asked.")
        [mission] = self.missions()
        self.assertEqual(mission.robot_meta_json["payloads"],
                         [{"id": "camera", "outputs": ["video"], "settings": {"duration_s": 15, "direction": "front"}}])
        self.assertNotIn("capture_outputs", mission.robot_meta_json)

    def test_direction_is_asked_in_the_manifests_words_and_defaults_named(self) -> None:
        self.report(CAMERA_WITH_VIDEO, LIDAR)
        self.parser.readings = {"go to room1 and take a video": {"intent": "go_to", "waypoints": ["room1"]}}
        self.assertEqual(self.say("go to room1 and take a video"),
                         "You have a 360 camera available. Which direction do you want the video from?")
        self.assertEqual(self.say("left please"),
                         "Going to room1 and capturing a video. I used the default length 10 s.")
        [mission] = self.missions()
        self.assertEqual(mission.robot_meta_json["payloads"][0]["settings"], {"duration_s": 10, "direction": "left"})

    def test_a_photo_and_a_video_are_one_camera_order(self) -> None:
        self.report(CAMERA_WITH_VIDEO, LIDAR)
        message = "go to room1 and take a photo and a 5 second back video"
        self.parser.readings = {message: {"intent": "go_to", "waypoints": ["room1"]}}
        self.say(message)
        [mission] = self.missions()
        self.assertEqual(mission.robot_meta_json["payloads"],
                         [{"id": "camera", "outputs": ["image", "video"], "settings": {"duration_s": 5, "direction": "back"}}])
        self.assertEqual(mission.robot_meta_json["capture_outputs"], ["image"])

    def test_a_schedule_name_is_not_a_setting(self) -> None:
        self.report(CAMERA_WITH_VIDEO, LIDAR)
        message = "create a schedule called front door check for room1 every day at 8am capturing video"
        self.parser.readings = {message: {"intent": "create_schedule", "name": "front door check",
                                          "waypoints": ["room1"], "time": "08:00", "weekdays": [0, 1, 2, 3, 4, 5, 6]}}
        self.assertEqual(self.say(message),
                         "You have a 360 camera available. Which direction do you want the video from?")
        reply = self.say("full 360")
        self.assertIn("capturing videos. I used the default length 10 s.", reply)
        schedule = self.db.scalars(select(RobotMissionSchedule)).one()
        self.assertEqual(schedule.robot_meta_json["payloads"][0]["settings"], {"duration_s": 10, "direction": "full"})

    def test_photos_alone_are_unchanged(self) -> None:
        self.report(CAMERA_WITH_VIDEO, LIDAR)
        self.parser.readings = {"go to room1 and take a photo": {"intent": "go_to", "waypoints": ["room1"]}}
        self.assertEqual(self.say("go to room1 and take a photo"), "Going to room1 and capturing a 360° image.")
        [mission] = self.missions()
        self.assertEqual(mission.robot_meta_json, {"capture_outputs": ["image"], "trigger": "assistant",
                                                   "capture_point_ids": [self.points["room1"].id]})

if __name__ == "__main__":
    unittest.main()
