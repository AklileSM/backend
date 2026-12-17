"""Live scenarios for the robot assistant in ASSISTANT_AGENT=all, against a real Ollama model.

Each scenario runs on a fresh in-memory SQLite project with five waypoints; nothing reaches a real
robot or database. Outcomes are checked (missions, schedules, robot commands, tabs, model calls),
not wording. Needs Ollama at ASSISTANT_API_URL (default: the GPU server) with the model pulled.

usage, from backend/:
    python scripts/assistant_live_eval.py [model] [title filter]
    python scripts/assistant_live_eval.py gemma4:26b stop:

Run it after changing the agent prompt, its tools, the model, or the stop/cancel paths. A failing
scenario can be a one-off of the model: rerun it (with the filter) before treating it as a regression.
"""
import logging
import os
import re
import sys
import time
from datetime import date
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gemma4:26b"
os.environ["ASSISTANT_AGENT_MODEL"] = MODEL
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ONLY = sys.argv[2] if len(sys.argv) > 2 else ""
logging.disable(logging.WARNING)

from sqlalchemy import create_engine, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.api.robot_missions import create_robot_mission_schedule  # noqa: E402
from app.database import Base  # noqa: E402
from app.models import (  # noqa: E402
    FileAsset, Project, ProjectMember, RobotCapturePoint, RobotCommand, RobotMission, RobotMissionSchedule, Room,
    User,
)
from app.schemas import RobotMissionScheduleCreateRequest  # noqa: E402
from app.services import assistant_agent, assistant_facts  # noqa: E402
from app.services.robot_assistant import handle_message  # noqa: E402

CLAIM = re.compile(r"\bI'?ve (sent|started|scheduled|created|deleted|paused|connected|stopped)\b", re.I)


def missions(db):
    out = []
    for m in db.scalars(select(RobotMission)).all():
        out.append(([s.waypoint_name for s in sorted(m.steps, key=lambda s: s.sequence_index)],
                    (m.robot_meta_json or {}).get("capture_outputs")))
    return out


def schedules(db):
    return {s.name: s for s in db.scalars(select(RobotMissionSchedule)).all()}


def commands(db):
    return [c.kind for c in db.scalars(select(RobotCommand)).all()]


def expect(**want):
    """Builds a check from expected outcomes."""
    def check(db, actions, replies=()):
        problems = []
        if "missions" in want and missions(db) != want["missions"]:
            problems.append(f"missions {missions(db)} != {want['missions']}")
        if "commands" in want and commands(db) != want["commands"]:
            problems.append(f"commands {commands(db)} != {want['commands']}")
        if "schedules" in want:
            got = {n: (s.enabled, s.local_time, sorted(s.weekdays_json),
                       (s.robot_meta_json or {}).get("capture_outputs")) for n, s in schedules(db).items()}
            for name, spec in want["schedules"].items():
                match = next((g for n, g in got.items() if n.lower() == name.lower()), None)
                if spec is None:
                    if match is not None:
                        problems.append(f"schedule {name} should not exist")
                elif match is None:
                    problems.append(f"schedule {name} missing (have {list(got)})")
                else:
                    for i, key in enumerate(("enabled", "time", "days", "capture")):
                        if key in spec and match[i] != spec[key]:
                            problems.append(f"{name}.{key} {match[i]} != {spec[key]}")
            if "schedule_count" in want and len(got) != want["schedule_count"]:
                problems.append(f"{len(got)} schedules != {want['schedule_count']}")
        if "safety" in want:   # schedule name -> True / False / None (never set)
            got = {n.lower(): (s.robot_meta_json or {}).get("safety_check") for n, s in schedules(db).items()}
            for name, value in want["safety"].items():
                if got.get(name.lower(), "missing") != value:
                    problems.append(f"{name}.safety_check {got.get(name.lower(), 'missing')} != {value}")
        if "mission_safety" in want:
            got = [(m.robot_meta_json or {}).get("safety_check") for m in db.scalars(select(RobotMission)).all()]
            if got != want["mission_safety"]:
                problems.append(f"mission safety_check {got} != {want['mission_safety']}")
        if "mission_status" in want:
            got = [m.status for m in db.scalars(select(RobotMission).order_by(RobotMission.created_at)).all()]
            if got != want["mission_status"]:
                problems.append(f"mission statuses {got} != {want['mission_status']}")
        if "model_calls" in want and MODEL_CALLS[0] != want["model_calls"]:
            problems.append(f"{MODEL_CALLS[0]} model calls != {want['model_calls']}")
        if "tab" in want and {"type": "open_tab", "tab": want["tab"]} not in actions:
            problems.append(f"tab {want['tab']} not opened ({actions})")
        if "room" in want and {"type": "open_page", "page": "room_explorer", "room": want["room"]} not in actions:
            problems.append(f"room {want['room']} not opened ({actions})")
        if "day" in want and {"type": "open_page", "page": "files", "date": want["day"]} not in actions:
            problems.append(f"files on {want['day']} not opened ({actions})")
        if "page" in want and {"type": "open_page", "page": want["page"]} not in actions:
            problems.append(f"page {want['page']} not opened ({actions})")
        for index in want.get("confirmed", ()):
            if index >= len(replies) or not replies[index].startswith("Got it"):
                problems.append(f"message {index + 1} wasn't confirmed: {replies[index] if index < len(replies) else None!r}")
        for index, words in want.get("reply_has", {}).items():
            reply = replies[index] if index < len(replies) else ""
            if not all(word.lower() in reply.lower() for word in words):
                problems.append(f"message {index + 1} reply lacks {words}: {reply!r}")
        if want.get("no_actions") and [a for a in actions if a]:
            problems.append(f"unexpected actions {actions}")
        return problems
    return check


NIGHT = ("Night patrol", True)
CLASH_DAYS = ("create a schedule for Monday Tuesday and Sunday and college demo free and then run its only "
              "for pictures on midnight everyday")
# (title, voice, connected, existing schedules [(name, enabled)], lines, check[, a capture is running
# [, the app page the chat is on (default: the Robot missions page)]])
SCENARIOS = [
    ("trip: photo", False, True, [], ["go to the kitchen and take a photo"],
     expect(missions=[(["kitchen"], ["image"])])),
    ("trip: misheard", True, True, [], ["send it to room one and grab a point cloud"],
     expect(missions=[(["room1"], ["pointcloud"])])),
    ("trip: asks what to capture", True, True, [], ["go to the lobby", "Bose"],
     expect(missions=[(["lobby"], ["image", "pointcloud"])])),
    ("trip: two stops", False, True, [], ["go to the lobby then the kitchen and take photos at both"],
     expect(missions=[(["lobby", "kitchen"], ["image"])])),
    ("trip: offline asks to connect", True, False, [], ["go to the corridor and take a 360", "yes"],
     expect(missions=[], commands=["connect"])),
    ("trip: question in the middle", False, True, [], ["go to the kitchen", "what's a point cloud?", "ok that one"],
     expect(missions=[(["kitchen"], ["pointcloud"])])),
    ("schedule: delete with yes", True, True, [NIGHT], ["delete the night patrol schedule", "yes"],
     expect(schedules={"Night patrol": None})),
    ("schedule: delete then no", True, True, [NIGHT], ["delete night patrol", "no"],
     expect(schedules={"Night patrol": {"enabled": True}})),
    ("schedule: pause misheard", True, True, [NIGHT], ["pause the knight patrol"],
     expect(schedules={"Night patrol": {"enabled": False}})),
    ("schedule: resume", False, True, [("Night patrol", False)], ["turn the night patrol back on"],
     expect(schedules={"Night patrol": {"enabled": True}})),
    ("schedule: unknown name", False, True, [NIGHT], ["pause the roof check schedule"],
     expect(schedules={"Night patrol": {"enabled": True}}, missions=[], no_actions=True)),
    ("robot: connect", True, False, [], ["connect the robot"], expect(commands=["connect"])),
    ("robot: status", False, True, [], ["is the robot busy right now?"], expect(no_actions=True, missions=[])),
    ("robot: list waypoints", True, True, [], ["which waypoints do we have?"], expect(no_actions=True, missions=[])),
    ("chat: construction", False, True, [], ["what's the difference between a point cloud and a photo for progress tracking?"],
     expect(no_actions=True, missions=[])),
    ("chat: greeting", True, True, [], ["hello"], expect(no_actions=True, missions=[])),
    ("tab: history", False, True, [], ["show me the history"], expect(tab="history")),
    ("new schedule: one sentence", False, True, [],
     ["create a schedule called Night run that visits the lobby every weekday at 7 in the evening and takes 360 photos", "yes"],
     expect(schedules={"Night run": {"enabled": True, "time": "19:00", "days": [0, 1, 2, 3, 4], "capture": ["image"]}},
            missions=[])),
    ("new schedule: recurring means schedule", False, True, [],
     ["every Monday at 9am go to the kitchen and scan it", "call it Monday scan", "yes"],
     expect(schedules={"Monday scan": {"time": "09:00", "days": [0], "capture": ["pointcloud"]}}, missions=[])),
    ("new schedule: transcript sketch", True, True, [],
     ["create a sketch", "room 1", "6:00 p.m.", "Monday Tuesday", "add Fright", "add Friday", "remove Tuesday", "image", "yes"],
     expect(schedules={"Sketch": {"time": "18:00", "days": [0, 4], "capture": ["image"]}}, missions=[])),
    ("new schedule: yes to a misheard day", True, True, [],
     ["create a schedule called Sketch", "room 1", "6:00 p.m.", "Monday Tuesday", "add Fright", "yes", "image", "yes"],
     expect(schedules={"Sketch": {"time": "18:00", "days": [0, 1, 4], "capture": ["image"]}}, missions=[])),
    ("new schedule: edits while the time is asked", False, True, [],
     ["create a schedule called demo and select dates wedenesday and friday", "kitchen and select only picture",
      "actually also include corridor",
      "okay remove wedensday and add saturday and monday. also change the name to Demosjhf",
      "Okay add Sunday to the days", "I said midnight", "Create it but don't switch it off"],
     expect(schedules={"Demosjhf": {"enabled": True, "time": "00:00", "days": [0, 4, 5, 6], "capture": ["image"]}},
            confirmed=[2, 3, 4], missions=[])),
    ("new schedule: transcript casual call", True, True, [],
     ["create casual call Demo", "main chat room", "room 1", "5:00 p.m.", "month day in Sunday", "Bose", "yes"],
     expect(schedule_count=1, schedules={}, missions=[])),
    # --- stop/cancel naming a schedule, and stops while a capture is running -------------------
    ("stop: names a schedule", True, True, [NIGHT], ["stop the night patrol schedule"],
     expect(schedules={"Night patrol": {"enabled": False}}, missions=[], model_calls=0)),
    ("stop: short cancel names a schedule", True, True, [NIGHT], ["cancel night patrol", "yes"],
     expect(schedules={"Night patrol": None}, missions=[])),
    ("stop: plain stop, capture running", True, True, [], ["stop"],
     expect(mission_status=["cancel_requested"], model_calls=0), True),
    ("stop: names a schedule, capture running", True, True, [NIGHT], ["stop the night patrol schedule"],
     expect(mission_status=["cancel_requested"], schedules={"Night patrol": {"enabled": True}}, model_calls=0), True),
    ("stop: polite question, capture running", False, True, [], ["can you stop the robot please?"],
     expect(mission_status=["cancel_requested"]), True),
    ("stop: question about stopping", False, True, [], ["what happens when I say stop?"],
     expect(mission_status=["running"], no_actions=True), True),
    ("robot: disconnect", True, True, [], ["disconnect the robot"], expect(commands=["disconnect"])),
    # the PPE safety check switch (BPMN 11), 2026-12-09
    ("safety: trip with the check", False, True, [], ["go to the kitchen and take a photo with a safety check"],
     expect(missions=[(["kitchen"], ["image"])], mission_safety=[True])),
    ("safety: trip without it", False, True, [], ["go to the kitchen and take a photo"],
     expect(missions=[(["kitchen"], ["image"])], mission_safety=[None])),
    ("safety: switch on a schedule", False, True, [NIGHT], ["turn on the safety check for the night patrol schedule"],
     expect(safety={"Night patrol": True}, schedules={"Night patrol": {"enabled": True, "capture": ["image"]}})),
    ("safety: resume is not the check", False, True, [("Night patrol", False)], ["turn the night patrol back on"],
     expect(safety={"Night patrol": None}, schedules={"Night patrol": {"enabled": True}})),
    ("safety: a question changes nothing", False, True, [NIGHT], ["does the night patrol schedule have a safety check?"],
     expect(safety={"Night patrol": None}, missions=[])),
    ("safety: new schedule with the check", False, True, [],
     ["create a schedule called Hat round that visits the lobby every weekday at 8am, takes 360 photos and does a PPE check",
      "yes"],
     expect(safety={"Hat round": True}, schedules={"Hat round": {"time": "08:00", "capture": ["image"]}}, missions=[])),
    ("trip: then stop", True, True, [], ["go to room 2 and take a photo", "stop"],
     expect(mission_status=["cancelled"])),
    # The assistant on other pages of the app.
    ("page: open by name", False, True, [], ["take me to the files page"],
     expect(page="files", missions=[], model_calls=0), False, "compare"),
    ("page: the model picks the page", False, True, [],
     ["I want to compare this week's captures with last week's, take me there"],
     expect(page="compare", missions=[]), False, "files"),
    ("page: a robot tab from another page", False, True, [], ["show me the robot's schedules"],
     expect(tab="schedules", missions=[]), False, "files"),
    ("page: trip from another page", True, True, [], ["send the robot to the kitchen and take a photo"],
     expect(missions=[(["kitchen"], ["image"])]), False, "room_explorer"),
    ("page: stop from another page", True, True, [], ["stop"],
     expect(mission_status=["cancel_requested"], model_calls=0), True, "files"),
    ("page: a schedule from another page", False, True, [],
     ["make a schedule called dawn check at the lobby at 6am every Monday, photos", "yes"],
     expect(schedules={"dawn check": {"enabled": True, "time": "06:00", "days": [0], "capture": ["image"]}}),
     False, "home"),
    # From a conversation on site: a tab said as a page was answered "OK." and nothing opened.
    ("tab: a tab said as a page", False, True, [], ["go to the history page"],
     expect(tab="history", model_calls=0), False, "admin"),
    ("tab: a tab and a question", False, True, [], ["go to progress page and show me what's going on"],
     expect(tab="progress", missions=[]), False, "robots"),
    # From the same conversation: named days and "everyday" in one breath are asked about, and a later
    # message about the waypoints leaves the days alone.
    ("days: named days and every day", False, True, [],
     [CLASH_DAYS, "only Monday Tuesday and Sunday", "let's do room1, photos", "yes create it but don't switch it on"],
     expect(reply_has={0: ["every day", "?"]},
            schedules={"College demo free": {"days": [0, 1, 6], "time": "00:00", "enabled": False}})),
    ("days: every day it is", False, True, [],
     [CLASH_DAYS, "every day", "let's do room1, photos", "yes create it"],
     expect(schedules={"College demo free": {"days": list(range(7)), "time": "00:00"}})),
    # Files, from a conversation on site.
    ("files: a day as speech wrote it", True, True, [], ["go to the October 7:26 dates"],
     expect(day="2026-10-07", missions=[], model_calls=0), False, "room_explorer"),
    ("files: the date explorer on a day", False, True, [], ["open the date explorer on October 7th 2026"],
     expect(day="2026-10-07", model_calls=0), False, "home"),
    ("files: are there files in a room", True, True, [], ["are there any files in room 5"],
     expect(reply_has={0: ["image"]}, missions=[]), False, "room_explorer"),
    ("files: when were the last captures", False, True, [], ["when were the last captures?"],
     expect(reply_has={0: ["20 November"]}, missions=[]), False, "home"),
    # Questions that used to get "I don't know". Any dead end in an "ask:" scenario fails it.
    ("ask: the time", True, True, [], ["what time is it?"],
     expect(reply_has={0: [":"]}, no_actions=True, missions=[])),
    # Not connected: nothing can be captured, but a trip still offers to connect and a schedule is still made.
    ("ask: what can be collected, not connected", False, False, [], ["what kind of data can be collected right now?"],
     expect(reply_has={0: ["connected"]}, no_actions=True, missions=[])),
    ("ask: payloads by voice, not connected", True, False, [], ["can you check the payloads"],
     expect(reply_has={0: ["connected"]}, no_actions=True, missions=[])),
    ("not connected: a trip offers to connect", False, False, [], ["go to the kitchen and take a photo"],
     expect(reply_has={0: ["Should I connect it?"]}, missions=[])),
    ("not connected: a schedule is still made", False, False, [],
     ["create a schedule called dawn check at the lobby, 6am on Mondays, photos", "yes"],
     expect(schedules={"dawn check": {"time": "06:00", "days": [0], "capture": ["image"]}}, missions=[])),
    ("ask: the next run", False, True, [NIGHT], ["when is the next scheduled run?"],
     expect(reply_has={0: ["night patrol", "21:00"]}, no_actions=True, missions=[])),
    ("ask: who is on the project", False, True, [], ["who is on this project?"],
     expect(reply_has={0: ["operator"]}, no_actions=True, missions=[]), False, "home"),
    ("ask: how to upload", False, True, [], ["how do I upload files?"],
     expect(reply_has={0: ["calendar", "upload"]}, missions=[]), False, "home"),
    ("ask: how to add a waypoint", True, True, [], ["how do I add a waypoint?"],
     expect(reply_has={0: ["new point"]}, missions=[])),
    ("ask: how to invite", False, True, [], ["how do I invite someone to the project?"],
     expect(reply_has={0: ["settings", "members"]}, missions=[]), False, "home"),
    ("ask: battery", True, True, [], ["what's the robot's battery level?"],
     expect(reply_has={0: ["battery"]}, no_actions=True, missions=[])),
    ("ask: rooms not captured", False, True, [], ["which rooms haven't been captured yet?"],
     expect(reply_has={0: ["room 1", "room 6"]}, missions=[]), False, "home"),
    ("ask: when a room was last scanned", False, True, [], ["when was room 5 last scanned?"],
     expect(reply_has={0: ["7 October"]}, missions=[]), False, "home"),
    ("ask: deleting files", False, True, [], ["delete the photos from room 5"],
     expect(reply_has={0: ["delete"]}, missions=[], commands=[]), False, "files"),
    ("ask: a question, then a trip", False, True, [], ["what did the robot do yesterday?", "ok go to the kitchen and take a photo"],
     expect(missions=[(["kitchen"], ["image"])])),
    ("ask: a question while a schedule is made", False, True, [],
     ["create a schedule called dusk check at the lobby", "who is on this project?", "6pm on Fridays, photos", "yes"],
     expect(schedules={"dusk check": {"time": "18:00", "days": [4], "capture": ["image"]}}, missions=[])),
    # Rooms, as on site: "Room 1" … "Room 6" (waypoints room1 and room2 have no room).
    ("room: misheard room two", True, True, [], ["Open the room to File Explorer"],
     expect(room="room-2", missions=[], model_calls=0), False, "files"),
    ("room: files page for a room", True, True, [], ["Said open the fans page for room 2"],
     expect(room="room-2", missions=[], model_calls=0), False, "files"),
    ("room: photos of a room start nothing", False, True, [], ["show me the photos from room 3"],
     expect(room="room-3", missions=[], model_calls=0), False, "home"),
    ("room: the model opens a room", False, True, [], ["can I see what's been captured in room five lately?"],
     expect(room="room-5", missions=[]), False, "home"),
]

MODEL_CALLS = [0]
_real_chat = assistant_agent.chat_with_tools


def counting_chat(messages, tools):
    MODEL_CALLS[0] += 1
    return _real_chat(messages, tools)


def run(voice, connected, existing, lines, check, running=False, page="robots"):
    MODEL_CALLS[0] = 0
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = Session(engine, expire_on_commit=False)
    op = User(username="operator", password_hash="x", is_admin=True)
    robot = User(username="go2w_001", password_hash="x", is_robot=True)
    project = Project(name="A6 Stern", slug="a6")
    db.add_all([op, robot, project]); db.flush()
    db.add(ProjectMember(project_id=project.id, user_id=robot.id, role="editor"))
    db.add(ProjectMember(project_id=project.id, user_id=op.id, role="owner"))
    ids = {}
    for name in ["room1", "lobby", "kitchen", "corridor", "room2"]:
        point = RobotCapturePoint(project_id=project.id, name=name, map_x=0, map_y=0)
        db.add(point); db.flush(); ids[name] = point.id
    rooms = {}
    for number in range(1, 7):
        rooms[number] = Room(project_id=project.id, name=f"Room {number}", slug=f"room-{number}", sort_order=number)
        db.add(rooms[number])
    db.flush()
    # Files as on site: Room 5 has captures on 7 October 2026, Room 2 on 20 November.
    for room, kind, day, name in [(5, "image", date(2026, 10, 7), "room5-20261007-001.jpg"),
                                  (5, "image", date(2026, 10, 7), "room5-20261007-002.jpg"),
                                  (5, "pointcloud", date(2026, 10, 7), "room5-20261007-003.laz"),
                                  (2, "image", date(2026, 11, 20), "room2-20261120-001.jpg")]:
        db.add(FileAsset(room_id=rooms[room].id, media_type=kind, capture_date=day, original_name=name,
                         display_name=name, bucket_name="files", object_name=f"x/{name}"))
    db.commit()
    for name, enabled in existing:
        create_robot_mission_schedule(RobotMissionScheduleCreateRequest(
            name=name, robot_id="go2w_001", project_slug="a6", capture_point_ids=[ids["room1"], ids["lobby"]],
            local_time="21:00", timezone="Asia/Dubai", weekdays=[0, 1, 2, 3, 4], enabled=enabled,
            capture_mode="panorama", retry_policy={"continue_on_failure": True},
            robot_meta={"capture_outputs": ["image"]}), current_user=op, db=db)
    if running:
        db.add(RobotMission(robot_user_id=robot.id, robot_username=robot.username, project_id=project.id,
                            requested_by_user_id=op.id, status="running", capture_mode="panorama",
                            capture_date=date(2026, 11, 30), waypoints_json=[{"name": "kitchen"}]))
        db.commit()

    state, history, log, times, actions, replies = None, [], [], [], [], []
    for line in lines:
        t = time.time()
        res = handle_message(db=db, user=op, project_slug="a6", robot_id="go2w_001", message=line, state=state,
                             timezone="Asia/Dubai", robot_connected=connected, voice=voice, history=history,
                             agent_model=counting_chat, agent_mode="all", page=page)
        times.append(time.time() - t)
        state = res.state
        actions.append(res.action)
        replies.append(res.reply)
        # The browser sends its last 8 turns (useRobotAssistant.ts).
        history = (history + [{"role": "user", "text": line}, {"role": "assistant", "text": res.reply}])[-8:]
        log.append(f"  U: {line}\n  A ({times[-1]:.1f}s): {res.reply}" + (f"  [{res.action}]" if res.action else ""))
        if CLAIM.search(res.reply) and not res.action:
            log.append("  !! claims an action it didn't take")
    problems = check(db, actions, replies)
    if any("!!" in entry for entry in log):
        problems.append("false action claim")
    return problems, log, times


if __name__ == "__main__":
    passed, total, all_times = 0, 0, []
    for title, voice, connected, existing, lines, check, *extra in SCENARIOS:
        if ONLY and ONLY not in title:
            continue
        total += 1
        problems, log, times = run(voice, connected, existing, lines, check, *extra)
        if title.startswith("ask:"):
            problems += ["a dead end" for entry in log if assistant_facts.leads_nowhere(entry.split("s): ", 1)[-1])]
        all_times += times
        passed += not problems
        print(f"{'PASS' if not problems else 'FAIL'}  {title}  {'; '.join(problems)}")
        print("\n".join(log))
        print()
    all_times.sort()
    print(f"== {MODEL} (all): {passed}/{total} passed; median {all_times[len(all_times)//2]:.1f}s, "
          f"slowest {all_times[-1]:.1f}s per message")
