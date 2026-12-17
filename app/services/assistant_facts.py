"""What the assistant can look up to answer a question: the time, the next scheduled run, the robot's
recent trips, who is on the project, uploads, reports, readings, and how to do things in the app.

The model used to see only the waypoints, schedules and the last capture, so "what time is it?" and
"who uploaded the latest photos?" got "I don't know". Everything here is looked up and worked out in
code (the model gets "today at 21:00", not weekdays to count), and it is only given with a question:
extra lines beside a request change how the model reads it (assistant_agent._facts).
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from datetime import timezone as dt_timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import (
    FileAsset, Measurement, Project, ProjectActivity, ProjectMember, Report, RobotMission, RobotMissionSchedule,
    Room, User,
)
from app.services import assistant_files
from app.services.robot_schedules import _ACTIVE_MISSION_STATUSES, next_schedule_run

MAX_TRIPS = 8
MAX_ACTIVITY = 8
MAX_PEOPLE = 20
MAX_ROOMS = 40
MAX_READINGS = 12


def _naive_utc_now() -> datetime:
    return datetime.now(dt_timezone.utc).replace(tzinfo=None)


def _zone(name: str | None):
    try:
        return ZoneInfo(name or "UTC")
    except (ZoneInfoNotFoundError, ValueError):
        return dt_timezone.utc


def say_day(day: date, today: date) -> str:
    """"today", "yesterday", "tomorrow", else "Monday 14 December 2026"."""
    near = {0: "today", -1: "yesterday", 1: "tomorrow"}.get((day - today).days)
    return near or f"{day:%A} {assistant_files.say_date(day)}"


def say_moment(moment: datetime, zone, today: date) -> str:
    """A stored UTC time in the person's own: "yesterday at 14:02"."""
    local = moment.replace(tzinfo=dt_timezone.utc).astimezone(zone)
    return f"{say_day(local.date(), today)} at {local:%H:%M}"


def _people(db: Session, project: Project) -> list[str]:
    rows = db.execute(
        select(User.username, ProjectMember.role).join(ProjectMember, ProjectMember.user_id == User.id)
        .where(ProjectMember.project_id == project.id, User.is_robot == False)  # noqa: E712
        .order_by(User.username.asc())
    ).all()
    people = [f"{name} ({role})" for name, role in rows]
    owner = db.get(User, project.owner_id) if project.owner_id else None
    if owner is not None and owner.username not in {name for name, _role in rows}:
        people.insert(0, f"{owner.username} (owner)")
    return people


def _rooms(db: Session, project: Project) -> tuple[list[str], list[str]]:
    """Every room's name in the sidebar's order, and the ones with no files yet."""
    rows = db.execute(
        select(Room.name, func.count(FileAsset.id)).outerjoin(FileAsset, FileAsset.room_id == Room.id)
        .where(Room.project_id == project.id).group_by(Room.id, Room.name, Room.sort_order)
        .order_by(Room.sort_order.asc(), Room.name.asc())
    ).all()
    return [name for name, _count in rows], [name for name, count in rows if not count]


def _next_runs(db: Session, project: Project, now: datetime, zone, today: date) -> list[str]:
    runs = []
    for schedule in db.scalars(select(RobotMissionSchedule).where(
            RobotMissionSchedule.project_id == project.id, RobotMissionSchedule.enabled == True)):  # noqa: E712
        upcoming = schedule.next_run_at if schedule.next_run_at and schedule.next_run_at > now else None
        if upcoming is None:
            try:
                upcoming = next_schedule_run(local_time=schedule.local_time, timezone_name=schedule.timezone,
                                             weekdays=list(schedule.weekdays_json or []), after_utc=now)
            except ValueError:
                continue
        runs.append((upcoming, schedule.name))
    return [f"{name} {say_moment(when, zone, today)}" for when, name in sorted(runs)]


def _made_by(db: Session, project: Project) -> list[str]:
    rows = db.execute(
        select(RobotMissionSchedule.name, User.username)
        .join(User, User.id == RobotMissionSchedule.requested_by_user_id)
        .where(RobotMissionSchedule.project_id == project.id).order_by(RobotMissionSchedule.name.asc())
    ).all()
    return [f"{name} by {username}" for name, username in rows]


def _sees_who_did_what(db: Session, project: Project, user: User) -> bool:
    """The app keeps the activity feed from viewers (projects.get_project_activity); so does the chat."""
    if getattr(user, "is_admin", False):
        return True
    return db.scalar(select(ProjectMember.role).where(
        ProjectMember.project_id == project.id, ProjectMember.user_id == user.id)) in ("owner", "editor")


def _trip(mission: RobotMission, zone, today: date, names: bool) -> str:
    steps = sorted(mission.steps, key=lambda step: step.sequence_index)
    stops = ", ".join(step.waypoint_name for step in steps) or "no stops recorded"
    status = {"succeeded": "finished", "cancelled": "cancelled", "stopped": "cancelled"}.get(
        mission.status, "in progress" if mission.status in _ACTIVE_MISSION_STATUSES else mission.status)
    problem = next((f" at {step.waypoint_name}{': ' + step.error_message if step.error_message else ''}"
                    for step in steps if step.status in ("failed", "error", "skipped")), "")
    asked = (f", from the schedule {mission.schedule.name}" if mission.schedule is not None
             else f", sent by {mission.requested_by_user.username}" if names and mission.requested_by_user is not None else "")
    return (f"{say_moment(mission.started_at or mission.created_at, zone, today)}: {stops}, {status}"
            f"{', problem' + problem if problem else ''}{asked}")


def _trips(db: Session, project: Project, zone, today: date, names: bool) -> list[str]:
    missions = db.scalars(select(RobotMission).where(RobotMission.project_id == project.id)
                          .order_by(RobotMission.created_at.desc()).limit(MAX_TRIPS)).all()
    return [_trip(mission, zone, today, names) for mission in missions]


def _counts(db: Session, project: Project, zone, today: date) -> list[str]:
    """Files captured and robot trips today, yesterday, this week (from Monday) and this month."""
    spans = [("today", today, today), ("yesterday", today - timedelta(days=1), today - timedelta(days=1)),
             ("this week", today - timedelta(days=today.weekday()), today), ("this month", today.replace(day=1), today)]
    lines = []
    for label, first, last in spans:
        rows = db.execute(
            assistant_files._files(project).with_only_columns(FileAsset.media_type, func.count())
            .where(FileAsset.capture_date >= first, FileAsset.capture_date <= last).group_by(FileAsset.media_type)
        ).all()
        start, end = (datetime.combine(day, datetime.min.time(), tzinfo=zone).astimezone(dt_timezone.utc)
                      .replace(tzinfo=None) for day in (first, last + timedelta(days=1)))
        trips = db.scalar(select(func.count()).select_from(RobotMission).where(
            RobotMission.project_id == project.id, RobotMission.created_at >= start, RobotMission.created_at < end)) or 0
        files = assistant_files.say_counts({kind: n for kind, n in sorted(rows)})
        lines.append(f"{label} {files}, {trips} robot trip{'s' if trips != 1 else ''}")
    return lines


def _latest_uploads(db: Session, project: Project, zone, today: date, names: bool) -> list[str]:
    files = db.execute(
        assistant_files._files(project).with_only_columns(FileAsset, Room.name)
        .order_by(FileAsset.created_at.desc(), FileAsset.display_name.asc()).limit(3)
    ).all()
    lines = []
    for file, room in files:
        who = (file.metadata_json or {}).get("uploaded_by_username") if names else None
        lines.append(f"{file.display_name} in {room}, captured {assistant_files.say_date(file.capture_date)}, "
                     f"added {say_moment(file.created_at, zone, today)}"
                     f"{f' by {who}' if who else ' (who uploaded it was not recorded)' if names else ''}")
    return lines


def _reports(db: Session, project: Project, user: User, zone, today: date) -> str:
    """How many reports there are, and the person's own: the app only lets people open those."""
    query = (select(Report, FileAsset.display_name, Room.name).join(FileAsset, FileAsset.id == Report.file_id)
             .join(Room, Room.id == FileAsset.room_id).where(Room.project_id == project.id))
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0
    own = query.where(Report.created_by == user.id)
    mine = db.scalar(select(func.count()).select_from(own.subquery())) or 0
    latest = [f"{(report.label or '').strip() or name} ({room}), {say_moment(report.created_at, zone, today)}"
              for report, name, room in db.execute(own.order_by(Report.created_at.desc()).limit(3)).all()]
    return (f"Published reports: {total} in the project, {mine} by the user"
            f"{', latest ' + '; '.join(latest) if latest else ''}.")


def _activity_words(row: ProjectActivity) -> str | None:
    """One activity row in plain words; None for kinds told elsewhere (robot trips) or unknown."""
    data = row.metadata_json or {}
    file, room = data.get("file_name") or "a file", data.get("room_name")
    where = f" in {room}" if room else ""
    if row.action.startswith("upload."):
        return f"uploaded {file}{where}"
    if row.action == "member.add":
        return f"added {data.get('added_username') or 'someone'} to the project"
    if row.action == "member.remove":
        return f"removed {data.get('removed_username') or 'someone'} from the project"
    name = data.get("name") or ""
    return {
        "annotation.create": f"annotated {file}{where}",
        "report.publish": f"published a report on {file}{where}",
        "robot_capture_point.create": f"added the waypoint {name}",
        "robot_capture_point.delete": f"deleted the waypoint {name}",
        "robot_mission_schedule.create": f"created the schedule {name}",
        "robot_mission_schedule.update": f"changed the schedule {name}",
        "robot_mission_schedule.delete": f"deleted the schedule {name}",
        "robot.payload_save": f"set up the payload {data.get('payload_name') or ''}",
        "robot.payload_remove": f"removed the payload {data.get('payload_name') or ''}",
    }.get(row.action)


def _activity(db: Session, project: Project, zone, today: date) -> list[str]:
    rows = db.scalars(select(ProjectActivity).where(ProjectActivity.project_id == project.id)
                      .order_by(ProjectActivity.created_at.desc()).limit(40)).all()
    said: list[str] = []
    for row in rows:
        words = _activity_words(row)
        if words is not None:
            said.append(f"{say_moment(row.created_at, zone, today)} {row.username} {words.strip()}")
        if len(said) == MAX_ACTIVITY:
            break
    return said


def _readings(db: Session, project: Project, zone, today: date) -> list[str]:
    """The latest value of each reading at each waypoint."""
    rows = db.scalars(select(Measurement).where(Measurement.project_id == project.id)
                      .order_by(Measurement.captured_at.desc()).limit(300)).all()
    latest: dict[tuple[Any, str], Measurement] = {}
    for row in rows:
        latest.setdefault((row.waypoint_key or row.waypoint_name, row.name), row)
    return [f"{row.waypoint_name or 'unnamed stop'} {row.name.replace('_', ' ')} {row.value:g}"
            f"{' ' + row.unit if row.unit else ''} ({say_moment(row.captured_at, zone, today)})"
            for row in list(latest.values())[:MAX_READINGS]]


def _some(items: list[str], limit: int, join: str = ", ") -> str:
    return join.join(items[:limit]) + (f" and {len(items) - limit} more" if len(items) > limit else "")


def project_lines(db: Session, project: Project, user: User, timezone: str, today: date,
                  now: datetime | None = None) -> list[str]:
    """Everything above about one project, one line each. `today` is the person's local date."""
    zone = _zone(timezone)
    now = now or _naive_utc_now()
    local = now.replace(tzinfo=dt_timezone.utc).astimezone(zone)
    lines = [f"It is now {local:%H:%M} on {today:%A} {assistant_files.say_date(today)}, the user's local time."]
    if not assistant_files.can_see(db, project, user):
        # People, files and activity are for the project's own people (the chat doesn't check itself).
        return [*lines, "The user has no access to this project's files, people or activity. Tell them so if they ask."]
    people, (rooms, empty) = _people(db, project), _rooms(db, project)
    names = _sees_who_did_what(db, project, user)
    runs, trips = _next_runs(db, project, now, zone, today), _trips(db, project, zone, today, names)
    uploads, readings = _latest_uploads(db, project, zone, today, names), _readings(db, project, zone, today)
    made = _made_by(db, project) if names else []
    activity = _activity(db, project, zone, today) if names else []
    lines += [
        f"Project location: {project.location or 'not filled in'}."
        + (f" Description: {project.description[:300]}" if project.description else ""),
        f"People on the project: {_some(people, MAX_PEOPLE) if people else 'none added yet'}.",
        f"Rooms ({len(rooms)}), which are not waypoints: {_some(rooms, MAX_ROOMS) if rooms else 'none yet'}.",
        *([f"Rooms with no captures yet: {_some(empty, MAX_ROOMS)}."] if empty and len(empty) < len(rooms)
          else ["No room has captures yet."] if empty else ["Every room has captures."] if rooms else []),
        f"Next scheduled runs, soonest first: {_some(runs, 5, '; ') if runs else 'none, no schedule is switched on'}.",
        *([f"Schedules were created: {_some(made, 10)}."] if made else []),
        f"Robot trips, newest first: {'; '.join(trips) if trips else 'none yet'}.",
        f"Files by capture date, and robot trips: {'; '.join(_counts(db, project, zone, today))}.",
        f"Latest files added: {'; '.join(uploads) if uploads else 'none yet'}.",
        _reports(db, project, user, zone, today),
        f"Latest readings from the robot's sensors: {'; '.join(readings) if readings else 'none recorded yet'}.",
        f"Recent activity, newest first: {'; '.join(activity) if activity else 'none yet'}." if names
        else "Who did what is only shown to the project's editors and owners, and the user is a viewer.",
    ]
    return lines


# --- how to do things in the app ------------------------------------------------------------------

# Checked against the screens on 16 December 2026: the words in quotes are what the buttons say. When a
# screen changes, change its line here; a wrong instruction is worse than none.
HOW_TO: list[tuple[str, str]] = [
    (r"upload|import|(?:add|put)\b.*\b(?:files?|photos?|pictures?|images?|videos?|pdfs?|scans?|point ?clouds?)",
     'Upload files: click a day in the sidebar calendar to open the Files page, press "Upload" at the top right, choose '
     "the room and date, drop the files and press Upload. Images, videos, PDFs and LAS or LAZ point clouds work. "
     "Owners and editors can."),
    (r"(?:delete|remove|erase|trash|get rid)\b.*\b(?:files?|photos?|pictures?|images?|videos?|pdfs?|scans?|point ?clouds?|captures?)",
     "Delete files: the assistant can't. On the Files page or in the Room explorer, open the three-dot menu on the "
     'file and choose "Delete", or tick several and press "Delete" at the bottom. Owners and editors can.'),
    (r"download|export|save\b.*\b(?:files?|photos?|images?)|rename|(?:move|edit)\b.*\b(?:files?|photos?|images?)",
     'Download files: tick them on the Files page or in the Room explorer and press "Download" at the bottom. '
     "Files can't be renamed or moved to another room."),
    (r"waypoints?|capture points?|new point|saved points?",
     'Waypoints: on the Robot missions page\'s Route tab, press "New point", click the map, drag to set which way the '
     'robot faces, name it and press "Save". Rename or delete one from the three-dot menu under "Saved points". It '
     "needs a robot map. Owners and editors can."),
    (r"reports?|publish|drafts?",
     'Reports: open an image, panorama or point cloud, fill in "Report Builder" beside it and press "Publish PDF". Your '
     "own reports are on the Profile page under Reports. A report on two dates is made in the Compare view."),
    (r"compar|side by side|two dates|before and after|difference between (?:two )?(?:dates|days|captures)",
     'Compare two dates: press "Compare" at the top, then pick a date and a file in each panel, both from the same room. '
     '"Lock views" moves images together.'),
    (r"members?|invite|team|people|someone|colleague|permissions?|roles?|access",
     'People: on the project home page press "Settings", then "Members", search for their username or email, choose '
     'Viewer, Editor or Owner and press "Add". They need a SiteScope account first; there are no email invitations. '
     "Only owners and admins can."),
    (r"(?:new|create|make|start|add)\b.*\bproject|project settings|(?:edit|change|rename|archive|delete)\b.*\bproject|location",
     'Projects: "All projects" in the sidebar, then "New project". To change the name, description or location, press '
     '"Settings" on the project home page, then "Edit". Only owners and admins can change a project.'),
    (r"(?:add|new|create|rename|delete|remove|make)\b.*\brooms?",
     'Rooms: on the project home page press "Settings", then "Setup". Add a room there, rename it with the pencil or '
     "delete it, which also deletes its files. Owners and admins can."),
    (r"annotat|pins?|mark(?:ing|up)?|comments?|notes?|measur|distance|area",
     'Annotate: open an image, press "New Annotation", click the spot, write the note and press "Save". Measure: open a '
     'point cloud and use "Move & Measure" in its controls for a distance, area or point.'),
    (r"(?:pair|add|register|set ?up|new|link)\b.*\brobots?",
     'Add a robot: on the Robot missions page press "Pair robot", choose the robot and project, create the pairing token '
     "and run the command it shows on the robot. Owners and admins can; a brand-new robot first needs an account from "
     "an admin."),
    (r"\bmaps?\b|mapping",
     'Robot map: on the project home page press "Settings", then "Setup", "Robot map", "Record a new map", and drive the '
     "robot around with its controller, ending where it started. A map file can be uploaded there too."),
    (r"schedules?|recurring|automatic",
     "Schedules: just tell the assistant, or use the Schedules tab on the Robot missions page, where each one has "
     '"Edit", "Run now" and an on/off switch.'),
    (r"history|past (?:captures?|missions?|trips?)|progress|live|track|follow|where\b.*\brobot|robot\b.*\bposition",
     "Follow the robot: on the Robot missions page, Progress shows the capture step by step, Live map shows where the "
     "robot is while it is connected, and History has past captures with their files."),
    (r"payloads?|sensors?|thermal|devices?|attach",
     'Add a payload: plug it into the robot, then on the Robot missions page press "Add payload", pick the device, name '
     'it, press "Test" and "Save". Owners and admins can, while the robot is online.'),
    (r"password|log ?in|sign ?in|log ?out|sign ?out|username|my (?:email|account|profile)",
     'Account: to change a password, sign out from the menu under your name, press "Forgot password?" on the sign-in '
     "page and follow the emailed link. The username and email can't be changed in the app."),
    (r"descri(?:be|ption)|\bai\b|analy[sz]e",
     'AI description: open a normal (not 360) image and press "Generate Description" above it.'),
    (r"search|find|look ?up|locate",
     "Search: use the search box at the top, with a file name, a room name or a date like 2026-10-07."),
    (r"activity|audit|who did|what'?s new|what has changed",
     "Activity: the Profile page's Activity tab, for editors and owners."),
    (r"readings?|temperature|humidity|measurements?|charts?|over time|trend",
     "Readings over time: the Measurements tab in the Room explorer or on the Files page, which appears once the robot "
     "has recorded some."),
]
# Asked for often, and not in SiteScope: said so, with the nearest thing there is.
NOT_THERE: list[tuple[str, str]] = [
    (r"where\b.*\b(?:robot|it)\b|robot\b.*\b(?:position|location)",
     "The robot's exact position isn't in these facts: the Live map tab on the Robot missions page shows it while the "
     "robot is connected."),
    (r"batter|charg|power left", "SiteScope doesn't show the robot's battery level. Check it on the robot or its controller."),
    (r"percent|how far|progress|on track|on schedule|behind|finished|complete|done",
     "SiteScope has no percent-complete figure for a project. The nearest is comparing captures of the same room from "
     "two dates in the Compare view."),
    (r"weather|rain|wind|hot outside|forecast", "SiteScope has no weather information. A weather app or site has it."),
    (r"how many workers|on site today|budget|costs?|invoices?|deliver",
     "SiteScope has no workforce, budget or delivery records."),
]
CAN_DO = (
    "What you can do for the user: send the robot to waypoints to take photos or scans, stop, connect or disconnect it; "
    "create, pause, resume, run or delete schedules; open any page, room, day or file in the app; say what the robot did, "
    "what runs next, what was captured where, who is on the project and what happened lately; explain how to do things in "
    "the app; and answer construction questions. You can't delete, upload or edit files.")
_CAN_DO_RE = re.compile(r"\bwhat (?:else )?(?:can|could|do) you\b|\b(?:who|what) are you\b|\bwhat can i (?:ask|say|do)\b|"
                        r"\bhelp me with\b|\bwhat .*\byou (?:help|do)\b|\bhow do (?:you|i use you) work\b", re.I)
_HOW_RE = re.compile(r"\b(?:how|where|can i|can we|could i|may i|show me how|way to|steps?|help|possible)\b", re.I)


def how_to_lines(said: str, *, is_admin: bool = False, everything: bool = False) -> list[str]:
    """The steps a question is about (at most three), or all of them for a second look. What the app
    doesn't have is said whenever it's asked for."""
    missing = [words for pattern, words in NOT_THERE if everything or re.search(rf"\b(?:{pattern})", said, re.I)]
    steps: list[str] = []
    if everything:
        steps = [words for _pattern, words in HOW_TO]
    elif _HOW_RE.search(said):
        steps = [words for pattern, words in HOW_TO if re.search(rf"\b(?:{pattern})", said, re.I)][:3]
    admin = ["The user is an admin, so they can do what owners can."] if steps and is_admin else []
    can_do = [CAN_DO] if everything or _CAN_DO_RE.search(said) else []
    return [*can_do, *(["How to do things in the app (the user does these, not you):"] if steps else []), *steps, *admin, *missing]


# --- is it a question? ------------------------------------------------------------------------

_LEAD_IN_RE = re.compile(
    r"^\s*(?:(?:ok(?:ay)?|so|and|but|hey|hi|well|um+|uh+|please|now|also|alright|right)\b[\s,.!]*)+", re.I)
# "Do you know who...", "can you tell me when...", "tell me what...": the question is what follows.
_ASKED_INDIRECTLY_RE = re.compile(
    r"^\s*(?:(?:do you (?:know|remember|have any idea)|any idea|i (?:want|need|would like|'?d like) to know|"
    r"i wonder|(?:can|could|would|will) you (?:please )?(?:tell|explain|remind|say)(?: to)?(?: me| us)?|"
    r"(?:tell|explain|remind)(?: to)?(?: me| us)?)\b[\s,]*)", re.I)
_ASKS_RE = re.compile(
    r"^\s*(?:what|what's|whats|who|who's|whos|whose|when|when's|where|where's|wheres|why|which|how|how's|hows|"
    r"is|are|was|were|do|does|did|has|have|had|am|any|anything|anyone)\b", re.I)
# "Can I upload videos?" asks; "can you stop the robot?" and "can it go to the kitchen?" are requests.
_MAY_I_RE = re.compile(r"^\s*(?:can|could|may|should) (?:i|we|someone|anyone|people)\b", re.I)


def is_question(text: str) -> bool:
    """Whether a message only asks for information, so looked-up facts can be added beside it."""
    said = _LEAD_IN_RE.sub("", text or "", count=1)
    indirect = _ASKED_INDIRECTLY_RE.match(said)
    if indirect:
        return bool(said[indirect.end():].strip())
    return bool(_ASKS_RE.match(said) or _MAY_I_RE.match(said))


# --- replies that lead nowhere ------------------------------------------------------------------

_DEAD_END_RE = re.compile(
    r"\b(?:I|we)(?:'m| am)? (?:really |just |honestly )?(?:"
    r"do(?:n't| not) (?:currently |actually )?(?:know|have (?:any |a |the |that |enough |access to |this |specific )?"
    r"(?:information|info|details?|data|access|records?|knowledge|way|tools?|ability))|"
    r"not (?:entirely |really |quite )?(?:sure|aware|able to (?:see|tell|say|access))|"
    r"(?:can't|cannot|can not|couldn't) (?:see|tell|say|access|check|answer)|have no (?:information|idea|data|way|access))\b"
    r"|\b(?:no|isn't any|is no) information (?:about|on|available)\b|\bunknown to me\b", re.I)
# "I'm not sure what you mean. Which room?" is asking back, which is fine.
_ASKING_BACK_RE = re.compile(r"\b(?:what you (?:mean|said|want|need)|which (?:one|room|waypoint|schedule)|understood?)\b", re.I)


def is_dead_end(reply: str) -> bool:
    """"I don't know", with or without words around it."""
    said = (reply or "").replace("’", "'")
    return bool(_DEAD_END_RE.search(said)) and not _ASKING_BACK_RE.search(said)


def leads_nowhere(reply: str) -> bool:
    """A dead end with nothing useful after it ("SiteScope has no readings yet. You can ..." is fine)."""
    return is_dead_end(reply) and len(reply.split()) < 12
