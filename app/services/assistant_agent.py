"""The language model in charge of the assistant's conversation (prototype).

The rule-based assistant in robot_assistant.py only understands the phrasings it was written for.
Here a larger model talks with the person and acts through tools, so it can follow corrections,
misheard words and answers given out of order. The code still decides what is real:

- Every tool checks what it's given (waypoints exist and are on the current map, capture types are
  available on the robot right now, a schedule exists, a time is clear from the person's own
  words) and hands back problems instead of acting on bad values.
- Actions go through the existing coded paths and their checks: trips through the same questions
  and endpoint as before ("Should I connect it?", a busy robot), schedule changes through the
  coded "Delete ...? It can't be undone." confirmation, and everything through the same endpoints
  and permission checks as the robots page.
- A new schedule is read back from the draft itself before it is created, and only an unchanged,
  read-back draft with an answer that isn't "no" can be created.
- Stop, a plain "cancel" and the coded yes/no questions never wait for the model.

ASSISTANT_AGENT picks how much the model runs: "off" (the rule-based assistant), "schedules"
(only creating a schedule) or "all". When the model can't be reached, the rules carry on.
"""

from __future__ import annotations

import difflib
import json
import logging
import re
from datetime import date
from typing import Any, Callable

import httpx

from app.api.robot_missions import create_robot_mission_schedule
from app.config import get_settings
from app.schemas import RobotMissionScheduleCreateRequest
from app.services import assistant_facts
from app.services import robot_assistant as ra
from app.services import robot_maps

logger = logging.getLogger(__name__)

INTENT = "agent"
MODES = ("off", "schedules", "all")
MAX_MODEL_CALLS = 5
MAX_TURNS = 12
FIELDS = ("name", "waypoints", "time", "weekdays", "capture")
QUESTIONS = {
    "name": "What should I call the schedule?",
    "waypoints": "Which waypoints should it visit, in order?",
    "time": "What time should it run?",
    "weekdays": "Which days should it run?",
    "capture": "What should it capture at each stop?",
}
QUESTION_AFTER_READ_BACK = "Shall I create it and switch it on?"
CAPTURE_PROBLEM = "The robot can't capture a"
NOTHING_DONE = "I haven't done anything yet."
# A room is only opened for a message about looking at something; a bare "room 1" is an answer.
_LOOKING_RE = re.compile(r"\b(open|show|see|look|looked|view|display|bring up|pull up|explorer|files?|captures|"
                         r"photos|pictures|images|scans)\b", re.I)
# Captures as things to look at ("the photos from room 5"), which alone don't make a message a trip.
_CAPTURE_NOUNS_RE = re.compile(r"\b(captures?|photos?|pictures?|images?|scans?|360|panoramas?|point ?clouds?)\b",
                               re.I)
NUDGE = ("You returned nothing. Respond to the user's last message: call a tool if they asked for "
         "something or gave an answer (a misheard phrase may still contain one), otherwise reply to them.")
NOT_SAVED = ("That change was NOT saved, and the user hasn't heard your reply. Call set_fields with what they asked "
             "for, or if you aren't sure what they meant, ask them. Never say you changed something you didn't.")
# Besides robot_assistant's checks: "your schedule is created", "it's now switched on".
_DONE_CLAIM_RE = re.compile(
    r"\b(is|was|it'?s) (now|all) (created|set up|switched on|turned on|enabled)\b|\b(it'?s|is) (been )?(created|set up)\b",
    re.I,
)

_REAL_ACTION_CLAIM_RE = re.compile(
    r"\b(I'?ve|I have|I just|has been|have been)\s+(now\s+|just\s+|already\s+)?(created|scheduled|sent|started|"
    r"connected|disconnected|stopped|dispatched|enabled|switched on|deleted|paused|resumed)\b",
    re.I,
)

# One model call: (messages, tools) -> the model's message ({"content", "tool_calls"}), or None when unreachable.
AgentModel = Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any] | None]


def _tool(name: str, description: str, properties: dict[str, Any] | None = None,
          required: list[str] | None = None) -> dict[str, Any]:
    parameters: dict[str, Any] = {"type": "object", "properties": properties or {}}
    if required:
        parameters["required"] = required
    return {"type": "function", "function": {"name": name, "description": description, "parameters": parameters}}


_CAPTURE_PARAM = {
    "type": "array", "items": {"type": "string"},
    "description": "image (360° image), pointcloud, both, or another payload's output id from the facts.",
}
# Plain words only: an earlier description with quoted examples made gemma4:26b return empty replies
# to some one-sentence schedules (scripts/assistant_live_eval.py, 2026-12-09).
_SAFETY_PARAM = {
    "type": "boolean",
    "description": "true to turn on the PPE safety check, false to leave it off. Only if the user mentioned it.",
}
SCHEDULE_TOOLS = [
    _tool("set_fields",
          "Set or change fields of the schedule being drafted. Pass only the fields the user gave or changed. "
          "Lists replace the current value, so to add or remove a day pass the full new list.",
          {
              "start_over": {"type": "boolean",
                             "description": "true when the user wants a new, different schedule while one is "
                                            "being drafted: the draft is cleared before the other fields are set."},
              "name": {"type": "string", "description": "The schedule's name."},
              "waypoints": {"type": "array", "items": {"type": "string"},
                            "description": "Waypoint names in visiting order, as listed in the facts."},
              "time": {"type": "string", "description": "Time of day, 24-hour HH:MM."},
              "weekdays": {"type": "array", "items": {"type": "string"},
                           "description": "English day names, e.g. [\"Monday\", \"Friday\"]."},
              "capture": {**_CAPTURE_PARAM, "description": "What to capture at each stop: image, pointcloud, both, "
                                                           "or another payload's output id from the facts."},
              "safety_check": _SAFETY_PARAM,
          }),
    _tool("propose_schedule",
          "When every field of the draft is filled: read the finished schedule back to the user and ask to create it."),
    _tool("create_schedule",
          "Create the drafted schedule. Only after propose_schedule, when the user agreed to that exact schedule.",
          {"enable": {"type": "boolean",
                      "description": "true to switch it on (the default), false if the user wants it kept off."}},
          ["enable"]),
    _tool("discard_draft", "The user no longer wants the schedule being drafted."),
]
ROBOT_TOOLS = [
    _tool("start_trip",
          "Send the robot now to one or more waypoints, capturing at each. The app asks about anything missing, "
          "about connecting the robot, and refuses when the robot is busy.",
          {"waypoints": {"type": "array", "items": {"type": "string"},
                         "description": "Waypoint names in visiting order, as listed in the facts."},
           "capture": {**_CAPTURE_PARAM, "description": "Only if the user said what to capture."},
           "safety_check": _SAFETY_PARAM},
          ["waypoints"]),
    _tool("manage_schedule",
          "Delete, pause, resume or run now a saved schedule, or turn its PPE safety check on or off "
          "(safety_on / safety_off). Deleting is confirmed with the user by the app.",
          {"action": {"type": "string", "enum": ["delete", "pause", "resume", "run_now", "safety_on", "safety_off"]},
           "schedule": {"type": "string", "description": "The schedule's name, as listed in the facts."}},
          ["action", "schedule"]),
    _tool("connect_robot", "Connect the robot (bring it online)."),
    _tool("disconnect_robot", "Disconnect the robot (take it offline), or stop it connecting."),
    _tool("stop_robot", "Stop the capture the robot is running, or stop it returning."),
    _tool("open_tab", "Show one of the Robot missions page's tabs, opening that page first if needed.",
          {"tab": {"type": "string", "enum": list(ra.TAB_LABELS)}}, ["tab"]),
    _tool("open_page", "Show another page of the app. It only changes what the user sees; the robot doesn't move.",
          {"page": {"type": "string", "enum": list(ra.PAGE_LABELS),
                    "description": "home (the project home page), files, robots "
                                   "(Robot missions), compare, room_explorer, profile or admin (Admin panel)."},
           "room": {"type": "string",
                    "description": "A room of the project as the user named it (\"room 2\"), to open the "
                                   "Room explorer at it. Only for looking at a room, never for the robot."},
           "date": {"type": "string",
                    "description": "With page files: the day to show, as YYYY-MM-DD."}},
          ["page"]),
]

SCHEDULE_RULES = """Creating a schedule (a name, waypoints visited in order, a time of day, the days of the week it runs, and what to capture at each stop):
- Whenever the user gives or changes anything, call set_fields with just those fields, all of them in one call: check the message for each of name, waypoints, time, days and capture. Work out the full new value yourself: "add Friday" to Monday and Tuesday is ["Monday", "Tuesday", "Friday"].
- set_fields tells you what is still missing and any problems. If there is a problem, say what it is in a few words ("There's no waypoint called roof terrace.") and ask about it. Otherwise ask for the next missing field in one short, natural question. Don't list every field at once.
- If the time doesn't say morning or evening and it could be either, ask.
- When nothing is missing, call propose_schedule. Don't describe the schedule yourself.
- After the proposal, if the user agrees, call create_schedule (enable false only if they want it kept off). If they change something, call set_fields instead.
- If they ask for a new or different schedule while one is being drafted, call set_fields with start_over true (plus anything they gave for the new one).
- If they no longer want the schedule, call discard_draft.
- The PPE safety check (hard hats and hi-vis on the 360° images) is optional: pass safety_check in set_fields only when the user mentions it, and never ask about it."""

CAPTURE_WORDS = """Capture words: "photo", "picture", "360" and "image" mean image; "scan", "3D", "lidar" and "point cloud" mean pointcloud; "both" or "everything" means both. Data from the robot's other payloads (a thermal image, say) is passed as that output's id from the facts; never swap it for a photo. When the facts say a payload setting is still missing, ask for it in the facts' words."""

SPEECH = """The user may be speaking, and speech recognition mishears words: "Bose" or "board" usually means both, "month day" means Monday, "room one" is room1, "casual call" can be "schedule called". Use the names in the facts and what was just asked to make sense of it. If you really can't tell, ask."""

PROMPT_SCHEDULES = """You are SiteScope's assistant, helping someone on a construction site set up a recurring capture schedule for the site robot.

{schedule_rules}
- {capture_words}
- {speech}
- Never say a schedule was created, changed or switched on unless create_schedule said so.
- Reply in plain text with no lists, markdown or emoji. {length}

Facts:
{facts}"""

PROMPT_ALL = """You are SiteScope's assistant, a friendly, helpful assistant for people on a construction project. You can talk about anything: small talk, general questions, and construction topics such as materials, methods, safety and terminology. Don't open with a greeting unless the person greeted you.

You also control the site robot through tools. Mention the robot only when it's relevant.
- To send the robot somewhere now, call start_trip. Pass capture only if the user said what to capture.
- To delete, pause, resume or run a saved schedule now, call manage_schedule with its name from the facts.
- The PPE safety check (hard hats and hi-vis on the 360° images) can be on for a trip or a schedule: pass safety_check to start_trip or set_fields only when the user mentions it. To switch it for a saved schedule, call manage_schedule with safety_on or safety_off.
- "Every Monday", "each day" or "daily" means a schedule, not a trip.
- The only thing you can create is a schedule, so "create X" or "make X" names a new schedule: for "make a morning check", call set_fields with name "Morning check" straight away and don't ask for a name. Use anything the user said just before it (a waypoint, a time) in the schedule too.
- connect_robot, disconnect_robot, stop_robot and open_tab do what they say. open_tab shows a tab of the Robot missions page: Route, Schedules, Progress, Live map or History.
- To show another page of the app (the project home page, Files, Robot missions, Compare, Room explorer, Profile or the Admin panel), call open_page. To show the captures of one of the rooms in the facts, call open_page with page room_explorer and that room. Pages and rooms are screens in the app and waypoints are places on site: open_page never moves the robot, and start_trip is only for waypoints.
- Answer questions about this project, its robot, people, files and schedules, and how to do things in the app, from the facts: give the answer first, in plain words. Never make up a name, number, date, button or page.
- Never leave someone with "I don't know". If the facts don't have exactly what they asked, say in a few words what SiteScope doesn't have, then give the closest thing the facts do say or where to look. Questions that aren't about this project, you answer from what you know.
- Never say you did something (sent, started, scheduled, created, deleted, paused, connected, stopped, opened) unless a tool just did it. You cannot see the page.

{schedule_rules}

{capture_words}

{speech}

Reply in plain text with no lists, markdown or emoji. {length}

Facts:
{facts}"""


# The second look at a question whose first answer led nowhere: every fact there is, and no tools.
PROMPT_ANSWER = """You are SiteScope's assistant, a friendly, helpful assistant for people on a construction project. Answer the user's last message from the facts below.

- Give the answer first, in plain words.
- If the facts don't have exactly what they asked, say in a few words what SiteScope doesn't have, then give the closest useful thing the facts do say, or where in the app to look. Never answer only "I don't know" or "I'm not sure".
- Questions that aren't about this project (materials, methods, safety, general knowledge), answer from what you know.
- Never make up a name, number, date, button or page that isn't in the facts.
- You can't do anything in this reply, so never say you did. You cannot see the page.

{speech}

Reply in plain text with no lists, markdown or emoji. {length}

Facts:
{facts}"""


def chat_with_tools(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any] | None:
    settings = get_settings()
    try:
        response = httpx.post(
            settings.assistant_api_url,
            json={
                "model": settings.assistant_agent_model,
                "messages": messages,
                "tools": tools,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.2, "num_ctx": 8192, "num_predict": 400},
            },
            timeout=90,
        )
        response.raise_for_status()
        return response.json()["message"]
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        logger.warning("Assistant agent call failed: %s", exc)
        return None


def mode() -> str:
    value = (get_settings().assistant_agent or "off").strip().lower()
    return value if value in MODES else "off"


# --- the schedule draft ---------------------------------------------------------------------


def _empty_draft() -> dict[str, Any]:
    return {"name": None, "waypoints": [], "time": None, "weekdays": [], "capture": []}


def _missing(draft: dict[str, Any]) -> list[str]:
    missing = [key for key in FIELDS if not draft.get(key)]
    if not missing and _missing_setting(draft) is not None:
        missing.append("settings")
    return missing


def _missing_setting(draft: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """The first setting without a default that a payload in the draft still needs."""
    _order, missing, _defaults = ra._capture_order(draft.get("capture") or [], draft.get("payload_settings"))
    return missing[0] if missing else None


def _question(draft: dict[str, Any], key: str) -> str:
    if key == "settings":
        pending = _missing_setting(draft)
        if pending is not None:
            return ra._setting_question(*pending)
    return QUESTIONS.get(key, QUESTION_AFTER_READ_BACK)


# A reply about the time or days ("make it 9am instead") is not the answer to a setting question.
_OTHER_FIELD_RE = re.compile(
    r"\b\d{1,2}(:\d{2})?\s*(am|pm|a\.m\.|p\.m\.)\b|\b\d{1,2}:\d{2}\b|\b(o'?clock|noon|midnight|morning|evening|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekdays?|weekends?|daily|every)\b",
    re.I,
)


def _fill_settings(ctx: ra._Context, draft: dict[str, Any], text: str, asked: dict[str, Any] | None) -> dict[str, Any]:
    """Payload settings said in this message ("a 15-second front video"), or the answer to the
    setting question just asked. Waypoint and schedule names never count ("front door")."""
    if not draft.get("capture"):
        return draft
    names = [p.name for p in ctx.points] + ([str(draft["name"])] if draft.get("name") else [])
    clean = ra._without_names(text, names)
    order, _missing, _defaults = ra._capture_order(draft["capture"], draft.get("payload_settings"))
    chosen = {k: dict(v) for k, v in (draft.get("payload_settings") or {}).items()}
    for item in order:
        for setting in ra._payload_settings_for(item["id"]):
            if setting.get("outputs") and not any(o in setting["outputs"] for o in item["outputs"]):
                continue
            if setting["key"] in chosen.get(item["id"], {}):
                continue
            value = ra._setting_from_text(setting, clean)
            if value is None and asked and asked == {"payload_id": item["id"], "key": setting["key"]} \
                    and len(clean.split()) <= 6 and not _OTHER_FIELD_RE.search(clean):
                value = ra._parse_setting(setting, clean)
            if value is not None:
                chosen.setdefault(item["id"], {})[setting["key"]] = value
    return {**draft, "payload_settings": chosen} if chosen != (draft.get("payload_settings") or {}) else draft


def _settings_view(draft: dict[str, Any]) -> str:
    """ "Thermal camera: colour palette Rainbow, frames to average 4" for read-backs and facts."""
    order, _missing, _defaults = ra._capture_order(draft.get("capture") or [], draft.get("payload_settings"))
    parts = []
    for item in order:
        said = []
        for setting in ra._payload_settings_for(item["id"]):
            if setting["key"] in item["settings"]:
                value = item["settings"][setting["key"]]
                label = next((o["label"] for o in setting.get("options") or [] if o["value"] == value), value)
                unit = f" {setting['unit']}" if setting.get("unit") else ""
                said.append(f"{setting['label'].lower()} {label}{unit}")
        if said:
            parts.append(f"{ra._payload_name(item['id'])}: {', '.join(said)}")
    return "; ".join(parts)


def _draft_view(ctx: ra._Context, draft: dict[str, Any]) -> dict[str, Any]:
    """The draft as the model reads it: names, not ids."""
    return {
        "name": draft.get("name"),
        "waypoints": ctx.names(draft.get("waypoints") or []),
        "time": draft.get("time"),
        "weekdays": [ra.WEEKDAY_NAMES[day] for day in draft.get("weekdays") or []],
        "capture": draft.get("capture") or [],
        "payload_settings": _settings_view(draft) or None,
        "safety_check": draft.get("safety_check") is True,
    }


def _current_points(ctx: ra._Context) -> list:
    return [point for point in ctx.points if not robot_maps.is_retired(point, ctx.project)]


def _check_waypoints(ctx: ra._Context, values: list[Any]) -> tuple[list[str] | None, list[str]]:
    ids, problems = [], []
    for value in values:
        point, suggestions = ra.match_points(str(value), ctx.points)
        if point is None:
            close = f" Closest: {ra._join([p.name for p in suggestions], 'or')}." if suggestions else ""
            problems.append(f'There is no waypoint called "{value}".{close}')
        elif point.id in ids:
            problems.append(f"A route can visit {point.name} only once.")
        elif robot_maps.is_retired(point, ctx.project):
            # The endpoints refuse these; say so now, not after every other question.
            problems.append(f"{point.name} was placed on an older robot map, so the robot can't use it. "
                            "Ask for a different waypoint.")
        else:
            ids.append(point.id)
    return (ids if ids and not problems else None), problems


# Anything that could be the person giving a time. The rule parser can't read every way of saying
# one ("half past six"), so a time is only refused when nothing like this was said at all.
_TIME_WORDS_RE = re.compile(
    r"\d|\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|"
    r"noon|midday|midnight|o'?clock|half|quarter|a\.?m\.?|p\.?m\.?)\b",
    re.I,
)
NO_TIME_SAID = "The user hasn't said a time yet. Ask what time it should run."


def _time_said(ctx: ra._Context, said: str, earlier: str) -> bool:
    """Whether this message or the person's recent ones could hold a time. Waypoint names don't
    count: "room 1" is not one o'clock."""
    words = f"{earlier} {said}"
    for point in sorted(ctx.points, key=lambda p: len(p.name), reverse=True):
        # "room1" is also said "room 1" or "room-1".
        parts = re.split(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", point.name)
        words = re.sub(r"[\s-]*".join(re.escape(part) for part in parts), " ", words, flags=re.I)
    return bool(_TIME_WORDS_RE.search(words))


def _check_time(value: Any, said: str = "") -> tuple[str | None, list[str]]:
    text = str(value).strip()
    match = re.fullmatch(r"([01]?\d|2[0-3])[:.]([0-5]\d)", text)
    if match:
        hhmm = f"{int(match.group(1)):02d}:{match.group(2)}"
        # The model writes "at 7" as a clean "07:00"; the person's own words decide whether that's clear.
        heard = ra.read_time(said, None)
        if hhmm in heard.candidates:
            return None, [f'The user said "{said}", which could be {ra._join(heard.candidates, "or")}: ask which.']
        return hhmm, []
    reading = ra.read_time(text, None, expect_time=True)
    if reading.value:
        return reading.value, []
    if reading.candidates:
        return None, [f"{text} could be {ra._join(reading.candidates, 'or')}: ask which."]
    return None, [f'"{text}" is not a time of day.']


_DAY_GROUP_RE = re.compile(r"\b(week ?days?|work ?days|working days|week ?ends?|every ?day|everyday|daily)\b", re.I)
_DAY_NAMES = [name.lower() for name in ra.WEEKDAY_NAMES]
# Words that start an edit of the days: "add saturday", "remove wednesday", "friday instead of monday".
_EDIT_RE = re.compile(rf"(?P<add>{ra._ADD_RE.pattern})|(?P<remove>{ra._REMOVE_RE.pattern}|\binstead of\b|"
                      r"\brather than\b|\bbut not\b|\bexcept\b)", re.I)


def _days_named(text: str) -> set[int]:
    """Days named in the text, misspelt ones included ("wedensday"), which speech and typing produce."""
    days = set(ra.parse_weekdays(text) or [])
    for word in re.findall(r"[a-z]{5,}", text.lower()):
        close = difflib.get_close_matches(word, _DAY_NAMES, n=1, cutoff=0.75)
        if close:
            days.add(_DAY_NAMES.index(close[0]))
    return days


def _days_after_edit(current: list[int], said: str) -> list[int] | None:
    """The days after "remove wednesday and add saturday and monday", worked out from the words, or
    None when the message isn't only adding and removing days. Models drop untouched days here."""
    if not current:
        return None
    matches = list(_EDIT_RE.finditer(said))
    if not matches or _days_named(said[:matches[0].start()]):
        return None  # days named outside an add/remove ("Monday, and add Friday") replace: the model's call
    days, edited = set(current), False
    for match, after in zip(matches, matches[1:] + [None]):
        named = _days_named(said[match.end():after.start() if after else len(said)])
        if named:
            edited = True
            days = days - named if match.group("remove") else days | named
    return sorted(days) if edited and days else None


_DAY_EDIT_RE = re.compile(
    r"\W*(?:(?:and|also|please|now|then|okay|ok)\W+)*(?P<edit>add|include|remove|drop|delete|take (?:out|off))\s+(?:on\s+)?"
    r"(?P<word>[a-z]{4,})(?:\s+(?:too|also|as well|please))*\W*", re.I)


def _misheard_day(ctx: ra._Context, draft: dict[str, Any], text: str) -> int | None:
    """"Add Fright": the day an add or remove most likely meant, to ask about. Never used unasked."""
    match = _DAY_EDIT_RE.fullmatch(text)
    if not match or _days_named(text) or ra._names_in_text(text, ctx.points):
        return None
    word = match["word"].lower()
    if difflib.get_close_matches(word, [point.name.lower() for point in ctx.points], n=1, cutoff=0.6):
        return None
    removing = bool(ra._REMOVE_RE.search(match["edit"]))
    for index, day in enumerate(_DAY_NAMES):
        if word[:3] == day[:3] and difflib.SequenceMatcher(None, word, day).ratio() >= 0.5:
            return index if (index in (draft.get("weekdays") or [])) == removing else None
    return None


_DAY_QUESTION_RE = re.compile(r"\b(?:(?:did|do) you mean|add|include|remove|drop)\b", re.I)


def _day_guess(draft: dict[str, Any], text: str, reply: str) -> str | None:
    """What a "yes" to this reply stands for ("add Friday"), when the reply asks about a day. Days
    only change when the person names them, so without this a "yes" changed nothing."""
    asked = next((part for part in reversed(re.split(r"(?<=[.!?])\s+", reply)) if part.endswith("?")), "")
    days = ra.parse_weekdays(asked) if _DAY_QUESTION_RE.search(asked) and not re.search(r"\bor\b", asked, re.I) else None
    if not days:
        return None
    named = ra._join([ra.WEEKDAY_NAMES[day] for day in days])
    for words in (asked, text):
        if ra._REMOVE_RE.search(words):
            return f"remove {named}"
        if ra._ADD_RE.search(words):
            return f"add {named}"
    return named if draft.get("weekdays") else f"add {named}"


def _days_after_yes(draft: dict[str, Any], guess: str) -> list[int] | None:
    """The days once "add Friday" is agreed to; None when it's for the model ("Friday": instead or too?)."""
    if not draft.get("weekdays"):
        return ra.parse_weekdays(guess) if guess.startswith("add ") else None
    return _days_after_edit(draft["weekdays"], guess)


_ONLY_YES_RE = re.compile(r"(?:\W*\b(?:please|that'?s|right|correct|yes|exactly|i|did|do|add|remove|it|that)\b)*\W*", re.I)


def _only_yes(text: str) -> bool:
    match = ra._YES_RE.match(text)
    return bool(match and _ONLY_YES_RE.fullmatch(text[match.end():]))


# The model saying it changed the schedule being drafted.
_EDIT_CLAIM_RE = re.compile(
    r"\b(?:I'?ve|I have|I)\s+(?:(?:now|just|also|already)\s+)*(?:updated|added|removed|changed|set|renamed|included|"
    r"replaced|dropped|switched)\b|\b(?:has|have) (?:now |just |already )?been (?:updated|added|removed|changed|included)\b|"
    r"^(?:got it|okay|ok|sure|done)\W+(?:it'?s |that'?s )?(?:now )?(?:on|for|every)\b", re.I)
_REMOVED_RE = re.compile(r"\b(?:removed|dropped)\b", re.I)
_ADDED_RE = re.compile(r"\b(?:added|included)\b", re.I)


def _claimed_days(reply: str, draft: dict[str, Any]) -> tuple[str, list[int]] | None:
    """(what it says it did: "add", "remove" or "" for unclear, days) when the draft says otherwise."""
    current = set(draft.get("weekdays") or [])
    for part in re.split(r"(?<=[.!?])\s+", reply):
        if part.endswith("?") or not _EDIT_CLAIM_RE.search(part):
            continue
        days = set(ra.parse_weekdays(part) or [])
        removed, added = _REMOVED_RE.search(part), _ADDED_RE.search(part)
        if removed and added:
            continue  # which day is which isn't clear; the code says what changed either way
        if wrong := (days & current if removed else days - current):
            return ("remove" if removed else "add" if added else ""), sorted(wrong)
    return None


def _claims_edit(reply: str) -> bool:
    return any(not part.endswith("?") and _ACK_SENTENCE_RE.match(_ACK_WORD_RE.sub("", part, count=1))
               for part in re.split(r"(?<=[.!?])\s+", reply))


def _check_weekdays(values: list[Any], said: str = "", current: list[int] | None = None) -> tuple[list[int] | None, list[str]]:
    days: set[int] = set()
    for value in values:
        if isinstance(value, int) and 0 <= value <= 6:
            days.add(value)
            continue
        found = ra.parse_weekdays(str(value))
        if not found:
            return None, [f'"{value}" is not a day of the week.']
        days.update(found)
    clash = ra.weekday_clash(said)
    if clash:
        # "Monday, Tuesday and Sunday … everyday": the code picked every day here once and the model
        # later switched back. Which one is the person's call.
        named = ra.describe_days(clash)
        # Asking anything else first here made the model skip this question.
        return None, [f'The user said both {named} and every day. Ask which days they want: {named}, or every day.']
    if current and sorted(days) != sorted(current) and not _days_named(said) and not _DAY_GROUP_RE.search(said):
        # Days only change when the person names days: a message about the waypoints once changed them.
        return None, [f"The user didn't mention days in that message, so the days stay {ra.describe_days(current)}."]
    edited = _days_after_edit(current or [], said)
    if edited is not None:
        return edited, []
    # Models miscount "every weekday" and the like; the person's own words decide those.
    heard = ra.parse_weekdays(said) if _DAY_GROUP_RE.search(said) else None
    if heard and sorted(days) != heard and not (ra._ADD_RE.search(said) or ra._REMOVE_RE.search(said)):
        return None, [f'The user said "{said}", which means {ra.describe_days(heard)}, '
                      f"not {ra.describe_days(sorted(days))}. Use {ra.describe_days(heard)}."]
    return (sorted(days) or None), []


def _check_capture(ctx: ra._Context, values: list[Any]) -> tuple[list[str] | None, list[str]]:
    known = [c["output"] for c in ctx.captures]
    ids = [str(value) for value in values if str(value) in known and str(value) not in ("image", "pointcloud")]
    words = " ".join(str(value) for value in values if str(value) not in ids)
    said = ra.detect_capture(words.replace("pointcloud", "point cloud"), allow_both=True) if words.strip() else []
    for output in ids:
        # Same as the words in rule mode: naming a payload's data orders all of that payload's
        # data ("a thermal image" is the thermal camera's image and its radiometric frame).
        group = ra._payload_group_of(output)
        said += [o for o in (group["outputs"] if group else [output]) if o not in said]
    if not said:
        return None, [f"Capture must be image, pointcloud or both, not {values}."]
    available = ctx.available_captures()
    blocked = [output for output in said if output not in available]
    if blocked:
        capability = ctx.capture_capability(blocked[0]) or {}
        reason = ra._sentence(capability.get("reason")) or "It isn't available."
        return None, [f"{CAPTURE_PROBLEM} {ra._capture_label(blocked[0])} right now: {reason}"]
    # The person asked for another payload's data (a thermal image) and the model passed
    # something else: never swap it for a photo without asking (flexible payload data).
    user_text = getattr(ctx, "user_text", "") or ""
    if user_text:
        asked = [o for o in ra.detect_capture(user_text) if o not in ("image", "pointcloud")]
        if asked and not any(o in said for o in asked):
            labels = ra._join([ra._capture_label(o) for o in ra._choice_outputs(ctx, asked)])
            return None, [f"The user asked for {labels}: pass {ra._join(asked, 'or')} in capture. "
                          "Don't capture something else instead."]
        missing = ra.missing_payload_note(ctx.robot_id, user_text)
        if missing:
            return None, [f"{missing} Don't capture something else instead: tell the user and ask what to do."]
    return said, []


def _check_name(ctx: ra._Context, value: Any, said: str = "") -> tuple[str | None, list[str]]:
    name = ra._clean_schedule_name(str(value))
    if not name:
        return None, ["The name is empty."]
    point, _ = ra.match_points(said, ctx.points)
    if point is not None and ra.normalize_name(name) == ra.normalize_name(point.name):
        # A message that is only a waypoint's name answers "where?", not "what's it called?".
        return None, [f'"{said}" is a waypoint. Use it as a waypoint, and ask for the name again.']
    if any(ra.normalize_name(s.name) == ra.normalize_name(name) for s in ra._schedules(ctx)):
        return None, [f'A schedule called "{name}" already exists: ask for another name.']
    return name, []


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def set_fields(ctx: ra._Context, draft: dict[str, Any], args: dict[str, Any],
               said: str = "", earlier: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """(new draft, result for the model). Only values that pass their check change the draft.
    `said` is the person's message, for checks the model's tidied-up values would hide; `earlier`
    their recent messages before it (None: not known, so a time isn't checked against the words)."""
    draft = _empty_draft() if args.get("start_over") is True else {**draft}
    problems: list[str] = []

    def check_time(value: Any) -> tuple[str | None, list[str]]:
        # Live, "a schedule called fixcheck at the kitchen on Wednesday" came back with 00:00.
        if earlier is not None and value != draft.get("time") and not _time_said(ctx, said, earlier):
            return None, [NO_TIME_SAID]
        return _check_time(value, said)

    checks = {
        "name": lambda v: _check_name(ctx, v, said),
        "waypoints": lambda v: _check_waypoints(ctx, _as_list(v)),
        "time": check_time,
        "weekdays": lambda v: _check_weekdays(_as_list(v), said, draft.get("weekdays")),
        "capture": lambda v: _check_capture(ctx, _as_list(v)),
    }
    for key, check in checks.items():
        if args.get(key) in (None, "", []):
            continue
        value, found = check(args[key])
        problems += found
        if value is not None and not found:
            draft[key] = value
    # optional, never asked for: the PPE safety check (only when the user mentioned it)
    if isinstance(args.get("safety_check"), bool):
        draft["safety_check"] = args["safety_check"]
    if draft.get("safety_check") is True and draft.get("capture") and "image" not in draft["capture"]:
        problems.append(f"{ra.SAFETY_NEEDS_IMAGE}: ask whether to add image capture or leave the safety check off.")
    draft = _fill_settings(ctx, draft, said, None)
    missing = _missing(draft)
    result = {"draft": _draft_view(ctx, draft), "missing": missing, "problems": problems}
    if "settings" in missing:
        result["ask_next"] = _question(draft, "settings")
    return draft, result


def summary(ctx: ra._Context, draft: dict[str, Any]) -> str:
    route = ra._join(ctx.names(draft["waypoints"]))
    settings = _settings_view(draft)
    safety = ", with the safety check" if draft.get("safety_check") is True and "image" in draft["capture"] else ""
    return (f'"{draft["name"]}": {route}, {ra.describe_when(draft["time"], draft["weekdays"])}, '
            f"capturing {ra.describe_schedule_capture(draft['capture'])}"
            + (f" ({settings})" if settings else "") + safety)


def create(ctx: ra._Context, draft: dict[str, Any], enable: bool) -> ra.AssistantResult:
    capture = draft["capture"]
    robot_meta, capture_mode, defaults_note = ra._robot_meta_for(capture, draft.get("payload_settings"))
    robot_meta, safety_note = ra.safety_meta(draft, capture, robot_meta)
    schedule = create_robot_mission_schedule(
        RobotMissionScheduleCreateRequest(
            name=draft["name"],
            robot_id=ctx.robot_id,
            project_slug=ctx.project.slug,
            capture_point_ids=draft["waypoints"],
            local_time=draft["time"],
            timezone=ctx.timezone,
            weekdays=draft["weekdays"],
            enabled=enable,
            capture_mode=capture_mode,
            retry_policy={"continue_on_failure": True},
            robot_meta=robot_meta,
        ),
        current_user=ctx.user,
        db=ctx.db,
    )
    when = ra.describe_when(draft["time"], draft["weekdays"])
    reply = (f'Created "{schedule.name}" and switched it on. It runs {when}.' if enable
             else f'Created "{schedule.name}". It\'s switched off for now; you can turn it on from the Schedules tab.')
    reply += defaults_note
    if robot_meta.get("safety_check"):
        reply += " Its 360° photos will get the safety check."
    reply += safety_note
    if not ctx.voice:
        reply += f" {ra.DEFAULT_FIELDS_NOTE}"
    return ra.AssistantResult(reply=reply, state=None, action={"type": "schedule_created", "schedule_id": schedule.id})


# --- robot tools ----------------------------------------------------------------------------


def _start_trip(ctx: ra._Context, args: dict[str, Any], said: str = "") -> ra.AssistantResult | dict[str, Any]:
    """Hands a checked trip to the coded flow, which asks what's missing, connects and starts it."""
    names = [str(name) for name in _as_list(args.get("waypoints") or []) if str(name).strip()]
    if not names:
        return {"error": "No waypoints given: ask where the robot should go."}
    room = ra._room_request(ctx, said, None)
    if room is not None and room.room is not None:
        return {"error": f"The user asked to see {ctx.room_label(room.room)} in the Room explorer, not to send "
                         "the robot. Call open_page instead."}
    page = ra._page_request(ctx, said)
    if page is not None and not ra._TRIP_WORD_RE.search(said):
        # They asked for a page of the app. The model must not turn that into a trip.
        return {"error": f"The user asked to see the {ra.PAGE_LABELS[page.page]}, not to send the robot. "
                         "Call open_page instead."}
    ids, problems = _check_waypoints(ctx, names)
    capture: list[str] = []
    if args.get("capture"):
        capture, capture_problems = _check_capture(ctx, _as_list(args["capture"]))
        problems += capture_problems
    if problems or not ids:
        return {"problems": problems}
    trip = {"intent": "go_to", "waypoints": [{"query": n, "id": i} for n, i in zip(ctx.names(ids), ids)],
            "capture": capture or []}
    if isinstance(args.get("safety_check"), bool):
        trip["safety_check"] = args["safety_check"]
    return ra._advance(ctx, trip)


def _schedule_named(ctx: ra._Context, name: str):
    schedules = ra._schedules(ctx)
    key = ra.normalize_name(name)
    if not key:
        return None
    exact = [s for s in schedules if ra.normalize_name(s.name) == key or ra._name_in(name, s.name)]
    if len(exact) == 1:
        return exact[0]
    close = difflib.get_close_matches(key, [ra.normalize_name(s.name) for s in schedules], n=1, cutoff=0.75)
    return next((s for s in schedules if close and ra.normalize_name(s.name) == close[0]), None)


def _manage(ctx: ra._Context, args: dict[str, Any]) -> ra.AssistantResult | dict[str, Any]:
    action = {"delete": "delete", "pause": "pause", "resume": "resume", "run_now": "run",
              "safety_on": "safety_on", "safety_off": "safety_off"}.get(str(args.get("action")))
    if action is None:
        return {"error": "action must be delete, pause, resume, run_now, safety_on or safety_off."}
    name = str(args.get("schedule") or "")
    schedule = _schedule_named(ctx, name)
    if schedule is None:
        names = ", ".join(s.name for s in ra._schedules(ctx)) or "none"
        return {"error": f'There is no schedule called "{name}". The schedules are: {names}.'}
    return ra._manage_schedule(ctx, None, action, schedule)


# --- the conversation -----------------------------------------------------------------------


def _schedule_line(schedule) -> str:
    when = ra.describe_when(schedule.local_time, list(schedule.weekdays_json or []))
    safety = ", safety check on" if (schedule.robot_meta_json or {}).get("safety_check") is True else ""
    return f"{schedule.name} ({when}, {'on' if schedule.enabled else 'paused'}{safety})"


_FILES_ASKED_RE = re.compile(r"\b(files?|captures?|captured|uploads?|uploaded|photos?|pictures?|images?|"
                             r"point ?clouds?|videos?|pdfs?|scans?|scanned|photographed|dates?|days?)\b", re.I)


def _files_lines(ctx: ra._Context) -> list[str]:
    """The project's files by room and its latest days with captures, for questions about them."""
    today = f"Today is {ra.assistant_files.say_date(ra._today(ctx))}."
    if not ra.assistant_files.can_see(ctx.db, ctx.project, ctx.user):
        return [today, "The user has no access to this project's files."]
    rooms = ra.assistant_files.room_summaries(ctx.db, ctx.project)
    days = [ra.assistant_files.say_date(day) for day in ra.assistant_files.recent_days(ctx.db, ctx.project)]
    return [
        today,
        f"Files by room (rooms not listed have none): {'; '.join(rooms) if rooms else 'no files yet'}.",
        f"Latest days with captures: {', '.join(days) if days else 'none'}. "
        "To show one, call open_page with page files and that date.",
    ]


_ROBOTS_ASKED_RE = re.compile(r"\b(robots?|go2w\w*|devices?|authenticated|registered|paired)\b", re.I)


def _robots_line(robots: list[str]) -> str:
    return (f"Robots added to this project ({len(robots)}): {', '.join(robots) if robots else 'none'}. "
            "The robot picker in the chat switches between them.")


def _listed_rooms(ctx: ra._Context, waypoints: list[str], said: str, drafting: bool) -> list[str]:
    """Rooms the model is told about, only when the message is about looking at something. Shown
    beside the waypoints otherwise, room names pull the model away from the robot: "go to room 2 and
    take a photo" stops being a trip to room2, and "room 1" stops being the waypoint a schedule
    asked for. A room named like a waypoint ("Room 1" beside "room1") is never listed. "Open room 1"
    is matched in code anyway (robot_assistant._room_request)."""
    if drafting or not _LOOKING_RE.search(said) or ra._ROBOT_DO_RE.search(said) or ra._TRIP_WORD_RE.search(
            _CAPTURE_NOUNS_RE.sub("", said)):
        return []
    taken = {ra.normalize_name(name) for name in waypoints}
    return [name for name in ctx.room_names.values() if ra.normalize_name(name) not in taken]


def _looked_up(ctx: ra._Context, said: str, *, everything: bool = False) -> list[str]:
    """What assistant_facts knows for a question; `everything` is for the second look."""
    return [
        *assistant_facts.project_lines(ctx.db, ctx.project, ctx.user, ctx.timezone, ra._today(ctx)),
        *assistant_facts.how_to_lines(said, is_admin=bool(getattr(ctx.user, "is_admin", False)), everything=everything),
    ]


def is_drafting(state: dict[str, Any]) -> bool:
    return any((state.get("draft") or {}).get(key) for key in FIELDS)


def _facts(ctx: ra._Context, state: dict[str, Any], everything: bool, said: str = "", *, answering: bool = False) -> str:
    """`answering`: the model has no tools and can only answer (the second look)."""
    draft = state["draft"]
    asked = answering or (everything and not is_drafting(state) and assistant_facts.is_question(said))
    names = [point.name for point in _current_points(ctx)]
    lines = [
        f"Project: {ctx.project.name}.",
        *([ra.page_fact(ctx)] if ctx.page and everything else []),
        f"Waypoints ({len(names)}): {', '.join(names) if names else 'none yet'}.",
        *([f"Rooms to look at in the Room explorer (screens, not places the robot goes): {', '.join(rooms)}."]
          if everything and (rooms := _listed_rooms(ctx, names, said, any(draft.get(key) for key in FIELDS)))
          else []),
        ra.capture_status(ctx) if asked else f"What the robot can capture right now: {ra.capture_options(ctx)}",
        # Only when asked about the files: an extra line changes how the model reads other requests.
        *(_files_lines(ctx) if everything and _FILES_ASKED_RE.search(said) and not (
            ra._ROBOT_DO_RE.search(said) or ra._SCHEDULE_TALK_RE.search(said) or any(draft.get(k) for k in FIELDS))
          else []),
    ]
    others = [c for c in ctx.captures if c["output"] not in ("image", "pointcloud") and c["available"]]
    if others and (ctx.robot_connected or not asked):
        lines.append("Other payload outputs (pass the id in capture): " + "; ".join(
            f"{c['output']} = {c['label']} from the {c.get('payload_name') or c.get('payload_id')}" for c in others) + ".")
    if everything:
        connection = ("connected" if ctx.robot_connected
                      else "connecting" if ra._connecting(ctx) is not None else "not connected")
        schedules = [_schedule_line(s) for s in ra._schedules(ctx)]
        lines += [
            f"Robot: {ctx.robot_id}, {connection}.",
            # Only when asked about robots: an extra line here changed how the model reads other
            # requests ("scan it" in a new schedule stopped meaning a point cloud).
            *([_robots_line(ra.project_robots(ctx))] if _ROBOTS_ASKED_RE.search(said) else []),
            f"Robot status: {ra._status_reply(ctx)}",
            f"Schedules ({len(schedules)}): {'; '.join(schedules) if schedules else 'none'}.",
        ]
        # Only beside a question: facts next to a request change how the model reads the request.
        if assistant_facts.is_question(said) and not any(draft.get(key) for key in FIELDS):
            lines += _looked_up(ctx, said)
    else:
        lines.append(f"Existing schedules: {', '.join(s.name for s in ra._schedules(ctx)) or 'none'}.")
    if not everything or any(draft.get(key) for key in FIELDS):
        lines += [
            f"Schedule being drafted: {json.dumps(_draft_view(ctx, draft))}.",
            f"Still missing from it: {', '.join(_missing(draft)) or 'nothing'}."
            + (f" Ask: {_question(draft, 'settings')}" if "settings" in _missing(draft) else ""),
            f"The finished schedule was just read back to the user: {'yes' if state.get('proposed') else 'no'}.",
        ]
    return "\n".join(lines)


def _asking(state: dict[str, Any], reply: str) -> ra.AssistantResult:
    """Keep the conversation open. The reply doubles as the question re-asked after a side trip.
    When a payload setting is what's missing, the next message is read as its answer."""
    pending = _missing_setting(state.get("draft") or {}) if "settings" in _missing(state.get("draft") or {}) else None
    asked = {"payload_id": pending[0], "key": pending[1]["key"]} if pending else None
    return ra.AssistantResult(reply=reply, state={**state, "question": reply, "reask": reply, "asked_setting": asked})


def _fallback(ctx: ra._Context, state: dict[str, Any], text: str) -> ra.AssistantResult:
    """The model can't be reached: carry the draft on in the rule-based flow, using this message
    as the answer to its next question when it is one."""
    draft = state["draft"]
    rule_state = {
        "intent": "create_schedule",
        "name": draft.get("name"),
        "waypoints": [{"query": name, "id": point_id}
                      for name, point_id in zip(ctx.names(draft["waypoints"]), draft["waypoints"])],
        "time": draft.get("time"),
        "weekdays": draft.get("weekdays") or [],
        "capture": draft.get("capture") or [],
        "payload_settings": draft.get("payload_settings") or {},
    }
    asked = ra._advance(ctx, rule_state)
    if not asked.state or not asked.state.get("awaiting"):
        return asked
    unreachable = ra._LazyParse(lambda *_: None, text, None)
    answered = ra._fill_slot(ctx, asked.state, text, unreachable)
    return answered if answered is not None else asked


NOT_IN_SITESCOPE = ("SiteScope doesn't have that. I can tell you about this project's files, rooms, people, reports and "
                    "recent activity, what the robot has done and when it runs next, or how to do something in the app.")


def _second_look(ctx: ra._Context, state: dict[str, Any], text: str, model: AgentModel) -> str:
    """The model said "I don't know": ask again with everything SiteScope knows and no tools, so
    nothing can happen by it. A reply that still leads nowhere is replaced by what can be asked."""
    length = ("Your reply is spoken aloud: one short sentence, two if it helps." if ctx.voice
              else "Keep it to one to three short sentences.")
    facts = "\n".join([_facts(ctx, state, True, answering=True), *_files_lines(ctx), *_looked_up(ctx, text, everything=True)])
    messages: list[dict[str, Any]] = [{"role": "system", "content": PROMPT_ANSWER.format(
        speech=SPEECH, length=length, facts=facts)}]
    for turn in ctx.history[-4:]:
        content = str(turn.get("text") or "")[:600]
        if content:
            messages.append({"role": "assistant" if turn.get("role") == "assistant" else "user", "content": content})
    messages.append({"role": "user", "content": text})
    message = model(messages, [])
    reply = ra._plain_text((message or {}).get("content") or "")
    if not reply or assistant_facts.leads_nowhere(reply) or ra._ACTION_CLAIM_RE.search(reply) or _DONE_CLAIM_RE.search(reply):
        logger.info("Assistant had no answer to %r: %r", text, reply)
        return NOT_IN_SITESCOPE
    return reply


def _new_state() -> dict[str, Any]:
    return {"intent": INTENT, "awaiting": "agent", "draft": _empty_draft(), "proposed": False}


def start(ctx: ra._Context, text: str, model: AgentModel | None = None) -> ra.AssistantResult:
    """'schedules' mode: a schedule request starts the model's conversation."""
    return reply_to(ctx, _new_state(), text, model)  # type: ignore[return-value]


def reply_to(ctx: ra._Context, state: dict[str, Any] | None, text: str,
             model: AgentModel | None = None) -> ra.AssistantResult | None:
    """One user message. In 'all' mode, None means the model can't be reached and nothing is
    being drafted: the rule-based assistant should answer instead."""
    model = model or chat_with_tools
    everything = ctx.agent_mode == "all"
    state = state if state and state.get("intent") == INTENT else _new_state()
    proposed_before = bool(state.get("proposed"))
    state = {**state, "draft": {**_empty_draft(), **(state.get("draft") or {})}, "proposed": False}
    answered = _fill_settings(ctx, state["draft"], text, state.get("asked_setting"))
    if answered != state["draft"]:
        proposed_before = False  # a changed schedule must be read back again
        state = {**state, "draft": answered}
    start_draft = state["draft"]
    guess, heard = state.get("day_guess"), text
    state = {**state, "day_guess": None}
    if isinstance(guess, str) and ra.yes_or_no(text) == "yes":
        # "Did you mean Friday?" "Yes": a yes to the day, never to creating the schedule.
        proposed_before = False
        heard = f"{text}, {guess}"
        if days := _days_after_yes(state["draft"], guess):
            state = {**state, "draft": {**state["draft"], "weekdays": days}}
            if _only_yes(text):
                return _day_changed(ctx, start_draft, state)
    elif is_drafting(state) and (day := _misheard_day(ctx, state["draft"], text)) is not None:
        return _ask_day(state, text, [day])
    length = ("Your replies are spoken aloud: one short sentence." if ctx.voice
              else "Keep replies to one or two short sentences, longer only when a question needs it.")
    prompt = PROMPT_ALL if everything else PROMPT_SCHEDULES
    messages: list[dict[str, Any]] = [{
        "role": "system",
        "content": prompt.format(schedule_rules=SCHEDULE_RULES, capture_words=CAPTURE_WORDS, speech=SPEECH, length=length,
                                 facts=_facts(ctx, {**state, "proposed": proposed_before}, everything, text)),
    }]
    for turn in ctx.history[-MAX_TURNS:]:
        content = str(turn.get("text") or "")[:600]
        if content:
            messages.append({"role": "assistant" if turn.get("role") == "assistant" else "user", "content": content})
    messages.append({"role": "user", "content": text})
    tools = SCHEDULE_TOOLS + ROBOT_TOOLS if everything else SCHEDULE_TOOLS

    earlier = " ".join(str(turn.get("text") or "") for turn in ctx.history[-MAX_TURNS:] if turn.get("role") != "assistant")
    reply = ""
    nudged = False
    saved = False  # set_fields took everything it was given
    acted = False  # a tool ran this turn, so an empty answer after it is fine
    started_over = False  # a new, still empty schedule is being drafted
    tab_action: dict[str, Any] | None = None
    # Capture types asked for but unavailable: a read-back says why, so a dropped one isn't a
    # surprise. From the person's own words too, since the model may quietly leave one out.
    ctx.user_text = text  # for _check_capture: what the person actually asked for
    notes = _unavailable_asked(ctx, text)
    for _ in range(MAX_MODEL_CALLS):
        message = model(messages, tools)
        if message is None:
            if everything and not any(state["draft"].get(key) for key in FIELDS):
                return None
            return _fallback(ctx, state, text)
        calls = message.get("tool_calls") or []
        if not calls:
            reply = ra._plain_text(message.get("content") or "")
            if not reply and not nudged and not acted:
                # Models sometimes return nothing; once, ask again before giving up on them.
                nudged = True
                messages.append({"role": "system", "content": NUDGE})
                continue
            # After editing the draft, "I've added Friday" is true; claims of real actions never are.
            claim_re = _REAL_ACTION_CLAIM_RE if acted else ra._ACTION_CLAIM_RE
            if claim_re.search(reply) or _DONE_CLAIM_RE.search(reply):
                logger.info("Assistant agent claimed an action and was replaced: %r", reply)
                reply = NOTHING_DONE
            elif is_drafting(state) and (claimed := _claimed_days(reply, state["draft"])):
                # Live, "add Fright" was answered "I've added Friday" with nothing saved.
                logger.info("Assistant agent claimed days that aren't saved: %r", reply)
                edit, days = claimed
                meant = _days_after_edit(state["draft"].get("weekdays") or [], text)
                if meant is None or meant == state["draft"].get("weekdays"):
                    asked = _ask_day(state, text, days, edit)
                    asked.reply = _with_changes(ctx, start_draft, state["draft"], asked.reply, asked.reply)
                    asked.action = tab_action
                    return asked
                state = {**state, "draft": {**state["draft"], "weekdays": meant}}
                proposed_before = False
                missing_now = _missing(state["draft"])
                reply = _question(state["draft"], missing_now[0]) if missing_now else ""
            elif is_drafting(state) and state["draft"] == start_draft and not saved and not tab_action and _claims_edit(reply):
                logger.info("Assistant agent claimed an edit that isn't saved: %r", reply)
                if not nudged:
                    nudged = True
                    messages += [{"role": "assistant", "content": reply}, {"role": "system", "content": NOT_SAVED}]
                    continue
                reply = NOTHING_DONE
            elif everything and assistant_facts.is_dead_end(reply):
                reply = _second_look(ctx, state, text, model)
                missing_now = _missing(state["draft"])
                if any(state["draft"].get(key) for key in FIELDS) and missing_now:
                    # The schedule being drafted is still waiting for its next answer.
                    reply = f"{ra._without_questions(reply)} {_question(state['draft'], missing_now[0])}".strip()
            break

        messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
        acted = True
        for call in calls:
            name = (call.get("function") or {}).get("name")
            args = (call.get("function") or {}).get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    args = {}
            if not any(tool["function"]["name"] == name for tool in tools):
                result: dict[str, Any] = {"error": f"There is no tool called {name}."}
            elif name == "set_fields":
                if args.get("start_over") is True and not _NEW_SCHEDULE_RE.search(text):
                    # Live, "also change the name to X" was taken as a new schedule and wiped the
                    # route. Only the person's words start over; otherwise these are edits.
                    args = {**args, "start_over": False}
                draft, result = set_fields(ctx, state["draft"], args, said=heard, earlier=earlier)
                saved = not result["problems"]
                notes += [problem for problem in result["problems"] if problem.startswith(CAPTURE_PROBLEM)]
                if draft != state["draft"]:
                    proposed_before = False  # a changed schedule must be read back again
                started_over = started_over or args.get("start_over") is True
                state = {**state, "draft": draft}
            elif name == "propose_schedule":
                missing = _missing(state["draft"])
                if missing:
                    result = {"error": f"Still missing: {', '.join(missing)}. Ask for it first."}
                elif proposed_before and ra.yes_or_no(text) == "yes" and not _create_refusal(state, text, True):
                    # Asked to read back what was just read back and agreed to: the yes stands.
                    return create(ctx, state["draft"], True)
                elif proposed_before:
                    result = {"error": "This exact schedule was already read back and the user has answered. "
                                       "Call create_schedule if they agreed, or set_fields if they changed something."}
                else:
                    return _propose(ctx, state, notes)
            elif name == "create_schedule":
                refusal = _create_refusal(state, text, proposed_before)
                if refusal:
                    result = {"error": refusal}
                else:
                    return create(ctx, state["draft"], args.get("enable") is not False)
            elif name == "discard_draft":
                return ra._done("OK, I won't create it.")
            elif name == "open_tab":
                tab = str(args.get("tab"))
                if tab not in ra.TAB_LABELS:
                    result = {"error": f"tab must be one of {', '.join(ra.TAB_LABELS)}."}
                else:
                    tab_action = {"type": "open_tab", "tab": tab}
                    result = {"opened": f"the {ra.TAB_LABELS[tab]} tab"}
            elif name == "open_page":
                page = str(args.get("page"))
                asked_room = str(args.get("room") or "").strip()
                rooms = ra.rooms_named(ctx, asked_room) if asked_room else []
                drafting_now = any(state["draft"].get(key) for key in FIELDS)
                if asked_room and (drafting_now or not _LOOKING_RE.search(text) or ra._ROBOT_DO_RE.search(text)
                                   or (ra._MOVE_VERB_RE.search(text) and ra._TRIP_WORD_RE.search(text))):
                    # "go to room 2 and take a photo", or "room 1" as the answer while a schedule is
                    # drafted: the name is a waypoint for the robot, never a room to look at.
                    point = ra.match_points(asked_room, ctx.points)[0]
                    waypoint = f"the waypoint {point.name}" if point is not None else "a waypoint from the facts"
                    result = {"error": f"{asked_room} here means {waypoint} for the robot, not a room to open. "
                                       f"Use start_trip or set_fields with {waypoint}."}
                elif asked_room and len(rooms) != 1:
                    result = {"error": f"There's no single room called {asked_room}. Rooms: "
                                       f"{', '.join(ctx.room_names.values()) or 'none'}."}
                elif rooms:
                    tab_action = {"type": "open_page", "page": "room_explorer", "room": rooms[0]}
                    result = {"opened": f"{ctx.room_label(rooms[0])} in the Room explorer"}
                elif page == "files" and args.get("date"):
                    try:
                        day = date.fromisoformat(str(args["date"]).strip())
                    except ValueError:
                        day = None
                    opened = ra._open_date(ctx, day, None) if day else None
                    if opened is None:
                        result = {"error": "date must be YYYY-MM-DD."}
                    elif opened.action is None:
                        result = {"error": f"{opened.reply} Tell the user."}
                    else:
                        tab_action = opened.action
                        result = {"opened": opened.reply}
                elif page not in ra.PAGE_LABELS:
                    result = {"error": f"page must be one of {', '.join(ra.PAGE_LABELS)}."}
                elif page in ra.ADMIN_PAGES and not getattr(ctx.user, "is_admin", False):
                    result = {"error": f"Only admins can open the {ra.PAGE_LABELS[page]}. Tell the user."}
                elif ctx.page == page:
                    result = {"note": f"The user is on the {ra.PAGE_LABELS[page]} already."}
                else:
                    tab_action = {"type": "open_page", "page": page}
                    result = {"opened": f"the {ra.PAGE_LABELS[page]}"}
            else:
                # The robot tools hand over to the coded paths, which reply themselves.
                done = {
                    "start_trip": lambda: _start_trip(ctx, args, text),
                    "manage_schedule": lambda: _manage(ctx, args),
                    "connect_robot": lambda: ra._connect(ctx),
                    "disconnect_robot": lambda: ra._disconnect(ctx),
                    "stop_robot": lambda: ra._stop(ctx, None, text),
                }[name]()
                if isinstance(done, ra.AssistantResult):
                    if tab_action and done.action is None:
                        done.action = tab_action
                    return done
                result = done
            messages.append({"role": "tool", "tool_name": name or "", "content": json.dumps(result)})

    drafting = any(state["draft"].get(key) for key in FIELDS) or proposed_before or started_over
    if everything and not drafting:
        # Plain conversation: nothing to keep between messages.
        if tab_action and reply in ("", NOTHING_DONE):
            if tab_action.get("room"):
                reply = f"Opened {ctx.room_label(tab_action['room'])} in the Room explorer."
            elif tab_action["type"] == "open_page":
                reply = f"Opened the {ra.PAGE_LABELS[tab_action['page']]}."
            else:
                reply = f"Opened the {ra.TAB_LABELS[tab_action['tab']]} tab."
        elif reply == NOTHING_DONE:
            reply = ("I haven't done anything yet. Tell me what you'd like, such as where to send the robot "
                     "or which schedule to change, and I'll take care of it.")
        elif not reply:
            reply = "Sorry, I didn't catch that. What would you like to do?"
        return ra.AssistantResult(reply=reply, state=None, action=tab_action)

    # A schedule that just became complete, or changed after it was read back, is read back now:
    # the model doesn't get to skip that.
    missing = _missing(state["draft"])
    still_proposed = proposed_before and state["draft"] == start_draft
    if not missing and not still_proposed:
        asked = _propose(ctx, state, notes)
    else:
        if reply in ("", NOTHING_DONE):
            question = QUESTION_AFTER_READ_BACK if not missing else _question(state["draft"], missing[0])
            reply = f"I haven't created it yet. {question}" if reply else question
        clash = ra.weekday_clash(text)
        if clash and "weekdays" in missing and "every day" not in reply.lower():
            # Told to ask which days, the model sometimes asked about something else instead.
            reply = f"Should it run on {ra.describe_days(clash)}, or every day?"
        asked = _asking({**state, "proposed": still_proposed, "day_guess": _day_guess(state["draft"], text, reply)}, reply)
        # Say what this message changed, so an edit made while a question is open isn't silent.
        # The question re-asked after a side trip stays without it.
        asked.reply = _with_changes(ctx, start_draft, state["draft"], reply,
                                    _question(state["draft"], missing[0]) if missing else QUESTION_AFTER_READ_BACK)
    asked.action = tab_action
    return asked


_NEW_SCHEDULE_RE = re.compile(
    r"\b(new|another|different|other|second|fresh|start (over|again)|from scratch|scrap|"
    r"(create|make|set up|start|add) (a|an))\b",
    re.I,
)

# The model's own "Got it" or "I've added the corridor." in front of the code's confirmation.
_ACK_WORD_RE = re.compile(r"^(?:got it|okay|ok|sure|alright|all right|great|perfect|noted|understood)\b[,.!]?\s*", re.I)
_ACK_SENTENCE_RE = re.compile(
    r"^(?:I'?ve|I have)\s+(?:now\s+|just\s+|also\s+)?(?:updated|added|removed|changed|set|renamed|included|"
    r"replaced|dropped|switched|made)\b[^.!?]*[.!]\s*",
    re.I,
)


def _as_rule_plan(draft: dict[str, Any]) -> dict[str, Any]:
    """The draft in the rule-based flow's shape, for its wording of what changed."""
    return {"intent": "create_schedule", "name": draft.get("name"),
            "waypoints": [{"id": point_id} for point_id in draft.get("waypoints") or []],
            "time": draft.get("time"), "weekdays": draft.get("weekdays") or [], "capture": draft.get("capture") or []}


def _with_changes(ctx: ra._Context, before: dict[str, Any], after: dict[str, Any], reply: str,
                  question: str) -> str:
    """'Got it, route kitchen → corridor. What time should it run?': the change, said by the code.
    `question` is asked when the model's reply was nothing but its own note of the change."""
    changes = ra._describe_changes(ctx, _as_rule_plan(before), _as_rule_plan(after), None)
    if not changes:
        return reply
    rest = _ACK_WORD_RE.sub("", reply.strip(), count=1)
    while (shorter := _ACK_SENTENCE_RE.sub("", rest, count=1)) != rest:
        rest = shorter
    rest = rest.strip() or question
    return f"Got it, {changes}. {rest[:1].upper()}{rest[1:]}"


def _ask_day(state: dict[str, Any], text: str, days: list[int], edit: str = "") -> ra.AssistantResult:
    reply = f"Did you mean {ra._join([ra.WEEKDAY_NAMES[day] for day in days])}?"
    guess = _day_guess(state["draft"], text if ra._ADD_RE.search(text) or ra._REMOVE_RE.search(text) else edit, reply)
    return _asking({**state, "proposed": False, "day_guess": guess}, reply)


def _day_changed(ctx: ra._Context, before: dict[str, Any], state: dict[str, Any]) -> ra.AssistantResult:
    missing = _missing(state["draft"])
    if not missing:
        return _propose(ctx, state)
    question = _question(state["draft"], missing[0])
    return _asking(state, _with_changes(ctx, before, state["draft"], question, question))


def _unavailable_asked(ctx: ra._Context, text: str) -> list[str]:
    said = ra.detect_capture(ra._BOTH_MISHEARD_RE.sub("both", text), allow_both=True)
    return [problem for output in said if output not in ctx.available_captures()
            for problem in _check_capture(ctx, [output])[1]]


def _propose(ctx: ra._Context, state: dict[str, Any], notes: list[str] | None = None) -> ra.AssistantResult:
    said = "".join(f"{note} " for note in dict.fromkeys(notes or []))
    reply = f"{said}Here's the schedule: {summary(ctx, state['draft'])}. {QUESTION_AFTER_READ_BACK}"
    return _asking({**state, "proposed": True}, reply)


def _create_refusal(state: dict[str, Any], text: str, proposed_before: bool) -> str | None:
    """Why the schedule can't be created on this message, or None when it can."""
    if _missing(state["draft"]):
        return f"Still missing: {', '.join(_missing(state['draft']))}."
    if not proposed_before:
        return "Call propose_schedule first so the user hears the finished schedule."
    if ra._NO_RE.search(text):
        return "The user said no. Ask what to change."
    return None


def draft_of(state: dict[str, Any]) -> dict[str, Any]:
    draft = state.get("draft") or {}
    missing = _missing({**_empty_draft(), **draft})
    return {
        "kind": "schedule",
        "name": draft.get("name") or "",
        "point_ids": list(draft.get("waypoints") or []),
        "time": draft.get("time"),
        "weekdays": list(draft.get("weekdays") or []),
        "capture": [c for c in draft.get("capture") or [] if c in ("image", "pointcloud")],
        "payloads": ra._capture_order(list(draft.get("capture") or []), draft.get("payload_settings"))[0],
        # A payload setting is asked next to what's captured, so the page lights up that part.
        "focus": ("capture" if missing[0] == "settings" else missing[0]) if missing else None,
    }
