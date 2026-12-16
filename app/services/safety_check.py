"""PPE safety check on a 360° panorama with a local vision model (Ollama).

Pipeline (tested on 4 site panoramas with qwen3-vl:8b and gemma4:26b, see the safety-check
BPMN, flow 11). The model is settings.safety_check_model; gemma4:26b is faster (~33 s per
panorama vs ~56 s) but in the test it answered "unclear" rather than "no" for real violations
and missed one, so most of its flags arrive as "uncertain".

1. Cut the equirectangular panorama into 12 flat views spread evenly over the
   sphere (icosahedron layout: straight up, 5 tilted up, 5 tilted down,
   straight down; 75° field of view each). Together they cover 100% of it.
2. Ask the model for every person (hard hat / vest: yes, no, unclear) and
   hazard, with boxes on a 0-1000 grid. Output is capped (num_predict,
   maxItems) because the model can otherwise loop until its length limit.
   A view without a valid answer is reported as "not checked", never as clear.
3. Map each box back onto the sphere (heading/elevation), drop people below
   -60° (the camera operator / the robot itself), and merge duplicates seen by
   overlapping views, preferring a view where the person is fully inside.
4. Every "no" gets a second look: a new flat view centred on that person.
   The second look may confirm a flag, but it may never clear one: if it
   disagrees, the person becomes "uncertain" and a human decides. If it says
   the detection is not a person, the detection is kept as "dismissed by AI"
   (shown collapsed) rather than deleted.

Statuses: suspected (AI says PPE missing, confirmed by the second look),
uncertain (a human must look), compliant, dismissed_by_ai, hazard.
Nothing here is a verdict; a supervisor confirms or dismisses each finding.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx
import numpy as np
from PIL import Image

from app.config import get_settings

logger = logging.getLogger(__name__)
Image.MAX_IMAGE_PIXELS = None

# --- tested settings (do not change without re-running the reliability test) ---
VIEW_FOV = 75.0
VIEW_SIZE = 1100
NUM_PREDICT = 1500
NUM_CTX = 8192       # same as the assistant agent, so both share one gemma4:26b load in Ollama
EDGE = 20            # box within 2% of a view edge = person cut off
MIN_SIZE = 4.0       # degrees; smaller people are too small to judge
NADIR = -60.0        # degrees; below this is the camera operator / robot
MIN_LOOK_FOV = 30.0  # second look is never narrower than this
LOOK_SIZE = 800

# 12 view centres (label, yaw, pitch): icosahedron vertices, the N=12 optimum
# for spreading points on a sphere (Holter et al. 2020).
LAYOUT: list[tuple[str, float, float]] = (
    [("up", 0.0, 90.0)]
    + [(f"upper {y}°", float(y), 26.57) for y in range(0, 360, 72)]
    + [(f"lower {y}°", float(y), -26.57) for y in range(36, 360, 72)]
    + [("down", 0.0, -90.0)]
)

YNU = ["yes", "no", "unclear"]
HAZARD_TYPES = ["cable or hose on floor", "tool on floor", "loose material on floor", "opening in floor",
                "unprotected edge", "unsafe ladder or scaffold", "blocked exit or walkway", "other"]
_BOX = {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}
VIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "people": {"type": "array", "maxItems": 15, "items": {"type": "object", "properties": {
            "bbox_2d": _BOX, "hard_hat": {"type": "string", "enum": YNU}, "vest": {"type": "string", "enum": YNU},
        }, "required": ["bbox_2d", "hard_hat", "vest"]}},
        "hazards": {"type": "array", "maxItems": 8, "items": {"type": "object", "properties": {
            "bbox_2d": _BOX, "type": {"type": "string", "enum": HAZARD_TYPES}, "description": {"type": "string"},
        }, "required": ["bbox_2d", "type", "description"]}},
    },
    "required": ["people", "hazards"],
}
VIEW_PROMPT = (
    "This is a photo from a construction site. Find every person and every clear safety hazard. "
    "Hazard types: " + ", ".join(HAZARD_TYPES) + ". Signs, lights, walls, doors, windows, ceilings and "
    "ceiling services are not hazards. List at most 8 hazards, the clearest ones. "
    "For each, give a bounding box bbox_2d = [x1, y1, x2, y2] in coordinates normalised to 0-1000 "
    "(0,0 is the top-left corner, 1000,1000 the bottom-right). Do not list the same person or object twice. "
    "For each person say whether a hard hat and a high-visibility vest are visible: yes, no or unclear. "
    "Use unclear when the person is too small, cut off or hidden to tell. Answer only with JSON."
)
LOOK_SCHEMA = {
    "type": "object",
    "properties": {
        "is_person": {"type": "string", "enum": ["yes", "no"]},
        "head_visible": {"type": "string", "enum": ["yes", "no"]},
        "hard_hat": {"type": "string", "enum": YNU},
        "vest": {"type": "string", "enum": YNU},
    },
    "required": ["is_person", "head_visible", "hard_hat", "vest"],
}
LOOK_PROMPT = (
    "Look at the person nearest the centre of this construction-site photo. Is it really a person? "
    "Is their head visible? Are they wearing a hard hat (a turban, cap or hood is not a hard hat)? "
    "Are they wearing a high-visibility vest or high-visibility coveralls? Answer yes, no or unclear. "
    "Answer only with JSON."
)


@dataclass
class Activity:
    """A rulebook activity ("working at height", "operating a saw") and the PPE it needs. It can only
    add to the project's baseline rules, never take one away: a misread activity must never clear a
    person who is missing PPE the site always requires."""

    id: str
    name: str
    description: str = ""
    hard_hat: bool = False
    vest: bool = False

    def to_json(self) -> dict:
        return {"id": self.id, "name": self.name, "description": self.description,
                "hard_hat": self.hard_hat, "vest": self.vest}


@dataclass
class Rules:
    """Project safety rulebook. Only PPE items that are required can make a person non-compliant.

    coloured_coveralls: do red / orange coveralls with only a little reflective tape count as
    high-visibility on this site? "ask" (a person decides each time), "yes" or "no".
    activities: what workers may be doing and the PPE each activity adds. Empty = the check never
    asks what anyone is doing, and works exactly as without activities.
    """

    hard_hat: bool = True
    vest: bool = True
    show_hazards: bool = False
    coloured_coveralls: str = "ask"
    activities: list[Activity] = field(default_factory=list)

    @classmethod
    def from_json(cls, raw: object) -> "Rules":
        d = raw if isinstance(raw, dict) else {}
        cc = d.get("coloured_coveralls", "ask")
        activities = []
        for a in d.get("activities") or []:
            if isinstance(a, dict) and str(a.get("name") or "").strip():
                activities.append(Activity(id=str(a.get("id") or ""), name=str(a["name"]).strip(),
                                           description=str(a.get("description") or "").strip(),
                                           hard_hat=bool(a.get("hard_hat", False)), vest=bool(a.get("vest", False))))
        return cls(hard_hat=bool(d.get("hard_hat", True)), vest=bool(d.get("vest", True)),
                   show_hazards=bool(d.get("show_hazards", False)),
                   coloured_coveralls=cc if cc in ("ask", "yes", "no") else "ask", activities=activities)

    def to_json(self) -> dict:
        return {"hard_hat": self.hard_hat, "vest": self.vest, "show_hazards": self.show_hazards,
                "coloured_coveralls": self.coloured_coveralls, "activities": [a.to_json() for a in self.activities]}

    def activity(self, name: str | None) -> Activity | None:
        return next((a for a in self.activities if name and a.name.lower() == name.lower()), None)

    def strictest(self) -> "Rules":
        """The baseline plus every activity's extra PPE: what a person may need when the AI can't
        tell what they are doing."""
        return Rules(hard_hat=self.hard_hat or any(a.hard_hat for a in self.activities),
                     vest=self.vest or any(a.vest for a in self.activities), show_hazards=self.show_hazards,
                     coloured_coveralls=self.coloured_coveralls, activities=self.activities)

    def for_activity(self, name: str | None) -> "Rules":
        """The rules for a person doing this activity: the baseline plus what the activity adds.
        An unknown, unclear or "other" activity is the baseline."""
        a = self.activity(name)
        if a is None:
            return self
        return Rules(hard_hat=self.hard_hat or a.hard_hat, vest=self.vest or a.vest, show_hazards=self.show_hazards,
                     coloured_coveralls=self.coloured_coveralls, activities=self.activities)


@dataclass
class Finding:
    kind: str                 # "person" | "hazard"
    status: str               # suspected | uncertain | compliant | dismissed_by_ai | hazard
    lon: float                # heading in degrees, -180..180 (0 = panorama centre column)
    lat: float                # elevation in degrees, -90..90
    size_deg: float
    outline: list[list[float]]  # [[lon, lat], ...] box edge on the sphere
    view: str
    hard_hat: str | None = None
    vest: str | None = None
    hazard_type: str | None = None
    description: str | None = None
    reason: str | None = None
    also_in: list[str] = field(default_factory=list)
    evidence_jpeg: bytes | None = None
    # second opinion of the cloud "master" (services/safety_master.py), when this person was sent to it
    second_opinion: dict | None = None
    # what the AI says the person is doing (a rulebook activity name), when the rulebook lists activities
    activity: str | None = None
    # internal
    bbox: list[int] = field(default_factory=list)
    cut: bool = False
    off: float = 0.0


@dataclass
class CheckResult:
    views_total: int
    views_unchecked: list[str]
    findings: list[Finding]
    seconds: float
    second_looks: int


AskFn = Callable[[Image.Image, str, dict], tuple[str, str | None]]


# --------------------------------------------------------------------------- geometry
def _rays(us, vs, size, fov_deg, yaw_deg, pitch_deg):
    """Unit-ish rays for pixel coordinates of a pinhole camera looking at (yaw, pitch)."""
    f = (size / 2) / math.tan(math.radians(fov_deg) / 2)
    x = (us - size / 2 + 0.5) / f
    y = (vs - size / 2 + 0.5) / f
    z = np.ones_like(x)
    p = math.radians(pitch_deg)
    y, z = y * math.cos(p) - z * math.sin(p), y * math.sin(p) + z * math.cos(p)
    t = math.radians(yaw_deg)
    x, z = x * math.cos(t) + z * math.sin(t), -x * math.sin(t) + z * math.cos(t)
    return x, y, z


def _lonlat(x, y, z):
    return np.degrees(np.arctan2(x, z)), np.degrees(np.arctan2(-y, np.hypot(x, z)))


def _sample_bilinear(img: np.ndarray, px, py) -> np.ndarray:
    h, w = img.shape[:2]
    x0 = np.floor(px).astype(np.int64)
    y0 = np.floor(py).astype(np.int64)
    fx = (px - x0)[..., None]
    fy = (py - y0)[..., None]
    x1 = (x0 + 1) % w
    x0 %= w
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)
    top = img[y0c, x0] * (1 - fx) + img[y0c, x1] * fx
    bot = img[y1c, x0] * (1 - fx) + img[y1c, x1] * fx
    return (top * (1 - fy) + bot * fy).astype(np.uint8)


def render_view(pano: np.ndarray, size: int, fov: float, yaw: float, pitch: float) -> Image.Image:
    """Flat (rectilinear) view of the equirectangular panorama looking at (yaw, pitch)."""
    h, w = pano.shape[:2]
    us, vs = np.meshgrid(np.arange(size, dtype=float), np.arange(size, dtype=float))
    lon, lat = _lonlat(*_rays(us, vs, size, fov, yaw, pitch))
    px = (lon / 360 + 0.5) * w - 0.5
    py = (0.5 - lat / 180) * h - 0.5
    return Image.fromarray(_sample_bilinear(pano, px, py))


def angdist(a: tuple[float, float], b: tuple[float, float]) -> float:
    (lo1, la1), (lo2, la2) = [(math.radians(x), math.radians(y)) for x, y in (a, b)]
    c = math.sin(la1) * math.sin(la2) + math.cos(la1) * math.cos(la2) * math.cos(lo1 - lo2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def box_geometry(b, size, fov, yaw, pitch, steps=16):
    """Centre (lon, lat), angular height, outline [[lon, lat]...] and offset from view centre of a box."""
    x1, y1, x2, y2 = (v * size / 1000 for v in b)
    e = np.linspace(0, 1, steps)
    us = np.concatenate([x1 + (x2 - x1) * e, np.full(steps, x2), x2 - (x2 - x1) * e, np.full(steps, x1)])
    vs = np.concatenate([np.full(steps, y1), y1 + (y2 - y1) * e, np.full(steps, y2), y2 - (y2 - y1) * e])
    lon, lat = _lonlat(*_rays(us, vs, size, fov, yaw, pitch))

    def point(u, v):
        lo, la = _lonlat(*_rays(np.array([u]), np.array([v]), size, fov, yaw, pitch))
        return float(lo[0]), float(la[0])

    cx = (x1 + x2) / 2
    centre = point(cx, (y1 + y2) / 2)
    height = angdist(point(cx, y1), point(cx, y2))
    off = math.hypot(cx - size / 2, (y1 + y2) / 2 - size / 2) / (size / 2)
    outline = [[round(float(a), 3), round(float(c), 3)] for a, c in zip(lon, lat)]
    return centre, height, outline, off


# --------------------------------------------------------------------------- model calls
def box_order_for(model: str, setting: str = "auto") -> str:
    """'yxyx' for models that write [y1, x1, y2, x2] (Gemma / Gemini), else 'xyxy'."""
    if setting in ("xyxy", "yxyx"):
        return setting
    name = model.lower()
    return "yxyx" if name.startswith(("gemma", "gemini")) else "xyxy"


def to_xyxy(text: str) -> str:
    """Rewrite every bbox_2d in a view answer from [y1, x1, y2, x2] to [x1, y1, x2, y2].
    Unparseable text is returned unchanged (validation then marks the view not checked)."""
    try:
        ans = json.loads(text)
    except ValueError:
        return text
    if not isinstance(ans, dict):
        return text
    for key in ("people", "hazards"):
        items = ans.get(key)
        if not isinstance(items, list):
            continue
        for it in items:
            b = it.get("bbox_2d") if isinstance(it, dict) else None
            if isinstance(b, list) and len(b) == 4:
                it["bbox_2d"] = [b[1], b[0], b[3], b[2]]
    return json.dumps(ans)


def ollama_ask(img: Image.Image, prompt: str, schema: dict) -> tuple[str, str | None]:
    """One structured call to the local vision model. Returns (text, done_reason);
    view answers come back with boxes as [x1, y1, x2, y2] whatever the model's own order."""
    settings = get_settings()
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    body = {
        "model": settings.safety_check_model, "stream": False, "format": schema, "think": False,
        "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
        "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(buf.getvalue()).decode()]}],
    }
    resp = httpx.post(settings.safety_check_url, json=body, timeout=settings.safety_check_timeout_seconds)
    resp.raise_for_status()
    raw = resp.json()
    msg = raw.get("message") or {}
    # qwen3-vl via Ollama may put the structured answer in "thinking" instead of "content"
    text = msg.get("content") or msg.get("thinking") or ""
    if schema is VIEW_SCHEMA and box_order_for(settings.safety_check_model, settings.safety_check_box_order) == "yxyx":
        text = to_xyxy(text)
    return text, raw.get("done_reason")


def validate_view_answer(text: str, done_reason: str | None) -> tuple[dict | None, list[str]]:
    """Plain-software check of a view answer. None = the view counts as not checked."""
    if done_reason == "length":
        return None, ["cut off (hit the output limit)"]
    try:
        ans = json.loads(text)
    except ValueError:
        return None, ["not JSON"]
    if not isinstance(ans, dict):
        return None, ["not a JSON object"]
    problems: list[str] = []
    for key in ("people", "hazards"):
        if not isinstance(ans.get(key), list):
            problems.append(f"{key} missing")
            ans[key] = []
    ans["people"] = [p for p in ans["people"] if isinstance(p, dict)]
    ans["hazards"] = [h for h in ans["hazards"] if isinstance(h, dict)]
    for item in ans["people"] + ans["hazards"]:
        b = item.get("bbox_2d")
        ok = (isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)
              and 0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000)
        item["_valid"] = ok
        if not ok:
            problems.append(f"bad box {b}")
    for p in ans["people"]:
        for k in ("hard_hat", "vest"):
            if p.get(k) not in YNU:
                problems.append(f"bad {k} {p.get(k)}")
                p[k] = "unclear"
    return ans, problems


def person_status(hard_hat: str, vest: str, rules: Rules) -> str:
    """suspected if a required item is 'no', uncertain if one is 'unclear', else compliant."""
    required = [v for v, need in ((hard_hat, rules.hard_hat), (vest, rules.vest)) if need]
    if "no" in required:
        return "suspected"
    if "unclear" in required:
        return "uncertain"
    return "compliant"


def apply_second_look(f: Finding, answer: dict | None, rules: Rules) -> None:
    """Second look may confirm a flag or turn it into 'uncertain'; it never clears a person."""
    before = f"first look: hard hat {f.hard_hat}, vest {f.vest}"
    if answer is None:
        f.status, f.reason = "uncertain", f"{before}; second look gave no valid answer"
    elif answer.get("is_person") != "yes":
        f.status, f.reason = "dismissed_by_ai", f"{before}; second look: not a person"
    elif answer.get("head_visible") != "yes":
        f.status, f.reason = "uncertain", f"{before}; second look: head not visible"
    else:
        hat = answer.get("hard_hat") if answer.get("hard_hat") in YNU else "unclear"
        vest = answer.get("vest") if answer.get("vest") in YNU else "unclear"
        if person_status(hat, vest, rules) == "suspected":
            f.hard_hat, f.vest = hat, vest
            f.status, f.reason = "suspected", f"{before}; second look also found PPE missing (hard hat {hat}, vest {vest})"
        else:
            f.status = "uncertain"
            f.reason = f"{before}; second look disagreed (hard hat {hat}, vest {vest}) - a person must decide"


def _merge(found: list[Finding]) -> list[Finding]:
    kept: list[Finding] = []
    for d in sorted(found, key=lambda d: (d.cut, d.off)):
        same = [k for k in kept if k.kind == d.kind
                and angdist((k.lon, k.lat), (d.lon, d.lat)) < 0.45 * min(k.size_deg, d.size_deg)]
        if same:
            same[0].also_in.append(d.view)
        else:
            kept.append(d)
    return kept


def _jpeg(img: Image.Image, max_side: int = 640) -> bytes:
    img = img.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def load_panorama(raw: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size
    if abs(w / h - 2.0) > 0.05:
        raise ValueError(f"Not a 360° panorama: expected a 2:1 image, got {w}×{h}")
    return np.asarray(img)


# --------------------------------------------------------------------------- pipeline
def run_check(pano: np.ndarray, rules: Rules, ask: AskFn = ollama_ask,
              progress: Callable[[int, int], None] | None = None) -> CheckResult:
    t_start = time.time()
    found: list[Finding] = []
    views: dict[str, Image.Image] = {}
    unchecked: list[str] = []
    for i, (label, yaw, pitch) in enumerate(LAYOUT):
        view = render_view(pano, VIEW_SIZE, VIEW_FOV, yaw, pitch)
        views[label] = view
        try:
            ans, problems = validate_view_answer(*ask(view, VIEW_PROMPT, VIEW_SCHEMA))
        except Exception as exc:  # network / server error: this view is not checked
            ans, problems = None, [f"model call failed: {exc}"]
        if progress:
            progress(i + 1, len(LAYOUT))
        if ans is None:
            unchecked.append(label)
            logger.info("safety check: view %s not checked (%s)", label, problems[0])
            continue
        for kind, items in (("person", ans["people"]), ("hazard", ans["hazards"])):
            for it in items:
                if not it["_valid"]:
                    continue
                b = it["bbox_2d"]
                (lon, lat), size, outline, off = box_geometry(b, VIEW_SIZE, VIEW_FOV, yaw, pitch)
                f = Finding(kind=kind, status="hazard", lon=lon, lat=lat, size_deg=size, outline=outline,
                            view=label, bbox=list(b), off=off)
                if kind == "person":
                    if lat < NADIR:
                        continue  # camera operator / robot body
                    f.hard_hat, f.vest = it["hard_hat"], it["vest"]
                    f.cut = min(b[0], b[1], 1000 - b[2], 1000 - b[3]) < EDGE
                    f.status = person_status(f.hard_hat, f.vest, rules)
                    if f.status == "uncertain":
                        f.reason = "AI could not tell (person small, cut off or hidden)"
                else:
                    if not rules.show_hazards:
                        continue
                    f.hazard_type = it.get("type")
                    f.description = it.get("description")
                    f.reason = "AI-listed hazard, for review (hazard detection is not reliable yet)"
                found.append(f)
    kept = _merge(found)

    looks = 0
    for f in kept:
        if f.kind == "person" and f.status == "suspected":
            img = render_view(pano, LOOK_SIZE, max(MIN_LOOK_FOV, min(60.0, 2.5 * f.size_deg)), f.lon, f.lat)
            looks += 1
            try:
                text, reason = ask(img, LOOK_PROMPT, LOOK_SCHEMA)
                answer = json.loads(text) if reason != "length" else None
                if not isinstance(answer, dict):
                    answer = None
            except Exception:
                answer = None
            apply_second_look(f, answer, rules)
            f.evidence_jpeg = _jpeg(img)

    for f in kept:
        if f.evidence_jpeg is None and f.status != "compliant":
            v = views[f.view]
            s = v.size[0]
            x1, y1, x2, y2 = (t * s / 1000 for t in f.bbox)
            m = 0.3 * max(x2 - x1, y2 - y1)
            f.evidence_jpeg = _jpeg(v.crop((max(0, x1 - m), max(0, y1 - m), min(s, x2 + m), min(s, y2 + m))))

    return CheckResult(views_total=len(LAYOUT), views_unchecked=unchecked, findings=kept,
                       seconds=time.time() - t_start, second_looks=looks)
