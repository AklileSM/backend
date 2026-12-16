"""PPE safety check, detector pipeline: a person detector finds people, a vision model only judges PPE.

The first pipeline (services/safety_check.py, "vlm") asked one vision-language model to find every
person, draw their box and judge hard hat and vest in one answer. Those models are poor at boxes:
they circled legs, counted people twice and judged whole groups at once. This pipeline gives each
job to a model built for it:

1. Person detector (vision worker, RF-DETR) on the same 12 flat views of the panorama, and on 30
   zoomed-in views for far and half-hidden people. The zoomed views can only add people.
2. Each detection is mapped onto the sphere; detections of the same person in overlapping
   views are grouped.
3. Person-centred view: for every group the detector looks again at a flat view centred on the
   person and sized to their body. A box touching the view edge (a person cut off, e.g. only
   legs) is re-centred and widened until the whole body is inside. If no person is confirmed
   there, it looks again from 2x and 3x further out before dropping the detection.
   After this step nobody is judged from a cut-off box.
4. Body keypoints (vision worker, ViTPose) on that view: is the head visible, are the shoulders
   and hips visible? No head -> no hard-hat verdict at all (never a hat question about legs).
5. PPE judgement: the vision-language model (Ollama) looks at a crop of that one person only
   (everything else greyed out) and answers hard hat / vest.
   A weak detection is first asked "is this a person?"; if the AI doubts it, a reviewer decides.
6. The same rules as before turn the answers into a status; a person the AI cannot judge is
   "not judgeable" with the reason, not a question to the reviewer.

The structure of the result (Finding, CheckResult) is the same as the first pipeline, so the API,
the review panel, pins and the run-again carry-over work unchanged.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from app.config import get_settings
from app.services.safety_check import (
    LAYOUT,
    NADIR,
    NUM_CTX,
    VIEW_FOV,
    VIEW_SIZE,
    YNU,
    CheckResult,
    Finding,
    Rules,
    _jpeg,
    _lonlat,
    _rays,
    angdist,
    render_view,
)

logger = logging.getLogger(__name__)

PIPELINE_PREFIX = "detector-"      # every version of this pipeline: a check started on an older one still runs here
PIPELINE_VERSION = PIPELINE_PREFIX + "2"

# --- settings (tuned on the 41-worker hand count, backend/tests/data/safety_handcount.json) ---
DETECT_THRESHOLD = 0.35     # detector confidence on the 12 overview views
CONFIRM_THRESHOLD = 0.30    # detector confidence on the person-centred view to count as a person
SURE_THRESHOLD = 0.45       # below this (or seen only in the zoomed scan) the "is this a person?" question is asked
FOCUS_SIZE = 800            # px, person-centred view
FOCUS_MARGIN = 1.6          # field of view = body height x this
# The score of one close-up is unstable (2% more zoom-out moved one worker from 0.46 to 0.69), so a person it
# does not confirm is looked at again this many times wider before they are dropped.
FOCUS_WIDER = (1.0, 2.0, 3.0)
FOCUS_MIN_FOV, FOCUS_MAX_FOV = 12.0, 100.0
FOCUS_ROUNDS = 3            # re-centre at most this many times when the body touches the view edge
EDGE_PX = 6                 # box within this many px of the edge = touching it
HEAD_KP = 0.5               # keypoint score for "head visible" (nose / eyes / ears)
TORSO_KP = 0.4              # keypoint score for shoulders / hips
MIN_HEIGHT_DEG = 3.0        # people smaller than this on the sphere are too small to judge
SAME_PERSON = 0.35          # centres closer than this x body height = same person
TOO_DARK = 40.0             # mean brightness of the head close-up below which "no hard hat" is not trusted

# Zoomed scan: far and half-hidden people are too small in the 12 overview views. It only ever adds people.
ZOOM_FOV = 50.0
ZOOM_LAYOUT = [(f"zoom {pitch:+d} {yaw}", float(yaw), float(pitch)) for pitch in (-35, 0, 35) for yaw in range(0, 360, 36)]

CLOTHING = ["hi-vis vest", "hi-vis coveralls or jacket", "coloured coveralls with little reflective tape",
            "plain work clothes", "unclear"]
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "head": {"type": "string", "enum": ["hard hat", "turban", "cap or beanie", "hood", "bare head", "unclear"]},
        "clothing": {"type": "string", "enum": CLOTHING},
    },
    "required": ["head", "clothing"],
}
JUDGE_PROMPT = (
    "This is one worker on a construction site (everything else is greyed out). "
    "What is on their head: hard hat, turban, cap or beanie, hood, bare head, or unclear? "
    "What are they wearing: a hi-vis vest; hi-vis coveralls or jacket (fluorescent yellow, lime or orange with "
    "reflective stripes around the body); coloured coveralls with little reflective tape (e.g. red or orange "
    "coveralls with stripes only at the cuffs or ankles); plain work clothes (including plain or dark coveralls); "
    "or unclear? Answer only with JSON."
)
# what each clothing answer means for the vest rule
CLOTHING_VEST = {"hi-vis vest": "yes", "hi-vis coveralls or jacket": "yes",
                 "coloured coveralls with little reflective tape": "unclear", "plain work clothes": "no",
                 "unclear": "unclear"}


View = tuple[int, float, float, float]   # size in px, field of view, yaw, pitch


# --------------------------------------------------------------------------- vision worker client
class VisionWorker:
    def __init__(self, url: str | None = None, timeout: float = 120.0):
        s = get_settings()
        self.url = (url or s.vision_worker_url).rstrip("/")
        self.timeout = timeout
        # one kept-alive connection: a new connection per call costs ~1 s on Windows ("localhost" tries IPv6 first)
        self.http = httpx.Client(timeout=timeout)

    @staticmethod
    def _b64(img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode()

    def detect(self, images: list[Image.Image], threshold: float) -> list[list[dict]]:
        r = self.http.post(f"{self.url}/detect", json={"images": [self._b64(i) for i in images], "threshold": threshold},
                       timeout=self.timeout)
        r.raise_for_status()
        return r.json()["results"]

    def pose(self, image: Image.Image, boxes: list[list[float]]) -> list[list[list[float]]]:
        r = self.http.post(f"{self.url}/pose", json={"image": self._b64(image), "boxes": boxes}, timeout=self.timeout)
        r.raise_for_status()
        return [p["keypoints"] for p in r.json()["results"]]

    def open_panorama(self, pano: np.ndarray) -> str | None:
        """Hand the whole panorama to the worker, which then draws the views itself (on its GPU).
        None = a worker from before it could do that; the views are then drawn here."""
        h, w = pano.shape[:2]
        r = self.http.post(f"{self.url}/panorama", params={"width": w, "height": h}, content=pano.tobytes(),
                           headers={"Content-Type": "application/octet-stream"}, timeout=self.timeout)
        if r.status_code in (404, 405):
            return None
        r.raise_for_status()
        return r.json()["id"]

    def detect_views(self, pano_id: str, views: list[View], threshold: float) -> list[list[dict]] | None:
        """People in flat views (size, fov, yaw, pitch) of an opened panorama. None = the worker no longer has it."""
        r = self.http.post(f"{self.url}/panorama/{pano_id}/detect", timeout=self.timeout, json={
            "views": [{"size": s, "fov": f, "yaw": y, "pitch": p} for s, f, y, p in views], "threshold": threshold})
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()["results"]

    def close_panorama(self, pano_id: str) -> None:
        try:
            self.http.delete(f"{self.url}/panorama/{pano_id}", timeout=10)
        except httpx.HTTPError:   # the worker drops old panoramas by itself
            pass

    def health(self) -> dict:
        r = self.http.get(f"{self.url}/health", timeout=10)
        r.raise_for_status()
        return r.json()


class PanoViews:
    """Finds people in flat views of one panorama. The worker draws the views when it can; otherwise
    (an older worker) they are drawn here and sent as pictures, which is slower but works the same."""

    def __init__(self, pano: np.ndarray, worker):
        self.pano, self.worker = pano, worker
        self.id = worker.open_panorama(pano) if hasattr(worker, "open_panorama") else None

    def detect(self, views: list[View], threshold: float) -> list[list[dict]]:
        if self.id is not None:
            res = self.worker.detect_views(self.id, views, threshold)
            if res is None:   # the worker restarted, or dropped it to make room: hand it over again
                self.id = self.worker.open_panorama(self.pano)
                res = self.worker.detect_views(self.id, views, threshold) if self.id is not None else None
            if res is not None:
                return res
        return self.worker.detect([render_view(self.pano, *v) for v in views], threshold)

    def close(self) -> None:
        if self.id is not None:
            self.worker.close_panorama(self.id)
            self.id = None


JudgeFn = Callable[[Image.Image], dict | None]


HEADS = ["hard hat", "turban", "cap or beanie", "hood", "bare head", "unclear"]
HEAD_SCHEMA = {"type": "object", "properties": {"head": {"type": "string", "enum": HEADS}}, "required": ["head"]}
HEAD_PROMPT = (
    "Close-up of a construction worker's head. What are they wearing on their head: hard hat (a rigid "
    "safety helmet of any colour, often with a brim or peak), turban, cap or beanie, hood, bare head, "
    "or unclear? Answer only with JSON."
)


_ollama_http = httpx.Client()  # kept-alive connection to Ollama for the many small judge calls


def _ollama_json(img: Image.Image, prompt: str, schema: dict) -> dict | None:
    s = get_settings()
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92)
    body = {
        "model": s.safety_judge_model or s.safety_check_model, "stream": False, "format": schema,
        "think": False, "options": {"temperature": 0, "num_ctx": NUM_CTX, "num_predict": 200},
        "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(buf.getvalue()).decode()]}],
    }
    try:
        resp = _ollama_http.post(s.safety_check_url, json=body, timeout=s.safety_check_timeout_seconds)
        resp.raise_for_status()
        msg = resp.json().get("message") or {}
        ans = json.loads(msg.get("content") or msg.get("thinking") or "")
    except Exception as exc:  # noqa: BLE001
        logger.info("safety judge failed: %s", exc)
        return None
    return ans if isinstance(ans, dict) else None


def ollama_judge(img: Image.Image) -> dict | None:
    """Head covering and vest for one person crop, from the vision-language model. None = no valid answer."""
    ans = _ollama_json(img, JUDGE_PROMPT, JUDGE_SCHEMA)
    if ans is None or ans.get("head") not in HEADS or ans.get("clothing") not in CLOTHING:
        return None
    return {"head": ans["head"], "vest": CLOTHING_VEST[ans["clothing"]], "clothing": ans["clothing"]}


ACTIVITY_OTHER = ("other", "unclear")
OTHER = "other"   # the AI says the person does none of the listed activities


def activity_prompt(rules: Rules) -> tuple[str, dict]:
    """The question and answer schema for "what is this worker doing?", from the rulebook's activities.
    A separate call, so the PPE question (JUDGE_PROMPT, measured on the hand count) is never changed."""
    names = [a.name for a in rules.activities]
    listed = "; ".join(f"{a.name}" + (f" ({a.description})" if a.description else "") for a in rules.activities)
    prompt = ("This is one worker on a construction site (everything else is greyed out). Which of these "
              f"activities are they doing: {listed}; other; or unclear? Answer only with JSON.")
    schema = {"type": "object", "properties": {"activity": {"type": "string", "enum": names + list(ACTIVITY_OTHER)}},
              "required": ["activity"]}
    return prompt, schema


def ollama_activity_judge(img: Image.Image, rules: Rules) -> str | None:
    """A rulebook activity name for one person crop, "other" when the AI says none of them, or None
    when it is unclear or gave no valid answer (then the person can't be cleared on that basis)."""
    prompt, schema = activity_prompt(rules)
    ans = _ollama_json(img, prompt, schema)
    value = ans.get("activity") if ans else None
    if value == OTHER:
        return OTHER
    a = rules.activity(value) if isinstance(value, str) else None
    return a.name if a else None


ActivityFn = Callable[[Image.Image, Rules], str | None]


def ollama_head_judge(img: Image.Image) -> dict | None:
    """Head covering only, on a close-up of the head. None = no valid answer."""
    ans = _ollama_json(img, HEAD_PROMPT, HEAD_SCHEMA)
    return ans if ans is not None and ans.get("head") in HEADS else None


PERSON_ANSWERS = ["person", "part of a person", "object or shadow", "unclear"]
PERSON_SCHEMA = {"type": "object", "properties": {"what": {"type": "string", "enum": PERSON_ANSWERS}}, "required": ["what"]}
_PERSON_CHOICES = ("a person (also if dark, blurred, far away, bent over or half hidden), part of a person, an object or "
                   "shadow (for example a rock, tool, bag, sheet, pipe or mark on a wall), or unclear? Answer only with JSON.")
PERSON_CROP_PROMPT = ("This is a cut-out from a photo of a construction site (everything else is greyed out). An automatic "
                      "detector thinks it shows a person. Is it " + _PERSON_CHOICES)
PERSON_BOX_PROMPT = ("Photo of a construction site. An automatic detector thinks there is a person inside the magenta box. "
                     "What is inside the box: " + _PERSON_CHOICES)


def ollama_person_judge(crop: Image.Image, boxed: Image.Image) -> bool:
    """False when the model sees a person in neither picture: the cut-out, and the box in its surroundings.
    It often takes a half-hidden worker for an object, so this is a reason to ask a reviewer, never to hide anyone.
    No valid answer counts as a person (the PPE check then goes on as usual)."""
    for img, prompt in ((crop, PERSON_CROP_PROMPT), (boxed, PERSON_BOX_PROMPT)):
        ans = _ollama_json(img, prompt, PERSON_SCHEMA)
        if ans is None or ans.get("what") not in ("object or shadow", "unclear"):
            return True
    return False


PersonFn = Callable[[Image.Image, Image.Image], bool]


# --------------------------------------------------------------------------- geometry helpers
@dataclass
class Person:
    lon: float
    lat: float
    height: float            # angular height of the body box (degrees)
    width: float
    score: float
    view: str
    also_in: list[str] = field(default_factory=list)
    # set by the person-centred step
    focus: Image.Image | None = None
    focus_fov: float = 0.0
    focus_at: tuple[float, float] = (0.0, 0.0)   # (lon, lat) the focus view looks at
    head_jpeg: bytes | None = None
    box: list[float] = field(default_factory=list)   # px in the focus view
    cut: bool = False
    keypoints: list[list[float]] = field(default_factory=list)
    outline: list[list[float]] = field(default_factory=list)
    zoom_only: bool = False   # the 12 overview views did not find them, only the zoomed scan


def _px_to_lonlat(u: float, v: float, size: int, fov: float, yaw: float, pitch: float) -> tuple[float, float]:
    lo, la = _lonlat(*_rays(np.array([u]), np.array([v]), size, fov, yaw, pitch))
    return float(lo[0]), float(la[0])


def _lonlat_to_px(lon: float, lat: float, size: int, fov: float, yaw: float, pitch: float) -> tuple[float, float]:
    """The other way round, for a point in front of the view (the inverse of _rays)."""
    la, dlon, p = math.radians(lat), math.radians(lon - yaw), math.radians(pitch)
    x, y, z = math.cos(la) * math.sin(dlon), -math.sin(la), math.cos(la) * math.cos(dlon)
    y, z = y * math.cos(p) + z * math.sin(p), -y * math.sin(p) + z * math.cos(p)
    f = (size / 2) / math.tan(math.radians(fov) / 2)
    z = max(z, 1e-6)
    return x / z * f + size / 2 - 0.5, y / z * f + size / 2 - 0.5


def _box_on_sphere(box, size, fov, yaw, pitch, steps=12):
    """Centre, angular height and width, and outline of a pixel box in a flat view."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    centre = _px_to_lonlat(cx, cy, size, fov, yaw, pitch)
    height = angdist(_px_to_lonlat(cx, y1, size, fov, yaw, pitch), _px_to_lonlat(cx, y2, size, fov, yaw, pitch))
    width = angdist(_px_to_lonlat(x1, cy, size, fov, yaw, pitch), _px_to_lonlat(x2, cy, size, fov, yaw, pitch))
    e = np.linspace(0, 1, steps)
    us = np.concatenate([x1 + (x2 - x1) * e, np.full(steps, x2), x2 - (x2 - x1) * e, np.full(steps, x1)])
    vs = np.concatenate([np.full(steps, y1), y1 + (y2 - y1) * e, np.full(steps, y2), y2 - (y2 - y1) * e])
    lon, lat = _lonlat(*_rays(us, vs, size, fov, yaw, pitch))
    outline = [[round(float(a), 3), round(float(c), 3)] for a, c in zip(lon, lat)]
    return centre, height, width, outline


def _touches_edge(box, size) -> bool:
    x1, y1, x2, y2 = box
    return min(x1, y1, size - x2, size - y2) < EDGE_PX


def _rect(p: Person) -> tuple[float, float, float, float]:
    """Body box on the sphere as (lon1, lat1, lon2, lat2), longitudes unwrapped around the centre."""
    lons = [((o[0] - p.lon + 180) % 360) - 180 for o in p.outline]
    lats = [o[1] for o in p.outline]
    return p.lon + min(lons), min(lats), p.lon + max(lons), max(lats)


def _inter(a: Person, b: Person) -> tuple[float, float, float]:
    """(intersection, area a, area b) of the two body boxes on the sphere (flat lon/lat approximation)."""
    ax1, ay1, ax2, ay2 = _rect(a)
    bx1, by1, bx2, by2 = _rect(b)
    shift = ((b.lon - a.lon + 180) % 360) - 180 - (b.lon - a.lon)
    bx1, bx2 = bx1 + shift, bx2 + shift
    w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    h = max(0.0, min(ay2, by2) - max(ay1, by1))
    return w * h, (ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)


def _same_body(a: Person, b: Person, iou: float = 0.5, contain: float = 0.8) -> bool:
    """Two boxes of the same body: they overlap a lot, or one is a cut-off part of the other
    (only when the smaller one touches its view edge - a person standing behind someone is not cut off)."""
    i, aa, ab = _inter(a, b)
    if i <= 0:
        return False
    if i / (aa + ab - i) >= iou:
        return True
    small = a if aa < ab else b
    return small.cut and i / min(aa, ab) >= contain


def _same(a: Person, b: Person) -> bool:
    return _same_body(a, b, iou=0.55, contain=1.1)


# --------------------------------------------------------------------------- pipeline steps
def _group(raw: list[Person]) -> list[Person]:
    """One entry per person seen in overlapping views: whole bodies first."""
    groups: list[Person] = []
    for p in sorted(raw, key=lambda p: (p.cut, -p.score)):
        hit = next((g for g in groups if _same_body(g, p)), None)
        if hit:
            hit.also_in.append(p.view)
        else:
            groups.append(p)
    return groups


def _scan(views: PanoViews, layout, fov: float) -> list[Person]:
    """People in a set of flat views, each person once."""
    raw: list[Person] = []
    results = views.detect([(VIEW_SIZE, fov, yaw, pitch) for _, yaw, pitch in layout], DETECT_THRESHOLD)
    for (label, yaw, pitch), dets in zip(layout, results):
        for d in dets:
            (lon, lat), h, w, outline = _box_on_sphere(d["box"], VIEW_SIZE, fov, yaw, pitch)
            raw.append(Person(lon=lon, lat=lat, height=h, width=w, score=d["score"], view=label,
                              cut=_touches_edge(d["box"], VIEW_SIZE), outline=outline))
    return _group(raw)


def _focus(views: PanoViews, p: Person, margin: float) -> bool:
    """Look at a view centred on the person, re-detect, re-centre until the body is fully inside.
    Returns False when the detector does not see a person there (then p is half updated: pass a copy)."""
    lon, lat, height, width, cut = p.lon, p.lat, p.height, p.width, p.cut
    for _ in range(FOCUS_ROUNDS):
        # a cut-off box (e.g. only legs) is part of a taller body: look wider around it
        fov = min(FOCUS_MAX_FOV, max(FOCUS_MIN_FOV, max(height, 1.5 * width) * margin * (2.0 if cut else 1.0)))
        dets = views.detect([(FOCUS_SIZE, fov, lon, lat)], CONFIRM_THRESHOLD)[0]
        # where the box we started from lies in this view: centred, at its known angular size
        f_px = (FOCUS_SIZE / 2) / math.tan(math.radians(fov) / 2)
        eh = 2 * f_px * math.tan(math.radians(min(height, 170) / 2))
        ew = 2 * f_px * math.tan(math.radians(min(width, 170) / 2))
        c = FOCUS_SIZE / 2
        exp = (c - ew / 2, c - eh / 2, c + ew / 2, c + eh / 2)
        ea = max(1.0, ew * eh)

        def fit(d, exp=exp, ea=ea):
            x1, y1, x2, y2 = d["box"]
            inter = max(0.0, min(x2, exp[2]) - max(x1, exp[0])) * max(0.0, min(y2, exp[3]) - max(y1, exp[1]))
            da = (x2 - x1) * (y2 - y1)
            # overlap with the expected box; when we started from a cut-off part, containing it is what counts
            return inter / ea if cut else inter / max(1.0, ea + da - inter)
        cands = [d for d in dets if fit(d) > (0.5 if cut else 0.3)]
        if not cands:
            return False
        d = max(cands, key=lambda d: fit(d) + 0.2 * d["score"])
        (lon2, lat2), h2, w2, outline = _box_on_sphere(d["box"], FOCUS_SIZE, fov, lon, lat)
        p.focus_fov, p.focus_at, p.box, p.score = fov, (lon, lat), d["box"], d["score"]
        p.lon, p.lat, p.height, p.width, p.outline = lon2, lat2, h2, w2, outline
        p.cut = _touches_edge(d["box"], FOCUS_SIZE)
        if not p.cut and max(h2, 1.5 * w2) * margin <= fov * 1.25:
            return True
        # still touching the edge, or the view is far too wide: centre on the new box and look again
        lon, lat, height, width, cut = lon2, lat2, h2, w2, p.cut
    return True


def _close_frame(p: Person) -> None:
    """Point the person-centred view at the person at the normal distance. Someone confirmed in a wide view
    is small in it; keypoints and the PPE judge need the same close picture everybody else gets."""
    fov = min(FOCUS_MAX_FOV, max(FOCUS_MIN_FOV, max(p.height, 1.5 * p.width) * FOCUS_MARGIN))
    if fov >= p.focus_fov:
        return
    px = [_lonlat_to_px(lon, lat, FOCUS_SIZE, fov, p.lon, p.lat) for lon, lat in p.outline]
    us, vs = [u for u, _ in px], [v for _, v in px]
    p.focus_fov, p.focus_at = fov, (p.lon, p.lat)
    p.box = [round(max(0.0, min(us)), 1), round(max(0.0, min(vs)), 1),
             round(min(float(FOCUS_SIZE), max(us)), 1), round(min(float(FOCUS_SIZE), max(vs)), 1)]


def _confirm(views: PanoViews, p: Person) -> Person | None:
    """The person as seen in their own close-up, or None when no close-up shows a person there."""
    for wider in FOCUS_WIDER:
        q = copy.copy(p)   # each try starts from the first detection
        if _focus(views, q, FOCUS_MARGIN * wider):
            if wider > 1:
                _close_frame(q)
            q.focus = render_view(views.pano, FOCUS_SIZE, q.focus_fov, *q.focus_at)
            return q
    return None


def find_people(pano: np.ndarray, worker, progress: Callable[[int, int], None] | None = None,
                debug: list | None = None, *, zoom: bool = True) -> list[Person]:
    """Everyone in the panorama, each once, with their close-up and keypoints."""
    n_views = len(LAYOUT) + (len(ZOOM_LAYOUT) if zoom else 0)
    views = None
    try:
        try:
            views = PanoViews(pano, worker)
            overview = _scan(views, LAYOUT, VIEW_FOV)
            if progress:
                progress(len(LAYOUT), n_views)
            zoomed = _scan(views, ZOOM_LAYOUT, ZOOM_FOV) if zoom else []
        except Exception as exc:  # worker down: the check fails with a clear message, it is never "clear"
            raise RuntimeError(f"the person detector (vision worker at {worker.url}) did not answer: {exc}") from exc
        if progress:
            progress(n_views, n_views)
        for g in zoomed:
            g.zoom_only = True
        order = [g for part in (overview, zoomed)    # whole, big (close, clear) first; the zoomed scan last,
                 for g in sorted(part, key=lambda g: (g.cut, -g.height))]   # so it can add people but not replace any
        people: list[Person] = []
        for n, g in enumerate(order):
            if progress:   # steps: the views, one per detection to look at, one per person to judge
                progress(n_views + n, n_views + 2 * len(order))
            if g.lat < NADIR:
                continue  # the camera operator / the robot itself
            known = next((k for k in people if _same_body(k, g)), None) if g.zoom_only else None
            if known is not None:
                known.also_in.append(g.view)
                continue
            p = _confirm(views, g)
            if p is None:
                if debug is not None:
                    debug.append({"dropped": "not confirmed", "lon": g.lon, "lat": g.lat, "height": g.height})
                continue
            if p.lat < NADIR:
                continue
            p.keypoints = worker.pose(p.focus, [p.box])[0]
            dup = next((k for k in people if _duplicate(p, k)), None)
            if dup is not None:   # two groups that turned out to be the same worker
                dup.also_in.append(p.view)
                if debug is not None:
                    debug.append({"dropped": "duplicate", "lon": p.lon, "lat": p.lat, "height": p.height,
                                  "of": (round(dup.lon, 1), round(dup.lat, 1)), "head": head_point(p),
                                  "dup_head": head_point(dup)})
                continue
            people.append(p)
        return people
    finally:
        if views is not None:
            views.close()


def _from_behind(kps: list[list[float]]) -> bool:
    """Face not visible (no nose, no eyes): the head is seen from behind."""
    return max(s for _, _, s in kps[0:3]) < 0.3


def _visible(kps: list[list[float]]) -> tuple[bool, bool]:
    head = max(s for _, _, s in kps[0:5]) >= HEAD_KP
    torso = (max(kps[5][2], kps[6][2]) >= TORSO_KP) and (max(kps[11][2], kps[12][2]) >= TORSO_KP)
    return head, torso


def head_point(p: Person) -> tuple[float, float] | None:
    """(lon, lat) of the head from the keypoints, or None when no head keypoint is reliable."""
    pts = [(x, y) for x, y, sc in p.keypoints[0:5] if sc >= 0.3]
    if not pts:
        return None
    x, y = sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts)
    return _px_to_lonlat(x, y, FOCUS_SIZE, p.focus_fov, *p.focus_at)


def head_view(pano: np.ndarray, p: Person) -> Image.Image | None:
    """Close-up of the head (and shoulders), rendered from the full-resolution panorama."""
    hp = head_point(p)
    if hp is None:
        return None
    return render_view(pano, 448, max(2.5, 0.4 * p.height), hp[0], hp[1])


def _brightness(img: Image.Image) -> float:
    """Mean brightness (0-255) of the middle of an image."""
    g = img.convert("L")
    w, h = g.size
    return float(np.asarray(g.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4))).mean())


def _duplicate(a: Person, b: Person) -> bool:
    """The same worker found twice (from two groups): the same body box, or one box is a shorter copy
    of the other (same head, same column, lies inside it). A different person standing behind someone
    also lies inside their box, but off to one side or with the head lower down.
    (Pose keypoints are not used here: for a half-hidden person they often land on the front person's head.)"""
    if _same(a, b):
        return True
    i, aa, ab = _inter(a, b)
    if i < 0.8 * min(aa, ab):
        return False
    ax1, _, ax2, atop = _rect(a)
    bx1, _, bx2, btop = _rect(b)
    width = max(ax2 - ax1, bx2 - bx1)
    dlon = abs(((a.lon - b.lon + 180) % 360) - 180)
    return dlon < 0.3 * width and abs(atop - btop) < 0.1 * max(a.height, b.height)


def person_crop(p: Person) -> Image.Image:
    """The person only: their box with a margin, everything outside the box greyed and blurred."""
    img = p.focus
    x1, y1, x2, y2 = p.box
    w, h = x2 - x1, y2 - y1
    m = 0.15 * max(w, h)
    cx1, cy1, cx2, cy2 = max(0, x1 - m), max(0, y1 - m), min(img.width, x2 + m), min(img.height, y2 + m)
    crop = img.crop((int(cx1), int(cy1), int(cx2), int(cy2)))
    bg = crop.filter(ImageFilter.GaussianBlur(6)).convert("L").convert("RGB")
    bg = Image.blend(bg, Image.new("RGB", bg.size, (128, 128, 128)), 0.5)
    mask = Image.new("L", crop.size, 0)
    ImageDraw.Draw(mask).rectangle([x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1], fill=255)
    out = Image.composite(crop, bg, mask)
    s = 448 / max(out.size)
    if s > 1:
        out = out.resize((round(out.width * s), round(out.height * s)), Image.LANCZOS)
    return out


def boxed_view(p: Person) -> Image.Image:
    """The person-centred view with a magenta box around the person."""
    img = p.focus.copy()
    x1, y1, x2, y2 = p.box
    ImageDraw.Draw(img).rectangle((x1 - 5, y1 - 5, x2 + 5, y2 + 5), outline=(255, 0, 255), width=4)
    return img


EVIDENCE_COLOURS = {"suspected": (239, 68, 68), "uncertain": (245, 158, 11), "compliant": (34, 197, 94),
                    "not_judgeable": (100, 116, 139)}   # same colours as the review panel
EVIDENCE_DIM = 0.45   # brightness kept outside the person's box, so it is clear which worker is meant


def evidence(p: Person, status: str = "suspected") -> bytes:
    """The person-centred view with this person picked out: everything outside their box dimmed, and a thick
    outline in the finding's colour with a white edge (visible on any background, and still visible when the
    picture is shown as a small tile). When the head was looked at closely, that close-up is inset in the top
    corner (away from the person) so the reviewer sees what the AI judged."""
    img = p.focus.copy()
    x1, y1, x2, y2 = (int(round(v)) for v in p.box)
    pad = max(4, img.width // 100)
    bx = (max(0, x1 - pad), max(0, y1 - pad), min(img.width - 1, x2 + pad), min(img.height - 1, y2 + pad))
    lit = img.crop(bx)
    img = Image.eval(img, lambda v: int(v * EVIDENCE_DIM))
    img.paste(lit, bx[:2])
    d = ImageDraw.Draw(img)
    w = max(4, img.width // 120)
    d.rectangle(bx, outline=(255, 255, 255), width=w + 4)
    d.rectangle((bx[0] + 2, bx[1] + 2, bx[2] - 2, bx[3] - 2), outline=EVIDENCE_COLOURS.get(status, (239, 68, 68)), width=w)
    if p.head_jpeg:
        inset = Image.open(io.BytesIO(p.head_jpeg)).convert("RGB")
        side = img.width // 3
        inset = inset.resize((side, side), Image.LANCZOS)
        x = 6 if (p.box[0] + p.box[2]) / 2 > img.width / 2 else img.width - side - 6
        ImageDraw.Draw(img).rectangle([x - 3, 3, x + side + 2, side + 8], fill=(255, 255, 255))
        img.paste(inset, (x, 6))
    return _jpeg(img)


def _status_for(head: str, vest: str, head_visible: bool, torso_visible: bool, rules: Rules) -> tuple[str, str, str, str]:
    """(status, hard_hat, vest, reason) from the judge's answer and what the keypoints say is visible."""
    hat = {"hard hat": "yes", "unclear": "unclear"}.get(head, "no")
    if not head_visible:
        hat = "not visible"
    if not torso_visible and vest != "yes":
        vest = "not visible"
    needed = [(n, v) for n, v, req in (("hard hat", hat, rules.hard_hat), ("vest", vest, rules.vest)) if req]
    missing = [n for n, v in needed if v == "no"]
    unknown = [n for n, v in needed if v in ("unclear", "not visible")]
    if missing:
        what = f"no {' and no '.join(missing)}"
        if "hard hat" in missing and head not in ("bare head",):
            what += f" (head: {head})"
        return "suspected", hat, vest, f"AI: {what}"
    if unknown:
        why = ", ".join(f"{n} {'not visible' if v == 'not visible' else 'unclear'}" for n, v in needed if v in ("unclear", "not visible"))
        status = "not_judgeable" if all(v == "not visible" for n, v in needed if v in ("unclear", "not visible")) else "uncertain"
        return status, hat, vest, f"AI could not judge: {why}"
    return "compliant", hat, vest, None


def run_check(pano: np.ndarray, rules: Rules, judge: JudgeFn = ollama_judge, head_judge: JudgeFn = ollama_head_judge,
              worker: VisionWorker | None = None, progress: Callable[[int, int], None] | None = None,
              debug: list | None = None, master=None, *,
              activity_judge: ActivityFn = ollama_activity_judge,
              person_judge: PersonFn = ollama_person_judge) -> CheckResult:
    """master: a safety_master.Master for a cloud second opinion on flagged, uncertain and spot-checked people
    (None = local judge only). When the rulebook lists activities, each judged person also gets an
    activity, and that activity's PPE is added to the baseline for them (never taken away)."""
    baseline = rules
    if master is not None:
        from app.services import safety_master   # imported here: safety_master imports this module
    t0 = time.time()
    worker = worker or VisionWorker()
    views_total = len(LAYOUT) + len(ZOOM_LAYOUT)
    people = find_people(pano, worker, progress, debug)
    steps = views_total + len(people)

    findings: list[Finding] = []
    judged = 0
    for p in people:
        rules = baseline   # an activity's extra PPE applies to that one person only
        head_vis, torso_vis = _visible(p.keypoints)
        f = Finding(kind="person", status="compliant", lon=p.lon, lat=p.lat, size_deg=p.height,
                    outline=p.outline, view=p.view, also_in=p.also_in)
        if p.height < MIN_HEIGHT_DEG:
            f.status, f.hard_hat, f.vest = "not_judgeable", "not visible", "not visible"
            f.reason = f"too small to judge ({p.height:.1f}° tall)"
        elif not head_vis and not torso_vis:
            f.status, f.hard_hat, f.vest = "not_judgeable", "not visible", "not visible"
            f.reason = "head and upper body hidden or cut off"
        elif (p.zoom_only or p.score < SURE_THRESHOLD) and not person_judge(person_crop(p), boxed_view(p)):
            # A weak detection the AI doubts is a person. Not flagged for PPE (it may be a rock or a bag), not
            # hidden either (it may be a worker behind a pillar).
            judged += 2
            f.status, f.hard_hat, f.vest = "uncertain", "unclear", "unclear"
            f.reason = "the AI is not sure this is a person - a person must decide"
        else:
            judged += 1
            ans = judge(person_crop(p))
            activity_unknown = False
            if ans is not None and baseline.activities:
                said = activity_judge(person_crop(p), baseline)
                judged += 1
                activity_unknown = said is None   # unclear or no answer; "other" is an answer
                f.activity = said if said not in (None, OTHER) else None
                rules = baseline.for_activity(f.activity)
            if ans is None:
                f.status, f.hard_hat, f.vest = "uncertain", "unclear", "unclear"
                f.reason = "the AI gave no valid answer for this person"
            else:
                vest = ans["vest"]
                coveralls = ans.get("clothing") == "coloured coveralls with little reflective tape"
                if coveralls and rules.coloured_coveralls in ("yes", "no"):
                    vest = rules.coloured_coveralls   # the project decided whether these count as hi-vis
                f.status, f.hard_hat, f.vest, f.reason = _status_for(ans["head"], vest, head_vis, torso_vis, rules)
                if coveralls and rules.vest:
                    if rules.coloured_coveralls == "ask" and f.status == "uncertain":
                        f.reason = ("coloured coveralls with little reflective tape - whether that counts as "
                                    "high-visibility is a site rule (see project rules), a person must decide")
                    elif rules.coloured_coveralls == "no" and f.vest == "no":
                        f.reason = (f.reason or "") + " (coloured coveralls do not count as hi-vis on this project)"
                if f.hard_hat == "no" and rules.hard_hat:
                    # "no hard hat" is checked again on a close-up of the head. The close-up may
                    # confirm the flag but never clear it: if it disagrees, a person decides.
                    hv = head_view(pano, p)
                    second = head_judge(hv) if hv is not None else None
                    judged += 1
                    if hv is not None:
                        p.head_jpeg = _jpeg(hv)
                    dark = hv is not None and _brightness(hv) < TOO_DARK
                    behind = _from_behind(p.keypoints) and ans["head"] in ("cap or beanie", "hood") \
                        and (second is None or second["head"] in ("cap or beanie", "hood", "hard hat", "unclear"))
                    if behind:
                        # from behind, a cap or hood and a hard hat look alike (the models confuse them)
                        f.status, f.hard_hat = "uncertain", "unclear"
                        f.reason = (f"seen from behind: AI says {ans['head']}, but from behind a cap and a hard hat "
                                    "look alike - a person must decide" + ("; AI: no vest" if f.vest == "no" else ""))
                    elif dark:
                        f.status, f.hard_hat = "uncertain", "unclear"
                        f.reason = (f"whole person: {ans['head']}, but the head is too dark to judge - a person must decide"
                                    + ("; AI: no vest" if f.vest == "no" else ""))
                    elif second is None or second["head"] in ("hard hat", "unclear"):
                        said = second["head"] if second else "no answer"
                        f.status, f.hard_hat = "uncertain", "unclear"
                        f.reason = (f"whole person: {ans['head']}; close-up of the head: {said} - a person must decide"
                                    + ("; AI: no vest" if f.vest == "no" else ""))
                    else:
                        f.reason = (f"AI: no hard hat ({ans['head']}; close-up of the head: {second['head']})"
                                    + (", no vest" if f.vest == "no" else ""))
            sent_because = safety_master.send_reason(f.status, master) if master is not None else None
            if sent_because:
                hv = head_view(pano, p) if head_vis else None
                calls_before = master.calls
                op = master.opinion(person_crop(p), hv)
                judged += master.calls - calls_before
                if op is not None and op.close_up is not None and p.head_jpeg is None and hv is not None:
                    p.head_jpeg = _jpeg(hv)   # the reviewer sees the close-up the master judged
                f.status, f.hard_hat, f.vest, f.reason, f.second_opinion = safety_master.combine(
                    f.status, f.hard_hat, f.vest, f.reason, op, head_visible=head_vis, torso_visible=torso_vis,
                    rules=rules, label=master.label, sent_because=sent_because)
            # say why a PPE item the project doesn't always need was required for this person
            added = [n for n, base, now, got in (("hard hat", baseline.hard_hat, rules.hard_hat, f.hard_hat),
                                                 ("hi-vis", baseline.vest, rules.vest, f.vest))
                     if now and not base and got != "yes"]
            if added and f.reason and f.status != "compliant":
                f.reason += f" ({' and '.join(added)} required for {f.activity})"
            if activity_unknown and f.status == "compliant":
                # Nobody is cleared without a valid answer: if some activity would need PPE this person
                # doesn't clearly have, and the AI can't tell what they are doing, a person decides.
                strict = baseline.strictest()
                extra = [n for n, base, req, got in (("hard hat", baseline.hard_hat, strict.hard_hat, f.hard_hat),
                                                     ("hi-vis", baseline.vest, strict.vest, f.vest))
                         if req and not base and got != "yes"]
                if extra:
                    needs = [a.name for a in baseline.activities
                             if ("hard hat" in extra and a.hard_hat) or ("hi-vis" in extra and a.vest)]
                    f.status = "uncertain"
                    f.reason = (f"the AI could not tell what this person is doing; {' and '.join(extra)} "
                                f"{'is' if len(extra) == 1 else 'are'} required for {', '.join(needs)} - "
                                "a person must decide")
        # every person gets a picture, so a reviewer can also check the ones the AI called compliant
        f.evidence_jpeg = evidence(p, f.status)
        findings.append(f)
        if progress:
            progress(steps + len(findings), steps + len(people))
        if debug is not None:
            debug.append({"lon": p.lon, "lat": p.lat, "height": p.height, "score": p.score, "fov": p.focus_fov,
                          "cut": p.cut, "head": head_vis, "torso": torso_vis, "status": f.status,
                          "hard_hat": f.hard_hat, "vest": f.vest, "reason": f.reason, "views": [p.view] + p.also_in,
                          "second_opinion": f.second_opinion,
                          "_person": p})
    return CheckResult(views_total=views_total, views_unchecked=[], findings=findings,
                       seconds=time.time() - t0, second_looks=judged)
