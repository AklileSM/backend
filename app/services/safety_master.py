"""Second opinion ("master") for the PPE safety check: a cloud model re-judges some people.

The local judge (qwen3.8:27b on our GPU server) judges everyone. Sent to the master afterwards:
  - people the local judge flagged (suspected),
  - people it was unsure about (uncertain),
  - a random share of the people it called compliant (SAFETY_MASTER_SPOT_CHECK, default 10%),
    the only way to catch the local judge's misses.
People the keypoints call not judgeable are never sent.

The master answers the same two questions as the local judge, with the same prompts and answer
options (safety_detect.JUDGE_PROMPT / HEAD_PROMPT), on the same pictures: the person crop, and the
head close-up when the whole-person answer is not "hard hat" / "unclear". It does not see the local
judge's answer, so it judges exactly as it did in the model comparison (Gemini 3.8 Flash: 3/3
violations, 0 false flags on the 41-worker hand count, backend/scripts/portkey/README.md).

Combining (combine below). The master may confirm a flag, add one, or hand a disagreement to a
person; it never clears a flag on its own, until review numbers show it can be trusted to:
  local flagged,   master agrees            -> flagged ("confirmed by the second opinion")
  local flagged,   master says fine/unclear -> uncertain: a person decides, both opinions shown
  local compliant, master says violation    -> flagged, recorded as a miss of the local judge
  local compliant, master fine / unclear    -> stays compliant
  local uncertain, anything                 -> stays uncertain, the master's view added to the reason
  master gives no answer                    -> the local result stands
Every person sent is recorded on the finding (Finding.second_opinion) with the reason it was sent,
the master's answers and the verdict, so the accuracy panel can show who was right when they
disagreed.

The model is reached through an OpenAI-style chat endpoint (default: NYU's Portkey gateway) with a
strict JSON schema. Person crops show faces: the master is off unless SAFETY_MASTER_ENABLED is set.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import random
from collections.abc import Callable
from dataclasses import dataclass

import httpx
from PIL import Image

from app.config import get_settings
from app.services import safety_detect as sd
from app.services.safety_check import Rules

logger = logging.getLogger(__name__)

# after this many failed calls in a row the master is skipped for the rest of the check
# (e.g. the gateway is unreachable off the NYU network), so a check is not slowed down by timeouts
MAX_FAILURES_IN_A_ROW = 3

COVERALLS = "coloured coveralls with little reflective tape"

_shared_http = httpx.Client()   # kept-alive connection to the gateway, shared by all checks


def _strict(schema: dict) -> dict:
    return {**schema, "additionalProperties": False}


@dataclass
class Opinion:
    """The master's answers for one person."""

    head: str               # whole-person picture: head covering
    clothing: str           # whole-person picture: clothing
    close_up: str | None    # head close-up: head covering (asked only when needed)

    def hat(self) -> str:
        """yes / no / unclear, by the same rule as the pipeline: the close-up may confirm a missing hard hat, never
        create one, and a disagreement between the two pictures is unclear."""
        if self.head == "hard hat":
            return "yes"
        if self.head == "unclear":
            return "unclear"
        if self.close_up is not None and self.close_up not in ("hard hat", "unclear"):
            return "no"
        return "unclear"

    def vest(self, rules: Rules) -> str:
        if self.clothing == COVERALLS and rules.coloured_coveralls in ("yes", "no"):
            return rules.coloured_coveralls
        return sd.CLOTHING_VEST[self.clothing]

    def describe(self) -> str:
        close = f" (close-up of the head: {self.close_up})" if self.close_up else ""
        return f"head: {self.head}{close}, clothing: {self.clothing}"


class Master:
    """Client for the second-opinion model. ask() never raises: no valid answer = None."""

    def __init__(self, model: str, url: str, key: str, spot_check: float = 0.1, timeout: float = 60.0,
                 max_tokens: int = 3000, http: httpx.Client | None = None, rng: Callable[[], float] = random.random):
        self.model, self.url, self.key = model, url, key
        self.rate = max(0.0, min(1.0, spot_check))
        self.timeout, self.max_tokens = timeout, max_tokens
        self.http = http or _shared_http
        self.rng = rng
        self.failures = 0
        self.calls = 0

    @property
    def label(self) -> str:
        """Short model name for labels and reasons, e.g. "gemini-3.8-flash"."""
        return self.model.rsplit("/", 1)[-1].removeprefix("anthropic.")

    def spot_check(self) -> bool:
        return self.rng() < self.rate

    def _ask(self, img: Image.Image, prompt: str, schema: dict) -> dict | None:
        if self.failures >= MAX_FAILURES_IN_A_ROW:
            return None
        buf = io.BytesIO()
        img.convert("RGB").save(buf, "JPEG", quality=92)
        data = base64.b64encode(buf.getvalue()).decode()
        body = {
            "model": self.model, "max_completion_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}]}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "answer", "strict": True, "schema": _strict(schema)}},
        }
        for attempt in (1, 2):
            self.calls += 1
            try:
                r = self.http.post(self.url, json=body, timeout=self.timeout,
                                   headers={"Authorization": f"Bearer {self.key}"})
                if r.status_code >= 500 and attempt == 1:
                    continue
                r.raise_for_status()
                content = r.json()["choices"][0]["message"].get("content") or ""
                ans = json.loads(content)
                if not isinstance(ans, dict):
                    raise ValueError("answer is not a JSON object")
                self.failures = 0
                return ans
            except httpx.TimeoutException:
                if attempt == 1:
                    continue
                logger.info("safety master: %s timed out", self.model)
            except Exception as exc:  # noqa: BLE001  (the key is never in the message: it is only in a header)
                logger.info("safety master: %s gave no valid answer: %s", self.model, str(exc)[:200])
            break
        self.failures += 1
        return None

    def opinion(self, person_img: Image.Image, head_img: Image.Image | None) -> Opinion | None:
        """Both questions, as in the model comparison. None = no valid answer."""
        ans = self._ask(person_img, sd.JUDGE_PROMPT, sd.JUDGE_SCHEMA)
        if ans is None or ans.get("head") not in sd.HEADS or ans.get("clothing") not in sd.CLOTHING:
            return None
        close_up = None
        if ans["head"] not in ("hard hat", "unclear") and head_img is not None:
            second = self._ask(head_img, sd.HEAD_PROMPT, sd.HEAD_SCHEMA)
            if second is not None and second.get("head") in sd.HEADS:
                close_up = second["head"]
        return Opinion(head=ans["head"], clothing=ans["clothing"], close_up=close_up)


def from_settings() -> Master | None:
    """The configured master, or None when it is off or has no key."""
    s = get_settings()
    if not s.safety_master_enabled:
        return None
    if not s.portkey_api_key:
        logger.warning("safety master is on but PORTKEY_API_KEY is not set: no second opinion")
        return None
    return Master(s.safety_master_model, s.safety_master_url, s.portkey_api_key, s.safety_master_spot_check,
                  s.safety_master_timeout_seconds, s.safety_master_max_tokens)


def send_reason(status: str, master: Master) -> str | None:
    """Why a person goes to the master, or None when they do not."""
    if status == "suspected":
        return "flagged"
    if status == "uncertain":
        return "uncertain"
    if status == "compliant" and master.spot_check():
        return "spot_check"
    return None


def combine(status: str, hard_hat: str, vest: str, reason: str | None, op: Opinion | None, *, head_visible: bool,
            torso_visible: bool, rules: Rules, label: str, sent_because: str
            ) -> tuple[str, str, str, str | None, dict]:
    """(status, hard_hat, vest, reason, record) after the master's opinion; see the module docstring."""
    record: dict = {"model": label, "sent_because": sent_because,
                    "local": {"status": status, "hard_hat": hard_hat, "vest": vest}}
    who = f"second opinion ({label})"
    if op is None:
        record["verdict"] = "no_answer"
        if status != "compliant":
            reason = (reason or "") + f"; {who}: no answer"
        return status, hard_hat, vest, reason, record

    m_hat = op.hat() if head_visible else "not visible"
    m_vest = op.vest(rules)
    if not torso_visible and m_vest != "yes":
        m_vest = "not visible"
    record.update(head=op.head, clothing=op.clothing, close_up=op.close_up, hard_hat=m_hat, vest=m_vest)

    items = [(name, local, mine) for name, local, mine, required in
             (("hard hat", hard_hat, m_hat, rules.hard_hat), ("vest", vest, m_vest, rules.vest)) if required]
    local_missing = [n for n, local, _ in items if local == "no"]
    m_missing = [n for n, _, mine in items if mine == "no"]
    m_unknown = [n for n, _, mine in items if mine in ("unclear", "not visible")]

    if status == "suspected":
        agreed = [n for n in local_missing if n in m_missing]
        if agreed:
            record["verdict"] = "agrees"
            return status, hard_hat, vest, (reason or "") + f"; confirmed by the {who}: no {' and no '.join(agreed)}", record
        record["verdict"] = "disagrees"
        if "hard hat" in local_missing:
            hard_hat = "unclear"
        if "vest" in local_missing:
            vest = "unclear"
        local_said = (reason or "").removeprefix("AI: ")
        return ("uncertain", hard_hat, vest,
                f"the two AIs disagree - a person must decide. Local AI: {local_said}. {who.capitalize()}: {op.describe()}",
                record)

    if status == "compliant":
        if m_missing:
            record["verdict"] = "caught_miss"
            if "hard hat" in m_missing:
                hard_hat = "no"
            if "vest" in m_missing:
                vest = "no"
            return ("suspected", hard_hat, vest,
                    f"{who.capitalize()}: no {' and no '.join(m_missing)} ({op.describe()}); the local AI said compliant",
                    record)
        record["verdict"] = "unclear" if m_unknown else "agrees"
        return status, hard_hat, vest, reason, record

    # uncertain (or anything else): a person decides anyway; the master's view helps them
    if m_missing:
        record["verdict"] = "says_violation"
        view = f"no {' and no '.join(m_missing)}"
    elif m_unknown:
        record["verdict"] = "unclear"
        view = f"{' and '.join(m_unknown)} unclear"
    else:
        record["verdict"] = "says_ok"
        view = "hard hat and vest fine" if len(items) == 2 else f"{items[0][0]} fine" if items else "fine"
    return status, hard_hat, vest, (reason or "") + f"; {who}: {view} ({op.describe()})", record
