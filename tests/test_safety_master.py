"""Cloud second opinion ("master") of the PPE safety check (services/safety_master.py).
The gateway, the vision worker and the local judge are faked: no network, no money."""
import json
import unittest
from unittest import mock

import httpx
from PIL import Image

from app.api import safety as safety_api
from app.models import SafetyCheck, SafetyFinding
from app.services import safety_check as sc
from app.services import safety_detect as sd
from app.services import safety_master as sm
from tests.test_safety_detect import FakeWorker, LEGS_KPS, judge_with, pano

RULES = sc.Rules()
IMG = Image.new("RGB", (64, 64), (128, 128, 128))


class FakeResponse:
    def __init__(self, status: int, payload: dict | None = None):
        self.status_code, self.payload = status, payload

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(f"HTTP {self.status_code}", request=None, response=None)


class FakeGateway:
    """Answers each call with the next item of `answers` (a dict = the model's JSON answer, an int = HTTP error)."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.bodies, self.headers = [], []

    def post(self, url, json=None, timeout=None, headers=None):  # noqa: A002
        self.bodies.append(json)
        self.headers.append(headers)
        a = self.answers.pop(0) if self.answers else 500
        if isinstance(a, int):
            return FakeResponse(a, {"error": "boom"})
        return FakeResponse(200, {"choices": [{"message": {"content": globals()["json"].dumps(a)}}]})


def master(gateway, rate=0.0):
    return sm.Master("@vertexai/gemini-3.8-flash", "https://gateway.test/v1/chat/completions", "secret-key",
                     spot_check=rate, http=gateway, rng=lambda: 0.5)


def combine(status, hat, vest, op, reason="AI: x", head=True, torso=True, rules=RULES, why="flagged"):
    return sm.combine(status, hat, vest, reason, op, head_visible=head, torso_visible=torso, rules=rules,
                      label="gemini-3.8-flash", sent_because=why)


class OpinionTests(unittest.TestCase):
    def test_hat_rule_matches_the_pipeline(self):
        self.assertEqual(sm.Opinion("hard hat", "hi-vis vest", None).hat(), "yes")
        self.assertEqual(sm.Opinion("turban", "hi-vis vest", "turban").hat(), "no")
        self.assertEqual(sm.Opinion("turban", "hi-vis vest", "hard hat").hat(), "unclear",
                         "the close-up disagreeing never makes a flag")
        self.assertEqual(sm.Opinion("cap or beanie", "hi-vis vest", None).hat(), "unclear", "no close-up, no flag")

    def test_coloured_coveralls_follow_the_project_rule(self):
        op = sm.Opinion("hard hat", sm.COVERALLS, None)
        self.assertEqual(op.vest(sc.Rules(coloured_coveralls="ask")), "unclear")
        self.assertEqual(op.vest(sc.Rules(coloured_coveralls="yes")), "yes")
        self.assertEqual(op.vest(sc.Rules(coloured_coveralls="no")), "no")


class CombineTests(unittest.TestCase):
    def test_both_say_violation_stays_flagged(self):
        st, hat, vest, reason, rec = combine("suspected", "no", "yes", sm.Opinion("turban", "hi-vis vest", "turban"))
        self.assertEqual((st, hat, rec["verdict"]), ("suspected", "no", "agrees"))
        self.assertIn("confirmed by the second opinion", reason)

    def test_master_never_clears_a_flag(self):
        st, hat, vest, reason, rec = combine("suspected", "no", "yes", sm.Opinion("hard hat", "hi-vis vest", None),
                                             reason="AI: no hard hat (turban; close-up of the head: turban)")
        self.assertEqual((st, hat, rec["verdict"]), ("uncertain", "unclear", "disagrees"))
        self.assertIn("a person must decide", reason)
        self.assertIn("turban", reason, "the local AI's answer is shown")
        self.assertIn("head: hard hat", reason, "the master's answer is shown")

    def test_master_unclear_on_a_flag_goes_to_a_person(self):
        st, *_ , rec = combine("suspected", "yes", "no", sm.Opinion("hard hat", "unclear", None))
        self.assertEqual((st, rec["verdict"]), ("uncertain", "disagrees"))

    def test_spot_check_catches_a_miss(self):
        st, hat, vest, reason, rec = combine("compliant", "yes", "yes", sm.Opinion("hard hat", "plain work clothes", None),
                                             reason=None, why="spot_check")
        self.assertEqual((st, vest, rec["verdict"], rec["sent_because"]), ("suspected", "no", "caught_miss", "spot_check"))
        self.assertIn("the local AI said compliant", reason)

    def test_spot_check_agreeing_changes_nothing(self):
        st, hat, vest, reason, rec = combine("compliant", "yes", "yes", sm.Opinion("hard hat", "hi-vis vest", None),
                                             reason=None, why="spot_check")
        self.assertEqual((st, reason, rec["verdict"]), ("compliant", None, "agrees"))

    def test_spot_check_unclear_stays_compliant(self):
        st, *_, rec = combine("compliant", "yes", "yes", sm.Opinion("unclear", "hi-vis vest", None), reason=None,
                              why="spot_check")
        self.assertEqual((st, rec["verdict"]), ("compliant", "unclear"))

    def test_hidden_torso_is_never_a_vest_flag(self):
        st, *_, rec = combine("compliant", "yes", "not visible", sm.Opinion("hard hat", "plain work clothes", None),
                              reason=None, torso=False, why="spot_check")
        self.assertEqual(st, "compliant")
        self.assertEqual(rec["vest"], "not visible")

    def test_uncertain_stays_uncertain_with_both_views(self):
        st, hat, vest, reason, rec = combine("uncertain", "unclear", "yes", sm.Opinion("turban", "hi-vis vest", "turban"),
                                             reason="seen from behind", why="uncertain")
        self.assertEqual((st, rec["verdict"]), ("uncertain", "says_violation"))
        self.assertTrue(reason.startswith("seen from behind; second opinion"))

    def test_no_answer_keeps_the_local_result(self):
        st, hat, vest, reason, rec = combine("suspected", "no", "yes", None)
        self.assertEqual((st, hat, rec["verdict"]), ("suspected", "no", "no_answer"))

    def test_items_not_required_are_ignored(self):
        st, *_ = combine("compliant", "yes", "yes", sm.Opinion("hard hat", "plain work clothes", None), reason=None,
                         rules=sc.Rules(vest=False), why="spot_check")
        self.assertEqual(st, "compliant")


class GatewayTests(unittest.TestCase):
    def test_request_shape_and_answer(self):
        gw = FakeGateway({"head": "turban", "clothing": "hi-vis vest"}, {"head": "turban"})
        op = master(gw).opinion(IMG, IMG)
        self.assertEqual((op.head, op.clothing, op.close_up), ("turban", "hi-vis vest", "turban"))
        body = gw.bodies[0]
        self.assertEqual(body["model"], "@vertexai/gemini-3.8-flash")
        self.assertEqual(body["max_completion_tokens"], 3000)
        fmt = body["response_format"]["json_schema"]
        self.assertTrue(fmt["strict"])
        self.assertFalse(fmt["schema"]["additionalProperties"])
        self.assertEqual(body["messages"][0]["content"][0]["text"], sd.JUDGE_PROMPT, "same prompt as the local judge")
        self.assertTrue(body["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(gw.bodies[1]["messages"][0]["content"][0]["text"], sd.HEAD_PROMPT)
        self.assertEqual(gw.headers[0]["Authorization"], "Bearer secret-key")

    def test_close_up_asked_only_when_needed(self):
        gw = FakeGateway({"head": "hard hat", "clothing": "hi-vis vest"})
        op = master(gw).opinion(IMG, IMG)
        self.assertIsNone(op.close_up)
        self.assertEqual(len(gw.bodies), 1)

    def test_invalid_answer_is_none(self):
        self.assertIsNone(master(FakeGateway({"head": "helmet", "clothing": "hi-vis vest"})).opinion(IMG, IMG))

    def test_server_error_is_retried_once(self):
        gw = FakeGateway(502, {"head": "hard hat", "clothing": "hi-vis vest"})
        self.assertIsNotNone(master(gw).opinion(IMG, IMG))
        self.assertEqual(len(gw.bodies), 2)

    def test_gives_up_after_repeated_failures(self):
        gw = FakeGateway()   # every call fails
        m = master(gw)
        for _ in range(5):
            self.assertIsNone(m.opinion(IMG, IMG))
        self.assertEqual(len(gw.bodies), 2 * sm.MAX_FAILURES_IN_A_ROW, "no more calls once it has failed 3 times")

    def test_key_never_logged(self):
        with self.assertLogs("app.services.safety_master", level="INFO") as logs:
            master(FakeGateway(401)).opinion(IMG, IMG)
        self.assertNotIn("secret-key", "\n".join(logs.output))

    def test_off_without_setting_or_key(self):
        s = safety_api.settings
        with mock.patch.object(s, "safety_master_enabled", False):
            self.assertIsNone(sm.from_settings())
        with mock.patch.object(s, "safety_master_enabled", True), mock.patch.object(s, "portkey_api_key", ""):
            self.assertIsNone(sm.from_settings())
        with mock.patch.object(s, "safety_master_enabled", True), mock.patch.object(s, "portkey_api_key", "k"):
            self.assertEqual(sm.from_settings().label, "gemini-3.8-flash")


class PipelineTests(unittest.TestCase):
    def run_with(self, judge_args, gateway, rate=0.0, kps=None):
        j, hj, _ = judge_with(**judge_args)
        worker = FakeWorker(kps=kps) if kps else FakeWorker()
        return sd.run_check(pano(), RULES, judge=j, head_judge=hj, worker=worker, master=master(gateway, rate))

    def test_flag_confirmed_by_master(self):
        gw = FakeGateway({"head": "turban", "clothing": "hi-vis vest"}, {"head": "turban"})
        f = self.run_with({"head": "turban", "close_up": "turban"}, gw).findings[0]
        self.assertEqual(f.status, "suspected")
        self.assertEqual(f.second_opinion["verdict"], "agrees")
        self.assertEqual(f.second_opinion["local"]["status"], "suspected")

    def test_flag_disputed_by_master_goes_to_a_person(self):
        gw = FakeGateway({"head": "hard hat", "clothing": "hi-vis vest"})
        f = self.run_with({"head": "turban", "close_up": "turban"}, gw).findings[0]
        self.assertEqual((f.status, f.hard_hat), ("uncertain", "unclear"))
        self.assertEqual(f.second_opinion["verdict"], "disagrees")

    def test_compliant_not_sent_without_spot_check(self):
        gw = FakeGateway()
        f = self.run_with({}, gw, rate=0.0).findings[0]
        self.assertEqual(f.status, "compliant")
        self.assertIsNone(f.second_opinion)
        self.assertEqual(gw.bodies, [])

    def test_spot_check_catches_a_miss(self):
        gw = FakeGateway({"head": "hard hat", "clothing": "plain work clothes"})
        f = self.run_with({}, gw, rate=1.0).findings[0]
        self.assertEqual((f.status, f.vest), ("suspected", "no"))
        self.assertEqual(f.second_opinion["verdict"], "caught_miss")

    def test_not_judgeable_never_sent(self):
        gw = FakeGateway()
        f = self.run_with({"head": "turban"}, gw, rate=1.0, kps=LEGS_KPS).findings[0]
        self.assertEqual(f.status, "not_judgeable")
        self.assertEqual(gw.bodies, [])

    def test_gateway_down_keeps_local_result(self):
        f = self.run_with({"head": "turban", "close_up": "turban"}, FakeGateway()).findings[0]
        self.assertEqual(f.status, "suspected")
        self.assertEqual(f.second_opinion["verdict"], "no_answer")


class MasterApiTests(unittest.TestCase):
    """A check started through the API with the master on: label, stored opinion, returned opinion."""

    def setUp(self):
        from tests.test_safety_detect import DetectorApiTests
        DetectorApiTests.setUp(self)   # same fake database, storage, worker and local judge (turban, turban)
        s = safety_api.settings
        gw = FakeGateway({"head": "hard hat", "clothing": "hi-vis vest"})
        for p in (mock.patch.object(s, "safety_master_enabled", True), mock.patch.object(s, "portkey_api_key", "k"),
                  mock.patch.object(sm, "from_settings", lambda: master(gw))):
            p.start()
            self.addCleanup(p.stop)

    def test_second_opinion_stored_and_returned(self):
        r = self.client.post(f"/api/safety/files/{self.file_id}/checks")
        self.assertEqual(r.status_code, 202, r.text)
        c = self.client.get(f"/api/safety/files/{self.file_id}/checks/latest").json()
        self.assertEqual(c["status"], "done", c.get("error"))
        self.assertIn(", checked by gemini-3.8-flash", c["model"])
        person = [f for f in c["findings"] if f["kind"] == "person"][0]
        self.assertEqual(person["ai_status"], "uncertain", "local turban vs master hard hat: a person decides")
        self.assertEqual(person["second_opinion"]["verdict"], "disagrees")
        self.assertEqual(person["second_opinion"]["local"]["status"], "suspected")

    def test_master_on_without_key_refuses_to_start(self):
        with mock.patch.object(safety_api.settings, "portkey_api_key", ""):
            r = self.client.post(f"/api/safety/files/{self.file_id}/checks")
        self.assertEqual(r.status_code, 503)
        # the setting's name goes to the log, not to the user
        self.assertEqual(r.json()["detail"], safety_api.CHECK_UNAVAILABLE)


class AccuracyTests(unittest.TestCase):
    def finding(self, ai_status, review, verdict):
        return SafetyFinding(kind="person", ai_status=ai_status, review_status=review,
                             second_opinion_json={"verdict": verdict} if verdict else None)

    def test_who_was_right_when_they_disagreed(self):
        check = SafetyCheck(model="detector-1 (..., checked by gemini-3.8-flash)")
        check.findings = [
            self.finding("suspected", "confirmed", "agrees"),
            self.finding("uncertain", "confirmed", "disagrees"),   # local flag was right
            self.finding("uncertain", "dismissed", "disagrees"),   # master was right
            self.finding("suspected", "confirmed", "caught_miss"),  # master caught a real miss
            self.finding("compliant", None, None),
        ]
        row = safety_api.accuracy_rows([check])[0]
        self.assertEqual((row.second_opinions, row.master_agreed, row.master_disagreed, row.master_caught),
                         (4, 1, 2, 1))
        self.assertEqual((row.local_right, row.master_right), (1, 2))

    def test_label_names_the_master(self):
        s = safety_api.settings
        with mock.patch.object(s, "safety_check_pipeline", "detector"), \
                mock.patch.object(s, "safety_master_enabled", True), mock.patch.object(s, "portkey_api_key", "k"):
            label = safety_api._pipeline_label()
        self.assertTrue(label.startswith(sd.PIPELINE_VERSION))
        self.assertIn(", checked by gemini-3.8-flash", label)
        self.assertLessEqual(len(label), 100)
        with mock.patch.object(s, "safety_check_pipeline", "detector"), mock.patch.object(s, "safety_master_enabled", False):
            self.assertNotIn("checked by", safety_api._pipeline_label())


if __name__ == "__main__":
    unittest.main()
