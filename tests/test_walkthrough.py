"""Walkthrough videos: stop markers sent with a route video reach the page, cleaned
(flexible payload data, part B)."""

import os
import unittest

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.services.walkthrough import MAX_STOPS, clean_walkthrough  # noqa: E402
from tests.test_payload_data import _ApiCase  # noqa: E402


class CleanWalkthroughTests(unittest.TestCase):
    def test_stops_are_sorted_and_cleaned(self) -> None:
        out = clean_walkthrough({"mission_id": "m-1", "stops": [
            {"t": 30.456, "label": "pump", "capture_id": "cap-2", "step_index": 2},
            {"t": 12, "waypoint_name": "boiler", "step_index": 1},
            {"t": -1, "label": "before start"},
            {"t": "nan", "label": "nonsense"},
            {"t": None},
            "not a stop",
            {"t": 40, "label": "x" * 500, "capture_id": {"bad": 1}, "step_index": True},
            {"t": 50},
        ]})
        self.assertEqual(out["mission_id"], "m-1")
        self.assertEqual([s["t"] for s in out["stops"]], [12.0, 30.46, 40.0, 50.0])
        self.assertEqual(out["stops"][0], {"t": 12.0, "label": "boiler", "step_index": 1})
        self.assertEqual(out["stops"][1]["capture_id"], "cap-2")
        self.assertEqual(len(out["stops"][2]["label"]), 120)
        self.assertNotIn("capture_id", out["stops"][2])
        self.assertNotIn("step_index", out["stops"][2])
        self.assertEqual(out["stops"][3]["label"], "Stop 4")

    def test_nothing_to_show(self) -> None:
        for raw in (None, "x", {}, {"stops": "x"}, {"stops": [{"t": -5}]}):
            self.assertIsNone(clean_walkthrough(raw))

    def test_long_routes_are_capped(self) -> None:
        out = clean_walkthrough({"stops": [{"t": i} for i in range(MAX_STOPS + 50)]})
        self.assertEqual(len(out["stops"]), MAX_STOPS)


class WalkthroughUploadTests(_ApiCase):
    def test_markers_sent_with_the_video_reach_the_explorer(self) -> None:
        payload = {"id": "camera", "kind": "camera_360", "name": "Insta360 X4",
                   "walkthrough": {"stops": [{"t": 3, "label": "pump"}, {"t": 1.5, "label": "boiler"}]}}
        up = self.robot_upload("route.mp4", b"mp4-bytes", "video360", payload=payload)
        self.assertEqual(up.status_code, 200, up.text)
        files = self.client.get("/api/files/explorer/room/lobby", params={"project_id": self.project.id})
        self.assertEqual(files.status_code, 200, files.text)
        body = files.text
        self.assertIn('"walkthrough"', body)
        self.assertLess(body.index('"boiler"'), body.index('"pump"'))  # sorted by time

    def test_ordinary_files_are_unchanged(self) -> None:
        up = self.robot_upload("photo.jpg", b"\xff\xd8\xff jpeg", "image",
                               payload={"id": "camera", "kind": "camera_360"})
        self.assertEqual(up.status_code, 200, up.text)
        from app.api.files.common import _payload_summary
        from app.models import FileAsset

        with self.fresh() as db:
            summary = _payload_summary(db.get(FileAsset, up.json()["id"]))
        self.assertEqual(summary, {"id": "camera", "kind": "camera_360"})


if __name__ == "__main__":
    unittest.main()
