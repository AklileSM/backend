import csv
import io
import os
import unittest
from datetime import date, datetime

os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.api.files.mission_summary_export import (
    CSV_COLUMNS,
    _iter_summary_rows,
    _mission_statement,
    estimate_mission_summary_export,
)
from app.api.files.quality_export import _iter_csv
from app.database import Base
from app.models import Project, ProjectMember, RobotMission, RobotMissionStep, User


class MissionSummaryCsvExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(self.engine)

    def tearDown(self) -> None:
        self.engine.dispose()

    @staticmethod
    def _gate(
        *,
        outcome: str,
        passed: bool,
        attempts: int,
        selected: int,
        flags: list[str] | None = None,
    ) -> dict:
        return {
            "mode": "retry",
            "outcome": outcome,
            "passed": passed,
            "attempt_count": attempts,
            "max_attempts": 3,
            "selected_attempt": selected,
            "attempts": [
                {
                    "attempt": index,
                    "selected": index == selected,
                    "gate": {
                        "passed": passed if index == selected else False,
                        "flags": (flags or []) if index == selected else ["blur_laplacian_var_low"],
                    },
                }
                for index in range(1, attempts + 1)
            ],
        }

    def _fixture(self, db: Session) -> tuple[Project, User, RobotMission]:
        project = Project(name="Research Project", slug="research-project")
        member = User(username="researcher", password_hash="x")
        robot = User(username="go2w_001", password_hash="x", is_robot=True)
        db.add_all([project, member, robot])
        db.flush()
        db.add(ProjectMember(project_id=project.id, user_id=member.id, role="viewer"))

        progress_events = [
            {
                "phase": "going_to",
                "waypoint_index": index,
                "status": status,
                "navigation_result": "SUCCEEDED" if status == "succeeded" else "FAILED",
            }
            for index, status in ((1, "succeeded"), (2, "succeeded"), (3, "succeeded"), (4, "failed"))
        ]
        mission = RobotMission(
            id="mission-1",
            robot_user_id=robot.id,
            robot_username=robot.username,
            project_id=project.id,
            status="failed",
            capture_mode="panorama",
            capture_date=date(2026, 8, 5),
            waypoints_json=["first", "second", "warning", "blocked", "not-started"],
            robot_meta_json={"capture_outputs": ["image"]},
            result_json={"progress_events": progress_events},
            started_at=datetime(2026, 8, 5, 10, 0, 0),
            completed_at=datetime(2026, 8, 5, 10, 5, 0),
        )
        db.add(mission)
        db.flush()

        first_gate = self._gate(
            outcome="passed_first_attempt",
            passed=True,
            attempts=1,
            selected=1,
        )
        retry_gate = self._gate(
            outcome="passed_after_retry",
            passed=True,
            attempts=2,
            selected=2,
        )
        warning_gate = self._gate(
            outcome="failed_after_retries",
            passed=False,
            attempts=3,
            selected=3,
            flags=["mean_luminance_low"],
        )
        db.add_all(
            [
                RobotMissionStep(
                    mission_id=mission.id,
                    sequence_index=1,
                    waypoint_name="=unsafe-waypoint",
                    room_slug="room-a",
                    status="succeeded",
                    navigation_result="SUCCEEDED",
                    result_json={
                        "status": "SUCCEEDED",
                        "id": "image-1",
                        "capture_outputs": ["image"],
                        "navigation_result": "SUCCEEDED",
                        "quality_gate": first_gate,
                    },
                ),
                RobotMissionStep(
                    mission_id=mission.id,
                    sequence_index=2,
                    waypoint_name="Second",
                    room_slug="room-b",
                    status="succeeded",
                    navigation_result="SUCCEEDED",
                    result_json={
                        "status": "SUCCEEDED",
                        "id": "image-2",
                        "capture_outputs": ["image"],
                        "navigation_result": "SUCCEEDED",
                        "quality_gate": retry_gate,
                    },
                ),
                RobotMissionStep(
                    mission_id=mission.id,
                    sequence_index=3,
                    waypoint_name="Needs review",
                    room_slug="room-a",
                    status="succeeded",
                    navigation_result="SUCCEEDED",
                    result_json={
                        "status": "SUCCEEDED",
                        "id": "image-3",
                        "capture_outputs": ["image"],
                        "navigation_result": "SUCCEEDED",
                        "quality_gate": warning_gate,
                    },
                ),
                RobotMissionStep(
                    mission_id=mission.id,
                    sequence_index=4,
                    waypoint_name="Blocked",
                    room_slug="room-b",
                    status="failed",
                    error_message="Navigation aborted",
                    result_json={"status": "FAILED", "error": "Navigation aborted"},
                ),
                RobotMissionStep(
                    mission_id=mission.id,
                    sequence_index=5,
                    waypoint_name="Not started",
                    room_slug="room-a",
                    status="pending",
                ),
            ]
        )
        db.commit()
        return project, member, mission

    def test_summary_reports_coverage_failures_retries_and_quality_warnings(self) -> None:
        with Session(self.engine) as db:
            project, member, _mission = self._fixture(db)
            estimate = estimate_mission_summary_export(
                project_slug=project.slug,
                date_from=date(2026, 8, 5),
                date_to=date(2026, 8, 5),
                room_slug=[],
                db=db,
                current_user=member,
            )
            self.assertEqual((estimate.mission_count, estimate.waypoint_count), (1, 5))

            rows = list(
                _iter_summary_rows(
                    db=db,
                    stmt=_mission_statement(
                        project_id=project.id,
                        date_from=date(2026, 8, 5),
                        date_to=date(2026, 8, 5),
                    ),
                    project=project,
                    room_slugs=[],
                )
            )
            self.assertEqual(len(rows), 5)
            summary = rows[0]
            self.assertEqual(summary["mission_planned_waypoints"], 5)
            self.assertEqual(summary["mission_attempted_waypoints"], 4)
            self.assertEqual(summary["mission_visited_waypoints"], 3)
            self.assertEqual(summary["mission_successful_waypoints"], 3)
            self.assertEqual(summary["mission_failed_waypoints"], 1)
            self.assertEqual(summary["mission_unvisited_waypoints"], 2)
            self.assertEqual(summary["mission_recovered_after_retry_waypoints"], 1)
            self.assertEqual(summary["mission_quality_warning_waypoints"], 1)
            self.assertFalse(summary["all_waypoints_visited"])
            self.assertFalse(summary["all_waypoints_successful"])

            self.assertEqual(rows[0]["image_quality_outcome"], "passed_first_attempt")
            self.assertEqual(rows[0]["engineering_outcome"], "successful")
            self.assertEqual(rows[1]["image_quality_outcome"], "passed_on_attempt_2")
            self.assertEqual(rows[1]["engineering_outcome"], "recovered_after_retry")
            self.assertEqual(rows[2]["image_quality_outcome"], "failed_after_3_attempts")
            self.assertEqual(rows[2]["engineering_outcome"], "review_required")
            self.assertEqual(rows[3]["engineering_outcome"], "navigation_failed")
            self.assertEqual(rows[4]["engineering_outcome"], "unvisited")

    def test_room_filter_changes_rows_but_not_full_mission_totals(self) -> None:
        with Session(self.engine) as db:
            project, _member, _mission = self._fixture(db)
            rows = list(
                _iter_summary_rows(
                    db=db,
                    stmt=_mission_statement(project_id=project.id, date_from=None, date_to=None),
                    project=project,
                    room_slugs=["room-b"],
                )
            )
            self.assertEqual([row["waypoint_index"] for row in rows], [2, 4])
            self.assertEqual(rows[0]["mission_planned_waypoints"], 5)
            self.assertEqual(rows[0]["mission_unvisited_waypoints"], 2)

    def test_csv_sanitizes_names_and_has_one_value_for_every_column(self) -> None:
        with Session(self.engine) as db:
            project, _member, _mission = self._fixture(db)
            rows = _iter_summary_rows(
                db=db,
                stmt=_mission_statement(project_id=project.id, date_from=None, date_to=None),
                project=project,
                room_slugs=[],
            )
            raw = "".join(_iter_csv(rows, CSV_COLUMNS)).lstrip("\ufeff")
            parsed = list(csv.DictReader(io.StringIO(raw)))
            self.assertEqual(len(parsed), 5)
            self.assertEqual(parsed[0]["waypoint_name"], "'=unsafe-waypoint")
            self.assertEqual(tuple(parsed[0]), CSV_COLUMNS)

    def test_non_member_cannot_estimate_summary(self) -> None:
        with Session(self.engine) as db:
            project, _member, _mission = self._fixture(db)
            outsider = User(username="outsider", password_hash="x")
            db.add(outsider)
            db.commit()

            with self.assertRaises(HTTPException) as raised:
                estimate_mission_summary_export(
                    project_slug=project.slug,
                    date_from=None,
                    date_to=None,
                    room_slug=[],
                    db=db,
                    current_user=outsider,
                )
            self.assertEqual(raised.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()
