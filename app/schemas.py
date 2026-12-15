import re
from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field, model_validator


class MediaFileResponse(BaseModel):
    id: str
    src: str
    type: str
    file_name: str
    full_src: str | None = None
    capture_date: date
    uploaded_by_user_id: str | None = None
    conversion_status: str | None = None
    conversion_error: str | None = None
    # Flexible payload data. Optional so older clients and fixtures are unaffected.
    capture_id: str | None = None
    payload: dict | None = None  # {id, kind, model, ...}: which payload produced the file
    file_size: int | None = None
    content_type: str | None = None


class FileAssetDetailsResponse(BaseModel):
    id: str
    room_id: str
    room_name: str
    room_slug: str
    project_id: str
    project_name: str
    project_slug: str
    media_type: str
    display_name: str
    original_name: str
    capture_date: date
    content_type: str | None = None
    file_size: int | None = None
    sha256_hash: str | None = None
    created_at: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)
    can_delete: bool = False
    # Flexible payload data: which payload produced the file, and the robot stop
    # (capture record) it belongs to: {id, waypoint_name, waypoint_key,
    # captured_at, mission_id, step_index, measurement_count}.
    payload: dict | None = None
    capture: dict | None = None


class QualityExportEstimateResponse(BaseModel):
    asset_count: int
    row_count: int
    filename: str


class MissionSummaryEstimateResponse(BaseModel):
    mission_count: int
    waypoint_count: int
    filename: str


class MyUploadItemResponse(BaseModel):
    """File asset uploaded by the current user (see metadata_json.uploaded_by_user_id)."""

    id: str
    room_slug: str
    room_name: str
    media_type: str
    file_name: str
    capture_date: date
    created_at: datetime
    src: str
    full_src: str | None = None
    conversion_status: str | None = None


class RoomMediaGroup(BaseModel):
    images: list[MediaFileResponse] = Field(default_factory=list)
    videos: list[MediaFileResponse] = Field(default_factory=list)
    pointclouds: list[MediaFileResponse] = Field(default_factory=list)
    pdfs: list[MediaFileResponse] = Field(default_factory=list)
    # Groups beyond the original four, keyed by group ("audio", "measurements",
    # "other" = Download only, ...). Only non-empty groups appear. See
    # app/services/shapes.py and GET /api/shapes.
    extra: dict[str, list[MediaFileResponse]] = Field(default_factory=dict)
    # Measurement rows taken at robot stops in this room (and date).
    measurement_count: int = 0


class ExplorerByDateResponse(BaseModel):
    date: str
    rooms: dict[str, RoomMediaGroup]


class ExplorerByRoomResponse(BaseModel):
    room: str
    room_name: str
    dates: dict[str, RoomMediaGroup]


class DateMediaCounts(BaseModel):
    images: int
    videos: int
    pointclouds: int
    pdfs: int
    extra: dict[str, int] = Field(default_factory=dict)


class ExplorerDatesSummaryResponse(BaseModel):
    dates: dict[str, DateMediaCounts]


class ProjectResponse(BaseModel):
    id: str
    name: str
    slug: str
    description: str | None = None
    location: str | None = None
    status: str = "active"
    owner_id: str | None = None
    floorplan_url: str | None = None
    created_at: datetime
    updated_at: datetime


class RobotMapResponse(BaseModel):
    image_url: str
    width: int
    height: int
    resolution: float
    origin_x: float
    origin_y: float
    origin_yaw: float
    frame: str = "map"
    yaml_object_name: str | None = None
    image_object_name: str | None = None
    # Versioning: waypoints placed on another version are retired. None for maps from before versions.
    map_version: int | None = None
    map_name: str | None = None
    uploaded_at: str | None = None
    # The map the project can switch back to, if any.
    previous_map_name: str | None = None
    previous_map_version: int | None = None
    previous_uploaded_at: str | None = None


class ProjectCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    description: str | None = None
    location: str | None = None


class ProjectUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = None
    location: str | None = None
    status: str | None = None


class ProjectMemberResponse(BaseModel):
    user_id: str
    username: str
    email: str | None
    role: str
    joined_at: datetime


class ProjectMemberAddRequest(BaseModel):
    user_id: str
    role: str = Field(default="viewer", pattern=r"^(owner|editor|viewer)$")


class ProjectMemberUpdateRequest(BaseModel):
    role: str = Field(pattern=r"^(owner|editor|viewer)$")


class AdminUserResponse(BaseModel):
    id: str
    username: str
    email: str | None
    is_admin: bool
    is_active: bool
    is_robot: bool = False
    created_at: datetime


class AdminUserUpdateRequest(BaseModel):
    is_admin: bool | None = None
    is_active: bool | None = None
    email: str | None = None


class RobotAccountCreateRequest(BaseModel):
    """Create a service account for an autonomous agent (e.g. the Go2W).

    Robots have no email, so the account is created pre-verified and password
    is the only credential. Project access is granted separately by adding the
    account as an owner/editor member of a project.
    """

    username: str = Field(min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$")
    password: str = Field(min_length=8, max_length=128)


class RobotPairingTokenCreateRequest(BaseModel):
    robot_id: str = Field(min_length=1, max_length=64)
    robot_password: str = Field(min_length=8, max_length=128)
    default_project_slug: str | None = Field(default=None, min_length=1, max_length=100)
    note: str | None = Field(default=None, max_length=255)
    expires_in_hours: int = Field(default=24, ge=1, le=168)


class RobotPairingTokenClaimRequest(BaseModel):
    token: str = Field(min_length=8, max_length=255)
    hostname: str | None = Field(default=None, max_length=255)


class RobotPairingTokenResponse(BaseModel):
    id: str
    robot_id: str
    token: str
    default_project_slug: str | None = None
    note: str | None = None
    expires_at: datetime | None = None
    claimed_at: datetime | None = None
    claimed_hostname: str | None = None
    revoked_at: datetime | None = None
    created_at: datetime


class RobotPairingClaimResponse(BaseModel):
    robot_id: str
    base_url: str
    username: str
    password: str
    default_project_slug: str | None = None
    default_room_slug: str | None = None
    poll_interval_seconds: float = 5.0
    heartbeat_interval_seconds: float = 30.0
    pose_topic: str = "/amcl_pose"
    ros2_bin: str = "ros2"
    navigation_timeout: float = 120.0
    capture_timeout: float = 90.0
    quality_gate_mode: str = "observe"
    quality_gate_max_attempts: int = 3
    upload_timeout: float = 600.0
    continue_on_failure: bool = True
    device: str = "/dev/video0"
    resolution: str = "2880x1440"
    input_format: str = "mjpeg"
    ffmpeg_bin: str = "ffmpeg"
    capture_backend: str = "insta360_sdk"
    sdk_capture_cmd: str | None = "/home/unitree/SiteScope/robot/sitescope_capture_still --output {output_path}"


class RobotPayloadStatus(BaseModel):
    """One capture payload as the robot last found it (robot/payloads.py)."""
    id: str = Field(min_length=1, max_length=32)
    output: str = Field(min_length=1, max_length=32)
    detected: bool
    name: str | None = Field(default=None, max_length=120)
    detail: str | None = Field(default=None, max_length=300)
    checked_at_utc: datetime | None = None


class RobotHeartbeatRequest(BaseModel):
    robot_id: str
    status: str = Field(min_length=1, max_length=32)
    current_mission_id: str | None = None
    hostname: str | None = None
    connection: str | None = Field(
        default=None,
        pattern=r"^(disconnected|connecting|connected|disconnecting)$",
    )
    reported_at_utc: datetime | None = None
    # Left out until the robot's first payload check has finished; the last report is kept.
    payloads: list[RobotPayloadStatus] | None = Field(default=None, max_length=16)
    # Flexible payload data: every installed driver's manifest with connected/detail
    # (robot/payload_drivers/). Checked leniently by app/services/payload_catalog.py, so a
    # broken manifest never costs the robot its heartbeat. Same keep-the-last-report rule.
    payload_drivers: list[Any] | None = Field(default=None, max_length=32)
    # The agent can find, try and save payload devices for the "Add payload" form.
    payload_setup: bool | None = None


class RobotCaptureCapability(BaseModel):
    output: str
    label: str
    available: bool
    # False when the robot doesn't report payloads (older agent): available by default.
    reported: bool
    payload_name: str | None = None
    reason: str | None = None
    # Flexible payload data (Phase 2): which payload produces the output, and its shape.
    payload_id: str | None = None
    payload_kind: str | None = None
    shape: str | None = None
    has_viewer: bool = True
    download_only_note: str | None = None


class RobotPayloadSetting(BaseModel):
    key: str
    label: str
    type: str
    help: str | None = None
    unit: str | None = None
    question: str | None = None
    options: list[dict[str, str]] | None = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    max_length: int | None = None
    outputs: list[str] = Field(default_factory=list)
    default: Any = None
    has_default: bool = False


class RobotPayloadOutput(BaseModel):
    id: str
    shape: str
    label: str
    has_viewer: bool
    declared_shape: str | None = None


class RobotPayloadEntry(BaseModel):
    """One payload in a robot's catalogue (app/services/payload_catalog.py)."""

    id: str
    kind: str
    name: str
    connected: bool
    detail: str | None = None
    reported: bool
    status: str  # available | download_only | unavailable
    available: bool
    reason: str | None = None
    download_only_note: str | None = None
    outputs: list[RobotPayloadOutput]
    settings: list[RobotPayloadSetting]
    required_settings: list[str] = Field(default_factory=list)
    # Where the payload points relative to the 360 camera (yaw_deg, pitch_deg, hfov_deg, vfov_deg).
    mount: dict[str, float] | None = None
    # When SiteScope first saw this payload on the robot; is_new for a week after (not for what
    # the robot had at its first report).
    first_seen_at: str | None = None
    is_new: bool = False
    # Added with the "Add payload" form (not in the robot's own settings file).
    added_from_website: bool = False


class RobotPresenceResponse(BaseModel):
    robot_id: str
    status: str
    current_mission_id: str | None = None
    hostname: str | None = None
    connection: str | None = None
    last_seen_at: datetime


class RobotTelemetryPoint(BaseModel):
    x: float
    y: float
    z: float = 0.0
    yaw: float | None = None


class RobotTelemetryVelocity(BaseModel):
    linear_x: float = 0.0
    linear_y: float = 0.0
    angular_z: float = 0.0
    source_topic: str | None = None


class RobotTelemetryRequest(BaseModel):
    reported_at_utc: datetime | None = None
    mission_id: str | None = None
    frame: str = Field(default="map", min_length=1, max_length=64)
    pose: RobotTelemetryPoint
    velocity: RobotTelemetryVelocity | None = None
    goal: RobotTelemetryPoint | None = None
    global_path: list[RobotTelemetryPoint] = Field(default_factory=list)
    local_path: list[RobotTelemetryPoint] = Field(default_factory=list)
    active_waypoint: dict[str, Any] | None = None
    status: str | None = Field(default=None, max_length=32)
    source: str | None = Field(default=None, max_length=64)


class RobotTelemetryResponse(RobotTelemetryRequest):
    robot_id: str
    received_at_utc: datetime


class RobotMapPreviewPose(BaseModel):
    x: float
    y: float
    yaw: float | None = None


class RobotMapPreviewImage(BaseModel):
    """The occupancy grid SLAM has built so far, as a PNG. `seq` changes with every new grid."""
    seq: int = Field(ge=0)
    width: int = Field(ge=1, le=8192)
    height: int = Field(ge=1, le=8192)
    resolution: float = Field(gt=0)
    origin_x: float
    origin_y: float
    mapped_area_m2: float | None = Field(default=None, ge=0)
    png_base64: str = Field(min_length=1, max_length=8_000_000)


class RobotMapPreviewRequest(BaseModel):
    # One id per mapping run; a new id starts a new trail and home marker.
    session_id: str = Field(min_length=1, max_length=64)
    pose: RobotMapPreviewPose | None = None
    map: RobotMapPreviewImage | None = None


class RobotMapPreviewAck(BaseModel):
    # The map image the backend holds, so the laptop resends it after a backend restart.
    map_seq: int | None = None


class RobotMapPreviewMap(BaseModel):
    seq: int
    width: int
    height: int
    resolution: float
    origin_x: float
    origin_y: float
    mapped_area_m2: float | None = None
    # A data URL, left out when the caller already has this seq.
    image: str | None = None


class RobotMapPreviewResponse(BaseModel):
    session_id: str
    started_at_utc: datetime
    updated_at_utc: datetime
    map_updated_at_utc: datetime | None = None
    home: RobotMapPreviewPose | None = None
    pose: RobotMapPreviewPose | None = None
    trail: list[RobotMapPreviewPose] = Field(default_factory=list)
    distance_m: float = 0.0
    map: RobotMapPreviewMap | None = None


class RobotSummaryResponse(BaseModel):
    robot_id: str
    username: str
    status: str | None = None
    current_mission_id: str | None = None
    hostname: str | None = None
    connection: str | None = None
    last_seen_at: datetime | None = None
    capture_capabilities: list[RobotCaptureCapability] = Field(default_factory=list)
    # The payload catalogue the order forms are built from (Phase 2).
    payloads: list[RobotPayloadEntry] = Field(default_factory=list)


class RobotCapturePointCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    room_slug: str | None = Field(default=None, max_length=100)
    map_x: float
    map_y: float
    yaw: float = 0.0
    floorplan_x: float | None = None
    floorplan_y: float | None = None
    source: str = Field(default="manual", min_length=1, max_length=32)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RobotCapturePointUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    room_slug: str | None = Field(default=None, max_length=100)
    map_x: float | None = None
    map_y: float | None = None
    yaw: float | None = None
    floorplan_x: float | None = None
    floorplan_y: float | None = None
    source: str | None = Field(default=None, min_length=1, max_length=32)
    metadata: dict[str, Any] | None = None


class RobotCapturePointResponse(BaseModel):
    id: str
    project_id: str
    name: str
    room_slug: str | None = None
    map_x: float
    map_y: float
    yaw: float
    floorplan_x: float | None = None
    floorplan_y: float | None = None
    source: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    # Placed on a different robot map than the project's current one: unsafe to visit.
    retired: bool = False
    map_version: int | None = None
    created_at: datetime
    updated_at: datetime


class RobotMissionCreateRequest(BaseModel):
    robot_id: str = Field(min_length=1, max_length=64)
    project_slug: str = Field(min_length=1, max_length=100)
    waypoints: list[Any] = Field(default_factory=list)
    capture_point_ids: list[str] = Field(default_factory=list)
    room_slug_map: dict[str, str] = Field(default_factory=dict)
    capture_mode: str = Field(default="panorama", min_length=1, max_length=32)
    capture_date: date
    retry_policy: dict[str, Any] = Field(default_factory=dict)
    robot_meta: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def require_waypoints_or_capture_points(self) -> "RobotMissionCreateRequest":
        if not self.waypoints and not self.capture_point_ids:
            raise ValueError("Provide at least one waypoint or capture point")
        return self


class RobotMissionScheduleCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    robot_id: str = Field(min_length=1, max_length=64)
    project_slug: str = Field(min_length=1, max_length=100)
    capture_point_ids: list[str] = Field(min_length=1)
    local_time: str = Field(pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    timezone: str = Field(default="UTC", min_length=1, max_length=64)
    weekdays: list[int] = Field(default_factory=lambda: list(range(7)), min_length=1)
    enabled: bool = True
    capture_mode: str = Field(default="panorama", min_length=1, max_length=32)
    retry_policy: dict[str, Any] = Field(default_factory=dict)
    robot_meta: dict[str, Any] = Field(default_factory=dict)
    busy_policy: str = Field(default="skip", pattern=r"^(skip|queue)$")
    auto_connect: bool = True
    max_lateness_minutes: int = Field(default=30, ge=0, le=1440)

    @model_validator(mode="after")
    def validate_weekdays(self) -> "RobotMissionScheduleCreateRequest":
        if any(day < 0 or day > 6 for day in self.weekdays):
            raise ValueError("Weekdays must use Monday=0 through Sunday=6")
        if len(set(self.weekdays)) != len(self.weekdays):
            raise ValueError("Weekdays must not contain duplicates")
        if len(set(self.capture_point_ids)) != len(self.capture_point_ids):
            raise ValueError("Capture points must not contain duplicates")
        return self


class RobotMissionScheduleUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    robot_id: str | None = Field(default=None, min_length=1, max_length=64)
    project_slug: str | None = Field(default=None, min_length=1, max_length=100)
    capture_point_ids: list[str] | None = Field(default=None, min_length=1)
    local_time: str | None = Field(default=None, pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    timezone: str | None = Field(default=None, min_length=1, max_length=64)
    weekdays: list[int] | None = Field(default=None, min_length=1)
    enabled: bool | None = None
    capture_mode: str | None = Field(default=None, min_length=1, max_length=32)
    retry_policy: dict[str, Any] | None = None
    robot_meta: dict[str, Any] | None = None
    busy_policy: str | None = Field(default=None, pattern=r"^(skip|queue)$")
    auto_connect: bool | None = None
    max_lateness_minutes: int | None = Field(default=None, ge=0, le=1440)

    @model_validator(mode="after")
    def validate_lists(self) -> "RobotMissionScheduleUpdateRequest":
        if self.weekdays is not None:
            if any(day < 0 or day > 6 for day in self.weekdays):
                raise ValueError("Weekdays must use Monday=0 through Sunday=6")
            if len(set(self.weekdays)) != len(self.weekdays):
                raise ValueError("Weekdays must not contain duplicates")
        if self.capture_point_ids is not None:
            if len(set(self.capture_point_ids)) != len(self.capture_point_ids):
                raise ValueError("Capture points must not contain duplicates")
        return self


class RobotMissionScheduleResponse(BaseModel):
    id: str
    name: str
    robot_id: str
    project_id: str
    project_slug: str
    capture_point_ids: list[str] = Field(default_factory=list)
    local_time: str
    timezone: str
    weekdays: list[int] = Field(default_factory=list)
    enabled: bool
    capture_mode: str
    retry_policy: dict[str, Any] = Field(default_factory=dict)
    robot_meta: dict[str, Any] = Field(default_factory=dict)
    busy_policy: str
    auto_connect: bool
    max_lateness_minutes: int
    next_run_at: datetime | None = None
    last_run_at: datetime | None = None
    last_outcome: str | None = None
    last_error: str | None = None
    created_at: datetime
    updated_at: datetime


class RobotMissionStepResponse(BaseModel):
    id: str
    sequence_index: int
    waypoint_name: str
    room_slug: str | None = None
    status: str
    error_message: str | None = None
    navigation_goal_id: str | None = None
    navigation_result: str | None = None
    uploaded_file_id: str | None = None
    # The stop's capture record (flexible payload data): every file and number taken there.
    capture_id: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


class RobotMissionResponse(BaseModel):
    id: str
    robot_id: str
    project_id: str
    project_slug: str
    status: str
    capture_mode: str
    capture_date: date
    waypoints: list[Any] = Field(default_factory=list)
    room_slug_map: dict[str, str] = Field(default_factory=dict)
    retry_policy: dict[str, Any] = Field(default_factory=dict)
    robot_meta: dict[str, Any] = Field(default_factory=dict)
    schedule_id: str | None = None
    scheduled_for: datetime | None = None
    created_at: datetime
    dispatched_at: datetime | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
    cancelled_at: datetime | None = None
    cancel_requested_at: datetime | None = None
    cancel_acknowledged_at: datetime | None = None
    cancel_error: str | None = None
    steps: list[RobotMissionStepResponse] = Field(default_factory=list)
    result: dict[str, Any] | None = None


class RobotMissionControlResponse(BaseModel):
    mission_id: str
    status: str
    cancel_requested: bool
    stop_requested: bool
    abort_requested: bool = False
    cancel_requested_at: datetime | None = None


class RobotMissionStatusUpdateRequest(BaseModel):
    status: str = Field(min_length=1, max_length=32)
    robot_id: str | None = None
    started_at_utc: datetime | None = None
    completed_at_utc: datetime | None = None
    result: dict[str, Any] | None = None


MAP_NAME_PATTERN = r"^[a-z0-9_]{1,64}$"


class RobotCommandCreateRequest(BaseModel):
    robot_id: str = Field(min_length=1, max_length=64)
    kind: str = Field(pattern=r"^(connect|disconnect|map_start|map_save|map_cancel|map_rollback)$")
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_params(self) -> "RobotCommandCreateRequest":
        if self.kind == "map_save":
            name = str(self.params.get("map_name") or "")
            if not re.fullmatch(MAP_NAME_PATTERN, name):
                raise ValueError("map_name must use only lowercase letters, numbers and underscores")
        if self.kind in ("map_save", "map_rollback") and not self.params.get("project_id"):
            raise ValueError("project_id is required for map_save and map_rollback")
        return self


class RobotCommandStatusUpdateRequest(BaseModel):
    status: str = Field(min_length=1, max_length=32)
    connection: str | None = Field(default=None, max_length=32)
    detail: str | None = None
    progress_events: list[dict[str, Any]] | None = None
    completed_at_utc: datetime | None = None
    # What a payload_* command found or did (see api/payload_setup.py); ignored for other kinds.
    result: dict[str, Any] | None = None


class PayloadSetupAccess(BaseModel):
    """Can this person use the "Add payload" form for this robot right now?"""

    allowed: bool
    ready: bool
    reason: str | None = None


class PayloadSetupRequest(BaseModel):
    project_id: str = Field(min_length=1, max_length=36)
    action: str = Field(pattern=r"^(scan|listen|test|save|remove)$")
    params: dict[str, Any] = Field(default_factory=dict)


class PayloadSetupResponse(BaseModel):
    id: str
    action: str
    status: str
    detail: str | None = None
    result: dict[str, Any] | None = None


class PayloadSchedulesResponse(BaseModel):
    """Schedules that order one payload. Names only for projects the person can see."""

    names: list[str]
    hidden: int = 0


class RobotCommandResponse(BaseModel):
    id: str
    robot_id: str
    kind: str
    params: dict[str, Any] = Field(default_factory=dict)
    status: str
    connection: str | None = None
    detail: str | None = None
    progress_events: list[dict[str, Any]] = Field(default_factory=list)
    created_at: datetime
    dispatched_at: datetime | None = None
    completed_at: datetime | None = None


class RobotAssistantMessageRequest(BaseModel):
    project_slug: str = Field(min_length=1, max_length=100)
    robot_id: str = Field(min_length=1, max_length=64)
    message: str = Field(default="", max_length=1000)
    # Conversation state returned by the previous reply, sent back unchanged.
    state: dict[str, Any] | None = None
    timezone: str = Field(default="UTC", min_length=1, max_length=64)
    robot_connected: bool = False
    voice: bool = False
    event: str | None = Field(
        default=None, pattern=r"^(robot_connected|robot_disconnected|robot_connect_failed|mission_finished)$"
    )
    mission_id: str | None = Field(default=None, max_length=36)
    # Recent turns, oldest first, so conversational replies can follow the chat.
    history: list[dict[str, str]] = Field(default_factory=list, max_length=20)
    # The app page the person is on (robot_assistant.PAGE_LABELS), so "open X" knows where they are.
    page: str | None = Field(
        default=None, pattern=r"^(home|files|robots|compare|room_explorer|profile|admin|other)$"
    )
    # What that page shows, so "open the first image" knows which: the Room explorer's room (its
    # slug) or the Files page's day.
    view_room: str | None = Field(default=None, max_length=100)
    view_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")


class RobotAssistantMessageResponse(BaseModel):
    reply: str
    state: dict[str, Any] | None = None
    action: dict[str, Any] | None = None
    draft: dict[str, Any] | None = None


class RobotAssistantSpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class RoomResponse(BaseModel):
    id: str
    name: str
    slug: str
    project_id: str
    floor_plan_coordinates: dict | None = None
    sort_order: int = 0


class RoomCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    sort_order: int = 0


class RoomUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=255)
    slug: str | None = Field(default=None, min_length=1, max_length=100, pattern=r"^[a-z0-9-]+$")
    floor_plan_coordinates: dict | None = None
    sort_order: int | None = None


class AnalyzeImageRequest(BaseModel):
    image_url: str
    file_id: str | None = None


class AnalyzeImageResponse(BaseModel):
    description: str
    cached: bool


class UploadResponse(BaseModel):
    id: str
    room: str
    media_type: str
    file_name: str
    capture_date: date
    # Robot uploads (flexible payload data). media_type above is how the file was
    # stored; requested_media_type is set when that differs from what was sent
    # (an unknown type is stored as "other"). notes explain a dropped capture link
    # or skipped measurements; the file itself is always kept.
    capture_id: str | None = None
    requested_media_type: str | None = None
    notes: list[str] = Field(default_factory=list)


class BulkFileIdsRequest(BaseModel):
    ids: list[str]


class BulkActionResponse(BaseModel):
    """Result of a bulk operation across many file_assets.

    Numbers are: how many succeeded, how many were skipped because the user
    isn't allowed / the row was gone / it wasn't downloadable.
    """

    affected: int
    skipped: int


class PrecheckHashRequest(BaseModel):
    sha256_hash: str


class ProjectActivityEntry(BaseModel):
    """One row of the project activity feed."""

    id: str
    project_id: str
    user_id: str | None = None
    username: str
    action: str
    target_type: str | None = None
    target_id: str | None = None
    metadata: dict | None = None
    created_at: datetime


class PrecheckHashResponse(BaseModel):
    """Informational duplicate check; never raises 409, so the frontend can
    surface the existing-file info inline instead of waiting for the upload."""

    duplicate: bool
    room_name: str | None = None
    capture_date: date | None = None
    display_name: str | None = None


class ReportCreateRequest(BaseModel):
    file_id: str
    ai_description: str | None = None
    manual_observations: str | None = None
    flags: list[str] = Field(default_factory=list)
    screenshots: list[str] = Field(default_factory=list)


class ReportResponse(BaseModel):
    id: str
    file_id: str
    label: str | None = None
    ai_description: str | None = None
    manual_observations: str | None = None
    flags: list[str] = Field(default_factory=list)
    screenshots: list[str] = Field(default_factory=list)
    created_by: str | None = None
    pdf_url: str | None = None
    created_at: datetime


class ComparisonDraftResponse(BaseModel):
    id: str
    file_id: str
    """Human-readable name, e.g. left display name vs right display name."""
    label: str | None = None
    manual_observations: str | None = None
    flags: list[str] = Field(default_factory=list)
    pdf_url: str | None = None
    created_at: datetime


class ComparisonDraftDetailResponse(ComparisonDraftResponse):
    state_json: dict[str, Any] | None = None


class ComparisonDraftCreateRequest(BaseModel):
    file_id: str
    manual_observations: str | None = None
    flags: list[str] = Field(default_factory=list)
    state: dict[str, Any]


class ComparisonDraftUpdateRequest(BaseModel):
    file_id: str | None = None
    manual_observations: str | None = None
    flags: list[str] | None = None
    state: dict[str, Any] | None = None


class ViewerDraftResponse(BaseModel):
    id: str
    file_id: str
    viewer_kind: str
    label: str | None = None
    manual_observations: str | None = None
    flags: list[str] = Field(default_factory=list)
    created_at: datetime


class ViewerDraftDetailResponse(ViewerDraftResponse):
    state_json: dict[str, Any] | None = None


class ViewerDraftCreateRequest(BaseModel):
    file_id: str
    viewer_kind: str = Field(min_length=1, max_length=32)
    manual_observations: str | None = None
    flags: list[str] = Field(default_factory=list)
    state: dict[str, Any]


class ViewerDraftUpdateRequest(BaseModel):
    file_id: str | None = None
    viewer_kind: str | None = Field(default=None, max_length=32)
    manual_observations: str | None = None
    flags: list[str] | None = None
    state: dict[str, Any] | None = None


class AnnotationCreateRequest(BaseModel):
    file_id: str
    annotation_type: str
    data: dict[str, Any]
    # Optional category; drives the pin color in the UI. Free-form here so
    # the project can extend the taxonomy without a backend change.
    flag: str | None = None
    # Optional "see also" link to another annotation on the SAME file_id.
    linked_annotation_id: str | None = None


class AnnotationUpdateRequest(BaseModel):
    annotation_type: str | None = None
    data: dict[str, Any] | None = None
    flag: str | None = None
    linked_annotation_id: str | None = None
    # Sentinels that let the client clear a field explicitly. None on these
    # is "no change"; True/False on _set toggles set-to-null vs leave alone.
    clear_link: bool = False


class AnnotationResponse(BaseModel):
    id: str
    file_id: str
    annotation_type: str
    data: dict[str, Any]
    flag: str | None = None
    linked_annotation_id: str | None = None
    attachment_url: str | None = None
    created_at: datetime


class UserRegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9._-]+$")
    password: str = Field(min_length=6, max_length=128)
    email: str = Field(max_length=255)


class UserLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class UserPublic(BaseModel):
    id: str
    username: str
    email: str | None
    is_admin: bool
    email_verified: bool = False

    model_config = {"from_attributes": True}


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserPublic


class PasswordResetRequestSchema(BaseModel):
    email: str


class PasswordResetConfirmSchema(BaseModel):
    token: str
    new_password: str = Field(min_length=8, max_length=128)


# ---------------------------------------------------------------------------
# Flexible payload data: capture records and measurements (PAYLOAD_DATA_PLAN.md)
# ---------------------------------------------------------------------------


class CaptureCreateRequest(BaseModel):
    """Sent by the robot when it arrives at a stop (POST /api/robot/captures)."""

    project_slug: str = Field(min_length=1, max_length=100)
    room_slug: str | None = Field(default=None, max_length=100)
    waypoint_name: str | None = Field(default=None, max_length=500)
    capture_point_id: str | None = Field(default=None, max_length=36)
    mission_id: str | None = Field(default=None, max_length=36)
    step_index: int | None = None
    captured_at: str | float | None = None
    pose: dict | None = None
    map_version: str | None = Field(default=None, max_length=200)
    payloads: list[dict] | None = None
    metadata: dict | None = None


class MeasurementBatchRequest(BaseModel):
    # Each item: {name, value, unit?, payload?, captured_at?, x?, y?, file_id?, metadata?}.
    # Validation is lenient on purpose: bad rows are skipped and reported, not fatal.
    measurements: list[dict] = Field(default_factory=list)
    file_id: str | None = Field(default=None, max_length=36)
    payload: dict | None = None


class MeasurementResponse(BaseModel):
    id: str
    capture_id: str | None = None
    waypoint_key: str | None = None
    waypoint_name: str | None = None
    name: str
    value: float
    unit: str | None = None
    payload_id: str | None = None
    payload_kind: str | None = None
    captured_at: datetime
    image_x: float | None = None
    image_y: float | None = None
    file_id: str | None = None


class MeasurementBatchResponse(BaseModel):
    stored: int
    skipped: list[str] = Field(default_factory=list)
    measurements: list[MeasurementResponse] = Field(default_factory=list)


class CaptureResponse(BaseModel):
    id: str
    project_id: str
    project_slug: str | None = None
    room_id: str | None = None
    room_name: str | None = None
    room_slug: str | None = None
    waypoint_key: str | None = None
    waypoint_name: str | None = None
    capture_point_id: str | None = None
    mission_id: str | None = None
    step_index: int | None = None
    robot_username: str | None = None
    source: str
    captured_at: datetime
    capture_date: date
    pose: dict | None = None
    map_version: str | None = None
    payloads: list[dict] = Field(default_factory=list)
    files: list[MediaFileResponse] = Field(default_factory=list)
    measurements: list[MeasurementResponse] = Field(default_factory=list)


class MeasurementNameSummary(BaseModel):
    name: str
    unit: str | None = None
    count: int
    last_value: float | None = None
    last_at: datetime | None = None


class WaypointMeasurementsSummary(BaseModel):
    waypoint_key: str
    waypoint_name: str | None = None
    room_name: str | None = None
    last_at: datetime | None = None
    names: list[MeasurementNameSummary] = Field(default_factory=list)


class MeasurementThresholdResponse(BaseModel):
    name: str
    min_value: float | None = None
    max_value: float | None = None


class MeasurementPoint(BaseModel):
    id: str
    captured_at: datetime
    value: float
    unit: str | None = None
    capture_id: str | None = None
    file_id: str | None = None
    payload_id: str | None = None
    mission_id: str | None = None


class MeasurementSeriesResponse(BaseModel):
    waypoint_key: str
    waypoint_name: str | None = None
    name: str | None = None
    names: list[MeasurementNameSummary] = Field(default_factory=list)
    points: list[MeasurementPoint] = Field(default_factory=list)
    threshold: MeasurementThresholdResponse | None = None
    can_edit_threshold: bool = False


class MeasurementThresholdRequest(BaseModel):
    min_value: float | None = None
    max_value: float | None = None


class WaypointVisit(BaseModel):
    """One visit (capture record) to a waypoint, for its history page."""

    capture_id: str
    waypoint_name: str | None = None
    captured_at: datetime
    capture_date: date
    mission_id: str | None = None
    step_index: int | None = None
    room_name: str | None = None
    robot_username: str | None = None
    file_count: int = 0
    measurement_count: int = 0
    thumbnail: str | None = None
    payload_names: list[str] = Field(default_factory=list)
