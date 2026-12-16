from functools import lru_cache

from pydantic import computed_field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")

    app_name: str = "A6 Stern API"
    app_env: str = "development"
    debug: bool = True
    host: str = "0.0.0.0"
    port: int = 3001

    database_url: str | None = None
    db_host: str = "localhost"
    db_port: int = 5432
    db_name: str = "a6_stern"
    db_user: str = "postgres"
    db_password: str = ""

    minio_endpoint: str = "127.0.0.1"
    minio_api_port: int = 9000
    minio_console_port: int = 9001
    minio_access_key: str = ""
    minio_secret_key: str = ""
    minio_use_ssl: bool = False
    minio_bucket_images: str = "construction-images"
    minio_bucket_thumbnails: str = "construction-thumbnails"
    minio_bucket_pointclouds: str = "construction-pointclouds"
    minio_bucket_pdfs: str = "construction-pdfs"
    minio_bucket_reports: str = "construction-reports"
    minio_bucket_floorplans: str = "construction-floorplans"
    minio_bucket_annotation_attachments: str = "construction-annotation-attachments"
    minio_bucket_feedback: str = "construction-feedback"
    # Public-facing MinIO URL (e.g. https://minio.sitescope.smart-crg.com).
    # Required when the app is accessed over the internet (Cloudflare Tunnel, reverse proxy, etc.).
    # All presigned GET and PUT URLs will use this base instead of the internal minio_server address.
    # Without this, browsers block image/file requests because the internal IP is unreachable.
    minio_public_url: str = ""
    # Kept for backward compatibility, minio_public_url takes priority when both are set.
    minio_public_upload_base_url: str = ""

    vision_api_key: str = ""
    vision_api_url: str = "http://192.168.50.103:11434/v1/chat/completions"
    vision_model: str = "qwen3-vl:8b"

    # PPE safety check on panoramas (services/safety_check.py): Ollama's native chat endpoint,
    # which takes a JSON schema as "format". Tested with qwen3-vl:8b and gemma4:26b (see the
    # comparison notes: gemma is faster but less willing to answer "no").
    safety_check_url: str = "http://192.168.50.103:11434/api/chat"
    safety_check_model: str = "gemma4:26b"
    # Order of the model's box numbers: "xyxy" ([x1, y1, x2, y2], Qwen-VL), "yxyx" ([y1, x1, y2, x2],
    # Gemma / Gemini), or "auto" (yxyx for gemma/gemini model names, otherwise xyxy).
    safety_check_box_order: str = "auto"
    safety_check_timeout_seconds: float = 120.0
    # Which pipeline runs a check: "detector" (services/safety_detect.py: person detector + body
    # keypoints from the vision worker, the model above only judges one person crop at a time) or
    # "vlm" (services/safety_check.py: the model above finds and judges everyone itself).
    safety_check_pipeline: str = "detector"
    # Vision worker (vision_worker/app.py): person detector and body keypoints, next to Ollama.
    vision_worker_url: str = "http://127.0.0.1:8090"
    # Model that judges hard hat / vest on one person crop in the detector pipeline (empty =
    # safety_check_model). qwen3.8:27b: 3/3 violations, 0 false flags on the 41-worker hand count;
    # gemma4:26b called blue hard hats "turban" / "cap" (2 false flags).
    safety_judge_model: str = "qwen3.8:27b"
    # Run the safety check automatically on every newly uploaded 360° panorama (e.g. from the robot).
    # Off still checks the panoramas of robot trips and schedules that have their own safety switch
    # on (robot_meta.safety_check, api/safety.py start_check_for_upload).
    safety_check_auto: bool = False
    # Second opinion ("master", services/safety_master.py): a cloud model re-judges the people the
    # local judge flagged or was unsure about, plus a random share of the ones it passed. It can
    # confirm a flag, add one, or hand a disagreement to a person; it never clears a flag on its own.
    # Off by default: when on, person crops (faces visible) leave the network to the gateway below.
    # Gemini 3.8 Flash: 3/3 violations, 0 false flags on the 41-worker hand count (2026-11-24).
    safety_master_enabled: bool = False
    safety_master_model: str = "@vertexai/gemini-3.8-flash"
    # OpenAI-style chat endpoint; default: NYU's Portkey AI gateway (needs the NYU network or VPN).
    safety_master_url: str = "https://ai-gateway.apps.cloud.rt.nyu.edu/v1/chat/completions"
    # Gateway key. Set it in the environment or backend/.env, never in code or a commit.
    portkey_api_key: str = ""
    # Share (0-1) of people the local judge called compliant that the master checks anyway:
    # the only way to catch the local judge's misses.
    safety_master_spot_check: float = 0.1
    safety_master_timeout_seconds: float = 60.0
    # Answer limit. Gemini spends tokens on hidden reasoning before the JSON, so keep it high.
    safety_master_max_tokens: int = 3000

    # Robot assistant: Ollama's native chat endpoint, which takes a JSON schema as "format".
    assistant_api_url: str = "http://192.168.50.103:11434/api/chat"
    assistant_model: str = "gemma4:e4b"
    # Prototype: a larger language model runs the conversation through code-checked tools
    # (services/assistant_agent.py): "off" (rule-based), "schedules" (creating a schedule) or "all".
    assistant_agent: str = "off"
    assistant_agent_model: str = "gemma4:26b"
    # Spoken replies: Kokoro's OpenAI-style speech endpoint on the same machine. Empty uses the
    # browser's own voice.
    assistant_tts_url: str = "http://192.168.50.103:8880/v1/audio/speech"
    assistant_tts_voice: str = "af_heart"

    @field_validator("vision_api_key", "portkey_api_key", mode="before")
    @classmethod
    def strip_vision_api_key(cls, v: object) -> object:
        if isinstance(v, str):
            return v.strip()
        return v

    frontend_url: str = "http://localhost:5173"
    cors_extra_origins: str = ""
    presigned_url_expiry_seconds: int = 604800
    max_upload_size_bytes: int = 5368709120  # 5 GB, large enough for LAZ point clouds
    #: After Potree conversion succeeds, delete the uploaded LAZ/LAS from MinIO (viewer uses _potree/ only).
    #: Set DELETE_ORIGINAL_POINTCLOUD_AFTER_CONVERSION=false to keep originals for re-convert / archive.
    delete_original_pointcloud_after_conversion: bool = True
    thumbnail_width: int = 400
    thumbnail_height: int = 300
    thumbnail_quality: int = 82

    jwt_secret: str = ""  # override with JWT_SECRET in production
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 10080

    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    smtp_from_email: str = "noreply@example.com"
    smtp_from_name: str = "A6 Stern"
    smtp_use_tls: bool = True

    @computed_field  # type: ignore[prop-decorator]
    @property
    def sqlalchemy_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return (
            f"postgresql+psycopg2://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def minio_server(self) -> str:
        return f"{self.minio_endpoint}:{self.minio_api_port}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
