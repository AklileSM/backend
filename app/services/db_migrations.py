"""Lightweight additive schema migrations for existing deployments.

Why this exists
---------------
SQLAlchemy's Base.metadata.create_all() only creates *missing* tables, it
never ALTERs existing ones. So when a new column or constraint is added to a
model after the table already exists in production, create_all silently skips
it. These functions fill that gap by inspecting the live schema and applying
only the missing change.

All functions are idempotent: safe to run on every startup regardless of how
many times the server has been restarted or what state the schema is in.

Execution order
---------------
Functions are called in main.py's lifespan() hook in this order, after
create_all and before seeding:

  1. ensure_comparison_drafts_state_json
  2. ensure_file_assets_sha256_hash
  3. ensure_file_assets_ai_description
  4. ensure_users_is_admin
  5. ensure_users_role_dropped          ← must run after (4)
  6. ensure_projects_fields
  7. ensure_project_members_table
  8. ensure_project_floorplan_url
  9. ensure_rooms_fields
  10. ensure_rooms_slug_scoped_to_project
  11. ensure_robot_capture_points_table

How to add a new migration
--------------------------
1. Write a new ``ensure_<table>_<change>(engine)`` function here following the
   existing pattern: inspect, return early if already done, ALTER inside a
   transaction, log at INFO level.
2. Import and call it in app/main.py's lifespan() after the existing calls.
3. Do NOT rely on ordering relative to create_all for tables that may not exist
   yet, guard with ``if not inspector.has_table(...): return``.
"""

import logging

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)


def ensure_comparison_drafts_state_json(engine: Engine) -> None:
    """Add state_json to comparison_drafts if the table exists but the column does not."""
    inspector = inspect(engine)
    if not inspector.has_table("comparison_drafts"):
        return
    cols = {c["name"] for c in inspector.get_columns("comparison_drafts")}
    if "state_json" in cols:
        return
    dialect = engine.dialect.name
    with engine.begin() as conn:
        if dialect == "postgresql":
            conn.execute(text("ALTER TABLE comparison_drafts ADD COLUMN state_json JSON"))
        elif dialect == "sqlite":
            conn.execute(text("ALTER TABLE comparison_drafts ADD COLUMN state_json JSON"))
        else:
            conn.execute(text("ALTER TABLE comparison_drafts ADD COLUMN state_json JSON"))
    logger.info("Added comparison_drafts.state_json column")


def ensure_file_assets_sha256_hash(engine: Engine) -> None:
    """Add sha256_hash to file_assets if the table exists but the column does not."""
    inspector = inspect(engine)
    if not inspector.has_table("file_assets"):
        return
    cols = {c["name"] for c in inspector.get_columns("file_assets")}
    if "sha256_hash" in cols:
        return
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE file_assets ADD COLUMN sha256_hash VARCHAR(64)"))
    logger.info("Added file_assets.sha256_hash column")


def ensure_file_assets_ai_description(engine: Engine) -> None:
    """Add ai_description and ai_description_status to file_assets if missing."""
    inspector = inspect(engine)
    if not inspector.has_table("file_assets"):
        return
    cols = {c["name"] for c in inspector.get_columns("file_assets")}
    with engine.begin() as conn:
        if "ai_description" not in cols:
            conn.execute(text("ALTER TABLE file_assets ADD COLUMN ai_description TEXT"))
            logger.info("Added file_assets.ai_description column")
        if "ai_description_status" not in cols:
            conn.execute(text("ALTER TABLE file_assets ADD COLUMN ai_description_status VARCHAR(20)"))
            logger.info("Added file_assets.ai_description_status column")


def ensure_users_is_admin(engine: Engine) -> None:
    """Replace users.role with users.is_admin boolean if not already done."""
    inspector = inspect(engine)
    if not inspector.has_table("users"):
        return
    cols = {c["name"] for c in inspector.get_columns("users")}
    if "is_admin" not in cols:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE users ADD COLUMN is_admin BOOLEAN NOT NULL DEFAULT FALSE"))
            # Promote anyone whose role was 'admin'
            if "role" in cols:
                conn.execute(text("UPDATE users SET is_admin = TRUE WHERE role = 'admin'"))
        logger.info("Added users.is_admin column")


def ensure_projects_fields(engine: Engine) -> None:
    """Add owner_id, description, location, status, updated_at to projects if missing."""
    inspector = inspect(engine)
    if not inspector.has_table("projects"):
        return
    cols = {c["name"] for c in inspector.get_columns("projects")}
    with engine.begin() as conn:
        if "owner_id" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN owner_id VARCHAR(36)"))
            logger.info("Added projects.owner_id column")
        if "description" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN description TEXT"))
            logger.info("Added projects.description column")
        if "location" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN location VARCHAR(255)"))
            logger.info("Added projects.location column")
        if "status" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN status VARCHAR(20) NOT NULL DEFAULT 'active'"))
            logger.info("Added projects.status column")
        if "updated_at" not in cols:
            conn.execute(text("ALTER TABLE projects ADD COLUMN updated_at TIMESTAMP"))
            conn.execute(text("UPDATE projects SET updated_at = created_at WHERE updated_at IS NULL"))
            logger.info("Added projects.updated_at column")


def ensure_project_floorplan_url(engine: Engine) -> None:
    """Add floorplan_url to projects if missing."""
    inspector = inspect(engine)
    if not inspector.has_table("projects"):
        return
    cols = {c["name"] for c in inspector.get_columns("projects")}
    if "floorplan_url" in cols:
        return
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE projects ADD COLUMN floorplan_url VARCHAR(500)"))
    logger.info("Added projects.floorplan_url column")


def ensure_project_robot_map_json(engine: Engine) -> None:
    """Add robot_map_json to projects if missing."""
    inspector = inspect(engine)
    if not inspector.has_table("projects"):
        return
    cols = {c["name"] for c in inspector.get_columns("projects")}
    if "robot_map_json" in cols:
        return
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE projects ADD COLUMN robot_map_json JSON"))
    logger.info("Added projects.robot_map_json column")


def ensure_rooms_fields(engine: Engine) -> None:
    """Add floor_plan_coordinates and sort_order to rooms if missing."""
    inspector = inspect(engine)
    if not inspector.has_table("rooms"):
        return
    cols = {c["name"] for c in inspector.get_columns("rooms")}
    with engine.begin() as conn:
        if "floor_plan_coordinates" not in cols:
            conn.execute(text("ALTER TABLE rooms ADD COLUMN floor_plan_coordinates JSON"))
            logger.info("Added rooms.floor_plan_coordinates column")
        if "sort_order" not in cols:
            conn.execute(text("ALTER TABLE rooms ADD COLUMN sort_order INTEGER NOT NULL DEFAULT 0"))
            logger.info("Added rooms.sort_order column")


def ensure_rooms_slug_scoped_to_project(engine: Engine) -> None:
    """Replace the global UNIQUE(slug) constraint on rooms with UNIQUE(project_id, slug)."""
    inspector = inspect(engine)
    if not inspector.has_table("rooms"):
        return

    unique_constraints = inspector.get_unique_constraints("rooms")
    has_composite = any(
        set(c["column_names"]) == {"project_id", "slug"}
        for c in unique_constraints
    )
    if has_composite:
        return

    dialect = engine.dialect.name
    with engine.begin() as conn:
        if dialect == "postgresql":
            conn.execute(text("ALTER TABLE rooms DROP CONSTRAINT IF EXISTS rooms_slug_key"))
            conn.execute(text("DROP INDEX IF EXISTS ix_rooms_slug"))
            conn.execute(text(
                "ALTER TABLE rooms ADD CONSTRAINT uq_rooms_project_slug UNIQUE (project_id, slug)"
            ))
        elif dialect == "sqlite":
            # SQLite cannot drop constraints, recreate the table with the correct definition.
            conn.execute(text("""
                CREATE TABLE rooms_new (
                    id VARCHAR(36) PRIMARY KEY,
                    project_id VARCHAR(36) NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    name VARCHAR(255) NOT NULL,
                    slug VARCHAR(100) NOT NULL,
                    floor_plan_coordinates JSON,
                    sort_order INTEGER NOT NULL DEFAULT 0,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (project_id, slug)
                )
            """))
            conn.execute(text("INSERT INTO rooms_new SELECT * FROM rooms"))
            conn.execute(text("DROP TABLE rooms"))
            conn.execute(text("ALTER TABLE rooms_new RENAME TO rooms"))
        else:
            conn.execute(text("ALTER TABLE rooms DROP CONSTRAINT IF EXISTS rooms_slug_key"))
            conn.execute(text(
                "ALTER TABLE rooms ADD CONSTRAINT uq_rooms_project_slug UNIQUE (project_id, slug)"
            ))
    logger.info("Updated rooms slug uniqueness constraint to be scoped per project")


def ensure_projects_owner_name_unique(engine: Engine) -> None:
    """Add UNIQUE(owner_id, name) to projects so one user cannot have two
    projects with the same name. Different users may still share a name.

    If pre-existing data already violates the rule we skip the constraint
    rather than crash the app, the application-level check in
    create_project still blocks new collisions.
    """
    inspector = inspect(engine)
    if not inspector.has_table("projects"):
        return
    unique_constraints = inspector.get_unique_constraints("projects")
    if any(set(c["column_names"]) == {"owner_id", "name"} for c in unique_constraints):
        return

    with engine.begin() as conn:
        dupes = conn.execute(text(
            "SELECT owner_id, name, COUNT(*) AS n FROM projects "
            "WHERE owner_id IS NOT NULL "
            "GROUP BY owner_id, name HAVING COUNT(*) > 1"
        )).all()
        if dupes:
            logger.warning(
                "Skipping uq_projects_owner_name: %d duplicate (owner, name) pairs already exist. "
                "App-level checks still block new collisions.", len(dupes),
            )
            return

        dialect = engine.dialect.name
        if dialect == "sqlite":
            conn.execute(text(
                "CREATE UNIQUE INDEX uq_projects_owner_name ON projects (owner_id, name)"
            ))
        else:
            conn.execute(text(
                "ALTER TABLE projects ADD CONSTRAINT uq_projects_owner_name "
                "UNIQUE (owner_id, name)"
            ))
    logger.info("Added uq_projects_owner_name constraint")


def ensure_rooms_project_name_unique(engine: Engine) -> None:
    """Add UNIQUE(project_id, name) to rooms so one project cannot have two
    rooms with the same name. Different projects may still share a room name.

    Skips silently if existing data already violates the rule.
    """
    inspector = inspect(engine)
    if not inspector.has_table("rooms"):
        return
    unique_constraints = inspector.get_unique_constraints("rooms")
    if any(set(c["column_names"]) == {"project_id", "name"} for c in unique_constraints):
        return

    with engine.begin() as conn:
        dupes = conn.execute(text(
            "SELECT project_id, name, COUNT(*) AS n FROM rooms "
            "GROUP BY project_id, name HAVING COUNT(*) > 1"
        )).all()
        if dupes:
            logger.warning(
                "Skipping uq_rooms_project_name: %d duplicate (project, name) pairs already exist. "
                "App-level checks still block new collisions.", len(dupes),
            )
            return

        dialect = engine.dialect.name
        if dialect == "sqlite":
            conn.execute(text(
                "CREATE UNIQUE INDEX uq_rooms_project_name ON rooms (project_id, name)"
            ))
        else:
            conn.execute(text(
                "ALTER TABLE rooms ADD CONSTRAINT uq_rooms_project_name "
                "UNIQUE (project_id, name)"
            ))
    logger.info("Added uq_rooms_project_name constraint")


def ensure_users_role_dropped(engine: Engine) -> None:
    """Drop the legacy users.role column now that is_admin boolean is in use."""
    inspector = inspect(engine)
    if not inspector.has_table("users"):
        return
    cols = {c["name"] for c in inspector.get_columns("users")}
    if "role" not in cols:
        return
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE users DROP COLUMN role"))
    logger.info("Dropped legacy users.role column")


def ensure_users_email_fields(engine: Engine) -> None:
    """Add email verification and password reset columns to users if missing."""
    inspector = inspect(engine)
    if not inspector.has_table("users"):
        return
    cols = {c["name"] for c in inspector.get_columns("users")}
    with engine.begin() as conn:
        if "email_verified" not in cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN email_verified BOOLEAN NOT NULL DEFAULT FALSE"))
            logger.info("Added users.email_verified column")
        if "email_verification_token" not in cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN email_verification_token VARCHAR(128)"))
            logger.info("Added users.email_verification_token column")
        if "email_verification_token_expires_at" not in cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN email_verification_token_expires_at TIMESTAMP"))
            logger.info("Added users.email_verification_token_expires_at column")
        if "password_reset_token" not in cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN password_reset_token VARCHAR(128)"))
            logger.info("Added users.password_reset_token column")
        if "password_reset_token_expires_at" not in cols:
            conn.execute(text("ALTER TABLE users ADD COLUMN password_reset_token_expires_at TIMESTAMP"))
            logger.info("Added users.password_reset_token_expires_at column")


def ensure_users_is_robot(engine: Engine) -> None:
    """Add the is_robot flag to users if missing.

    Marks service accounts (e.g. the Go2W robot) so the email_verified upload
    gate can be relaxed for them, they have no email address to verify.
    """
    inspector = inspect(engine)
    if not inspector.has_table("users"):
        return
    cols = {c["name"] for c in inspector.get_columns("users")}
    if "is_robot" in cols:
        return
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE users ADD COLUMN is_robot BOOLEAN NOT NULL DEFAULT FALSE"))
    logger.info("Added users.is_robot column")


def ensure_reports_label(engine: Engine) -> None:
    """Add label column to reports if missing."""
    inspector = inspect(engine)
    if not inspector.has_table("reports"):
        return
    cols = {c["name"] for c in inspector.get_columns("reports")}
    if "label" in cols:
        return
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE reports ADD COLUMN label VARCHAR(255)"))
    logger.info("Added reports.label column")


def ensure_project_members_table(engine: Engine) -> None:
    """Create project_members table if it does not exist."""
    inspector = inspect(engine)
    if inspector.has_table("project_members"):
        return
    dialect = engine.dialect.name
    with engine.begin() as conn:
        if dialect == "postgresql":
            conn.execute(text("""
                CREATE TABLE project_members (
                    project_id VARCHAR(36) NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    user_id VARCHAR(36) NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    role VARCHAR(20) NOT NULL DEFAULT 'viewer',
                    joined_at TIMESTAMP NOT NULL DEFAULT NOW(),
                    PRIMARY KEY (project_id, user_id)
                )
            """))
        else:
            conn.execute(text("""
                CREATE TABLE project_members (
                    project_id VARCHAR(36) NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    user_id VARCHAR(36) NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    role VARCHAR(20) NOT NULL DEFAULT 'viewer',
                    joined_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (project_id, user_id)
                )
            """))
    logger.info("Created project_members table")


def ensure_robot_capture_points_table(engine: Engine) -> None:
    """Create robot_capture_points table if it does not exist."""
    inspector = inspect(engine)
    if inspector.has_table("robot_capture_points"):
        return

    dialect = engine.dialect.name
    with engine.begin() as conn:
        if dialect == "postgresql":
            conn.execute(text("""
                CREATE TABLE robot_capture_points (
                    id VARCHAR(36) PRIMARY KEY,
                    project_id VARCHAR(36) NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    name VARCHAR(255) NOT NULL,
                    room_slug VARCHAR(100),
                    map_x DOUBLE PRECISION NOT NULL,
                    map_y DOUBLE PRECISION NOT NULL,
                    yaw DOUBLE PRECISION NOT NULL DEFAULT 0,
                    floorplan_x DOUBLE PRECISION,
                    floorplan_y DOUBLE PRECISION,
                    source VARCHAR(32) NOT NULL DEFAULT 'manual',
                    metadata_json JSON,
                    created_by_user_id VARCHAR(36) REFERENCES users(id) ON DELETE SET NULL,
                    created_at TIMESTAMP NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMP NOT NULL DEFAULT NOW(),
                    CONSTRAINT uq_robot_capture_points_project_name UNIQUE (project_id, name)
                )
            """))
        else:
            conn.execute(text("""
                CREATE TABLE robot_capture_points (
                    id VARCHAR(36) PRIMARY KEY,
                    project_id VARCHAR(36) NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    name VARCHAR(255) NOT NULL,
                    room_slug VARCHAR(100),
                    map_x FLOAT NOT NULL,
                    map_y FLOAT NOT NULL,
                    yaw FLOAT NOT NULL DEFAULT 0,
                    floorplan_x FLOAT,
                    floorplan_y FLOAT,
                    source VARCHAR(32) NOT NULL DEFAULT 'manual',
                    metadata_json JSON,
                    created_by_user_id VARCHAR(36) REFERENCES users(id) ON DELETE SET NULL,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE (project_id, name)
                )
            """))
    logger.info("Created robot_capture_points table")


def ensure_robot_mission_scheduling(engine: Engine) -> None:
    """Add recurring-schedule linkage to existing robot mission tables.

    ``Base.metadata.create_all`` creates the new robot_mission_schedules table.
    This migration handles the two columns that create_all cannot add to an
    already-existing robot_missions table.
    """
    inspector = inspect(engine)
    if not inspector.has_table("robot_missions"):
        return
    if not inspector.has_table("robot_mission_schedules"):
        logger.warning("robot_mission_schedules table is missing; skipping mission linkage")
        return

    columns = {column["name"] for column in inspector.get_columns("robot_missions")}
    with engine.begin() as conn:
        if "schedule_id" not in columns:
            conn.execute(text(
                "ALTER TABLE robot_missions ADD COLUMN schedule_id VARCHAR(36) "
                "REFERENCES robot_mission_schedules(id) ON DELETE SET NULL"
            ))
        if "scheduled_for" not in columns:
            conn.execute(text(
                "ALTER TABLE robot_missions ADD COLUMN scheduled_for TIMESTAMP"
            ))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_robot_missions_schedule_id "
            "ON robot_missions (schedule_id)"
        ))
        conn.execute(text(
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_robot_missions_schedule_occurrence "
            "ON robot_missions (schedule_id, scheduled_for)"
        ))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_robot_mission_schedules_next_run_at "
            "ON robot_mission_schedules (next_run_at)"
        ))
    logger.info("Ensured recurring robot mission schedule schema")


def ensure_robot_command_params(engine: Engine) -> None:
    """Add params_json to robot_commands (arguments for mapping commands)."""
    inspector = inspect(engine)
    if not inspector.has_table("robot_commands"):
        return
    cols = {c["name"] for c in inspector.get_columns("robot_commands")}
    if "params_json" in cols:
        return
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE robot_commands ADD COLUMN params_json JSON"))
    logger.info("Added robot_commands.params_json column")


def ensure_robot_mission_cancellation(engine: Engine) -> None:
    """Add acknowledged cancellation fields to existing robot missions."""
    inspector = inspect(engine)
    if not inspector.has_table("robot_missions"):
        return
    columns = {column["name"] for column in inspector.get_columns("robot_missions")}
    additions = {
        "cancel_requested_at": "TIMESTAMP",
        "cancel_acknowledged_at": "TIMESTAMP",
        "cancel_requested_by_user_id": (
            "VARCHAR(36) REFERENCES users(id) ON DELETE SET NULL"
        ),
        "cancel_error": "TEXT",
    }
    with engine.begin() as conn:
        for column, sql_type in additions.items():
            if column not in columns:
                conn.execute(text(
                    f"ALTER TABLE robot_missions ADD COLUMN {column} {sql_type}"
                ))
    logger.info("Ensured acknowledged robot mission cancellation schema")


def ensure_project_activity_table(engine: Engine) -> None:
    """Create the project_activity table on first deploy.

    Append-only audit log. Indexed on (project_id, created_at desc) because
    every read is "latest N entries for project X". user_id is SET NULL on
    user deletion, we keep the row but lose the FK link; the denormalised
    username column still tells you who acted.
    """
    inspector = inspect(engine)
    if inspector.has_table("project_activity"):
        return
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE project_activity (
                id VARCHAR(36) PRIMARY KEY,
                project_id VARCHAR(36) NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                user_id VARCHAR(36) REFERENCES users(id) ON DELETE SET NULL,
                username VARCHAR(64) NOT NULL,
                action VARCHAR(40) NOT NULL,
                target_type VARCHAR(40),
                target_id VARCHAR(64),
                metadata_json JSON,
                created_at TIMESTAMP NOT NULL DEFAULT NOW()
            )
        """))
        conn.execute(text(
            "CREATE INDEX project_activity_project_created_idx "
            "ON project_activity (project_id, created_at DESC)"
        ))
    logger.info("Created project_activity table")


def ensure_annotations_extensions(engine: Engine) -> None:
    """Add flag, linked_annotation_id, and attachment_bucket_name/object_name
    columns to annotations if they're missing.

    Backfills nothing, these columns are nullable on purpose; existing pins
    just stay uncategorised and unlinked.
    """
    inspector = inspect(engine)
    if not inspector.has_table("annotations"):
        return
    cols = {c["name"] for c in inspector.get_columns("annotations")}
    with engine.begin() as conn:
        if "flag" not in cols:
            conn.execute(text("ALTER TABLE annotations ADD COLUMN flag VARCHAR(20)"))
            logger.info("Added annotations.flag column")
        if "linked_annotation_id" not in cols:
            # Self-referencing FK with ON DELETE SET NULL so removing a target
            # annotation doesn't leave a dangling pointer on the referrer.
            conn.execute(text(
                "ALTER TABLE annotations ADD COLUMN linked_annotation_id VARCHAR(36) "
                "REFERENCES annotations(id) ON DELETE SET NULL"
            ))
            logger.info("Added annotations.linked_annotation_id column")
        if "attachment_bucket_name" not in cols:
            conn.execute(text("ALTER TABLE annotations ADD COLUMN attachment_bucket_name VARCHAR(255)"))
            logger.info("Added annotations.attachment_bucket_name column")
        if "attachment_object_name" not in cols:
            conn.execute(text("ALTER TABLE annotations ADD COLUMN attachment_object_name VARCHAR(500)"))
            logger.info("Added annotations.attachment_object_name column")


def ensure_search_trigram_indexes(engine: Engine) -> None:
    """Enable pg_trgm + create trigram GIN indexes for the file search endpoint.

    pg_trgm gives us cheap fuzzy / typo-tolerant matching over short text
    columns. The GIN indexes turn `column %% 'query'` and ORDER-BY-similarity
    queries from full table scans into index hits. Idempotent: every statement
    here is `IF NOT EXISTS`.
    """
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))
        # gin_trgm_ops is the operator class that lets GIN serve trigram
        # similarity. Index names are explicit so the migration is replayable.
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS file_assets_display_name_trgm "
            "ON file_assets USING GIN (display_name gin_trgm_ops)"
        ))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS file_assets_original_name_trgm "
            "ON file_assets USING GIN (original_name gin_trgm_ops)"
        ))
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS rooms_name_trgm "
            "ON rooms USING GIN (name gin_trgm_ops)"
        ))
    logger.info("Ensured pg_trgm + trigram indexes for file search")


def ensure_file_assets_payload_columns(engine: Engine) -> None:
    """Add file_assets.payload_json and file_assets.capture_id (flexible payload data, Phase 1).

    payload_json records which robot payload produced the file; capture_id links the file to
    its capture record (one robot stop). Both are NULL for existing rows. The captures table
    itself is created by create_all, which runs before this.
    """
    inspector = inspect(engine)
    if not inspector.has_table("file_assets"):
        return
    cols = {c["name"] for c in inspector.get_columns("file_assets")}
    with engine.begin() as conn:
        if "payload_json" not in cols:
            conn.execute(text("ALTER TABLE file_assets ADD COLUMN payload_json JSON"))
            logger.info("Added file_assets.payload_json column")
        if "capture_id" not in cols:
            conn.execute(text(
                "ALTER TABLE file_assets ADD COLUMN capture_id VARCHAR(36) "
                "REFERENCES captures(id) ON DELETE SET NULL"
            ))
            logger.info("Added file_assets.capture_id column")
    indexes = {ix["name"] for ix in inspect(engine).get_indexes("file_assets")}
    if "ix_file_assets_capture_id" not in indexes:
        with engine.begin() as conn:
            conn.execute(text(
                "CREATE INDEX IF NOT EXISTS ix_file_assets_capture_id ON file_assets (capture_id)"
            ))


def ensure_robot_mission_steps_capture_id(engine: Engine) -> None:
    """Add robot_mission_steps.capture_id (the stop's capture record). uploaded_file_id stays."""
    inspector = inspect(engine)
    if not inspector.has_table("robot_mission_steps"):
        return
    cols = {c["name"] for c in inspector.get_columns("robot_mission_steps")}
    if "capture_id" in cols:
        return
    with engine.begin() as conn:
        conn.execute(text(
            "ALTER TABLE robot_mission_steps ADD COLUMN capture_id VARCHAR(36) "
            "REFERENCES captures(id) ON DELETE SET NULL"
        ))
    logger.info("Added robot_mission_steps.capture_id column")


def ensure_safety_findings_review_carried_from(engine: Engine) -> None:
    """Add safety_findings.review_carried_from (reviews kept when a check is run again)."""
    inspector = inspect(engine)
    if not inspector.has_table("safety_findings"):
        return
    cols = {c["name"] for c in inspector.get_columns("safety_findings")}
    if "review_carried_from" in cols:
        return
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE safety_findings ADD COLUMN review_carried_from VARCHAR(36)"))
    logger.info("Added safety_findings.review_carried_from column")


def ensure_safety_findings_review_reason(engine: Engine) -> None:
    """Add safety_findings.review_reason (why a reviewer says the AI was wrong)."""
    inspector = inspect(engine)
    if not inspector.has_table("safety_findings"):
        return
    cols = {c["name"] for c in inspector.get_columns("safety_findings")}
    if "review_reason" in cols:
        return
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE safety_findings ADD COLUMN review_reason VARCHAR(30)"))
    logger.info("Added safety_findings.review_reason column")


def ensure_safety_findings_second_opinion(engine: Engine) -> None:
    """Add safety_findings.second_opinion_json (the cloud master's opinion, services/safety_master.py)."""
    inspector = inspect(engine)
    if not inspector.has_table("safety_findings"):
        return
    cols = {c["name"] for c in inspector.get_columns("safety_findings")}
    if "second_opinion_json" in cols:
        return
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE safety_findings ADD COLUMN second_opinion_json JSON"))
    logger.info("Added safety_findings.second_opinion_json column")


def ensure_safety_findings_activity(engine: Engine) -> None:
    """Add safety_findings.activity (what the AI says the person is doing, from the rulebook's activities)."""
    inspector = inspect(engine)
    if not inspector.has_table("safety_findings"):
        return
    cols = {c["name"] for c in inspector.get_columns("safety_findings")}
    if "activity" in cols:
        return
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE safety_findings ADD COLUMN activity VARCHAR(80)"))
    logger.info("Added safety_findings.activity column")
