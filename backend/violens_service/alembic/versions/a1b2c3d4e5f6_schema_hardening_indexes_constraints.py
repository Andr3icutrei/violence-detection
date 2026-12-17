"""schema hardening: unique constraints, FK/hot indexes, check constraints, and column types

Revision ID: a1b2c3d4e5f6
Revises: 0b3e3440eff8
Create Date: 2026-12-17 09:45:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f6"
down_revision: Union[str, Sequence[str], None] = "0b3e3440eff8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Users: case-insensitive unique email index
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_users_email_lower ON users (lower(email))")
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS ix_users_email ON users (email)")

    # 2. Datasets: timezone-aware deleted_at, active name uniqueness, tightened checks, indexes
    op.alter_column(
        "datasets",
        "deleted_at",
        existing_type=sa.Date(),
        type_=sa.DateTime(timezone=True),
        existing_nullable=True,
    )
    op.alter_column(
        "datasets",
        "name",
        existing_type=sa.String(),
        type_=sa.String(length=255),
        server_default=None,
        existing_nullable=False,
    )
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_datasets_name_active "
        "ON datasets (name) WHERE deleted_at IS NULL"
    )
    op.execute("CREATE INDEX IF NOT EXISTS ix_datasets_name ON datasets (name)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_datasets_deleted_at ON datasets (deleted_at)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_datasets_status ON datasets (status)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_datasets_inference_model_id ON datasets (inference_model_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_datasets_created_by_user_id ON datasets (created_by_user_id)")

    op.execute("ALTER TABLE datasets DROP CONSTRAINT IF EXISTS datasets_status_check")
    op.create_check_constraint("datasets_status_check", "datasets", "status IN (10, 20, 30)")
    op.execute("ALTER TABLE datasets DROP CONSTRAINT IF EXISTS datasets_inference_model_id_check")
    op.create_check_constraint("datasets_inference_model_id_check", "datasets", "inference_model_id <> 0")
    op.create_check_constraint("datasets_name_nonempty_check", "datasets", "length(trim(name)) > 0")

    # 3. Videos: Float duration/frame_rate, unique path, non-negative checks, FK & sort indexes
    op.alter_column(
        "videos",
        "duration",
        existing_type=sa.Integer(),
        type_=sa.Float(),
        existing_nullable=False,
    )
    op.alter_column(
        "videos",
        "frame_rate",
        existing_type=sa.Integer(),
        type_=sa.Float(),
        existing_nullable=False,
    )
    op.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_videos_path ON videos (path)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_videos_name ON videos (name)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_videos_dataset_id ON videos (dataset_id)")
    op.create_check_constraint("videos_duration_nonneg_check", "videos", "duration >= 0")
    op.create_check_constraint("videos_frame_rate_nonneg_check", "videos", "frame_rate >= 0")

    # 4. Inference actions: tightened action_id check + non-negative credits
    op.execute("ALTER TABLE inference_actions DROP CONSTRAINT IF EXISTS inference_actions_action_id_check")
    op.create_check_constraint("inference_actions_action_id_check", "inference_actions", "action_id IN (10, 20)")
    op.create_check_constraint("inference_actions_credits_nonneg_check", "inference_actions", "credits >= 0")

    # 5. Inference history & 1:1 detail tables
    op.alter_column("inference_history", "video_id", existing_type=sa.Integer(), nullable=True)
    op.create_check_constraint("inference_history_credits_used_nonneg_check", "inference_history", "credits_used >= 0")
    op.execute("CREATE INDEX IF NOT EXISTS ix_inference_history_created_at ON inference_history (created_at)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_inference_history_video_id ON inference_history (video_id)")
    op.execute("CREATE INDEX IF NOT EXISTS ix_inference_history_user_id ON inference_history (user_id)")

    op.alter_column("inference_history_classification", "ground_truth", existing_type=sa.Integer(), nullable=True)
    op.create_check_constraint("ih_classification_prediction_check", "inference_history_classification", "prediction IN (0, 1)")
    op.create_check_constraint(
        "ih_classification_ground_truth_check",
        "inference_history_classification",
        "ground_truth IS NULL OR ground_truth IN (0, 1)",
    )
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_ih_classification_history_id "
        "ON inference_history_classification (inference_history_id)"
    )

    op.create_check_constraint(
        "ih_people_tracking_count_nonneg_check",
        "inference_history_people_tracking",
        "people_tracked >= 0",
    )
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_ih_people_tracking_history_id "
        "ON inference_history_people_tracking (inference_history_id)"
    )

    # 6. Drop redundant PK indexes (PostgreSQL already maintains <table>_pkey)
    for table in (
        "users",
        "datasets",
        "videos",
        "inference_actions",
        "inference_history",
        "inference_history_classification",
        "inference_history_people_tracking",
        "inference_models",
    ):
        op.execute(f"DROP INDEX IF EXISTS ix_{table}_id")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS uq_ih_people_tracking_history_id")
    op.drop_constraint("ih_people_tracking_count_nonneg_check", "inference_history_people_tracking", type_="check")
    op.execute("DROP INDEX IF EXISTS uq_ih_classification_history_id")
    op.drop_constraint("ih_classification_ground_truth_check", "inference_history_classification", type_="check")
    op.drop_constraint("ih_classification_prediction_check", "inference_history_classification", type_="check")
    op.alter_column("inference_history_classification", "ground_truth", existing_type=sa.Integer(), nullable=False)

    op.execute("DROP INDEX IF EXISTS ix_inference_history_user_id")
    op.execute("DROP INDEX IF EXISTS ix_inference_history_video_id")
    op.execute("DROP INDEX IF EXISTS ix_inference_history_created_at")
    op.drop_constraint("inference_history_credits_used_nonneg_check", "inference_history", type_="check")
    op.alter_column("inference_history", "video_id", existing_type=sa.Integer(), nullable=False)

    op.drop_constraint("inference_actions_credits_nonneg_check", "inference_actions", type_="check")
    op.drop_constraint("inference_actions_action_id_check", "inference_actions", type_="check")
    op.create_check_constraint("inference_actions_action_id_check", "inference_actions", "action_id <> 0")

    op.drop_constraint("videos_frame_rate_nonneg_check", "videos", type_="check")
    op.drop_constraint("videos_duration_nonneg_check", "videos", type_="check")
    op.execute("DROP INDEX IF EXISTS ix_videos_dataset_id")
    op.execute("DROP INDEX IF EXISTS ix_videos_name")
    op.execute("DROP INDEX IF EXISTS uq_videos_path")
    op.alter_column("videos", "frame_rate", existing_type=sa.Float(), type_=sa.Integer(), existing_nullable=False)
    op.alter_column("videos", "duration", existing_type=sa.Float(), type_=sa.Integer(), existing_nullable=False)

    op.drop_constraint("datasets_name_nonempty_check", "datasets", type_="check")
    op.drop_constraint("datasets_status_check", "datasets", type_="check")
    op.create_check_constraint("datasets_status_check", "datasets", "status > 0")
    op.execute("DROP INDEX IF EXISTS ix_datasets_created_by_user_id")
    op.execute("DROP INDEX IF EXISTS ix_datasets_inference_model_id")
    op.execute("DROP INDEX IF EXISTS ix_datasets_status")
    op.execute("DROP INDEX IF EXISTS ix_datasets_deleted_at")
    op.execute("DROP INDEX IF EXISTS ix_datasets_name")
    op.execute("DROP INDEX IF EXISTS uq_datasets_name_active")
    op.alter_column(
        "datasets",
        "deleted_at",
        existing_type=sa.DateTime(timezone=True),
        type_=sa.Date(),
        existing_nullable=True,
    )

    op.execute("DROP INDEX IF EXISTS ix_users_email")
    op.execute("DROP INDEX IF EXISTS uq_users_email_lower")
