"""add inference_jobs table for async RabbitMQ GPU inference

Revision ID: b2c3d4e5f6a7
Revises: a1b2c3d4e5f6
Create Date: 2026-12-17 10:30:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "b2c3d4e5f6a7"
down_revision: Union[str, Sequence[str], None] = "a1b2c3d4e5f6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "inference_jobs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("video_id", sa.Integer(), sa.ForeignKey("videos.id", ondelete="SET NULL"), nullable=True),
        sa.Column("action_id", sa.Integer(), nullable=False),
        sa.Column("credits_reserved", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False, server_default=sa.text("'QUEUED'")),
        sa.Column("result_video_key", sa.String(length=512), nullable=True),
        sa.Column("predicted_label", sa.String(length=32), nullable=True),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("predicted_class_probability", sa.Float(), nullable=True),
        sa.Column("tracked_people_count", sa.Integer(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("credits_reserved >= 0", name="inference_jobs_credits_reserved_nonneg_check"),
        sa.CheckConstraint("status IN ('QUEUED', 'RUNNING', 'COMPLETED', 'FAILED')", name="inference_jobs_status_check"),
        sa.CheckConstraint("action_id IN (10, 20)", name="inference_jobs_action_id_check"),
    )
    op.create_index("ix_inference_jobs_user_id", "inference_jobs", ["user_id"])
    op.create_index("ix_inference_jobs_video_id", "inference_jobs", ["video_id"])
    op.create_index("ix_inference_jobs_status", "inference_jobs", ["status"])
    op.create_index("ix_inference_jobs_created_at", "inference_jobs", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_inference_jobs_created_at", table_name="inference_jobs")
    op.drop_index("ix_inference_jobs_status", table_name="inference_jobs")
    op.drop_index("ix_inference_jobs_video_id", table_name="inference_jobs")
    op.drop_index("ix_inference_jobs_user_id", table_name="inference_jobs")
    op.drop_table("inference_jobs")
