import uuid
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import BigInteger, Boolean, CheckConstraint, Float, ForeignKey, String, Uuid, text
from sqlalchemy.orm import mapped_column, Mapped, relationship

from core.database import Base

if TYPE_CHECKING:
    from .inference_history import InferenceHistory
    from .dataset import Dataset


class Video(Base):
    __tablename__ = "videos"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    uid: Mapped[uuid.UUID] = mapped_column(
        Uuid,
        unique=True,
        server_default=text("gen_random_uuid()")
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    path: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    is_violent: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    duration: Mapped[float] = mapped_column(Float, nullable=False)
    frame_rate: Mapped[float] = mapped_column(Float, nullable=False)

    dataset_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False, index=True
    )
    dataset: Mapped["Dataset"] = relationship(back_populates="videos")

    inference_history: Mapped[List["InferenceHistory"]] = relationship(back_populates="video")

    __table_args__ = (
        CheckConstraint("duration >= 0", name="videos_duration_nonneg_check"),
        CheckConstraint("frame_rate >= 0", name="videos_frame_rate_nonneg_check"),
    )
