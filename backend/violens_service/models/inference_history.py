from datetime import datetime
from typing import List, Optional, TYPE_CHECKING

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Integer, func, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from core.database import Base

if TYPE_CHECKING:
    from .video import Video
    from .user import User
    from .inference_history_classification import InferenceHistoryClassification
    from .inference_history_people_tracking import InferenceHistoryPeopleTracking


class InferenceHistory(Base):
    __tablename__ = "inference_history"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), index=True
    )
    credits_used: Mapped[int] = mapped_column(Integer, nullable=False, server_default=text("0"))

    video_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("videos.id", ondelete="SET NULL"), nullable=True, index=True
    )
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )

    video: Mapped[Optional["Video"]] = relationship(back_populates="inference_history")
    user: Mapped["User"] = relationship(back_populates="inference_history")

    inference_history_classification: Mapped[List["InferenceHistoryClassification"]] = relationship(
        back_populates="inference_history"
    )
    inference_history_people_tracking: Mapped[List["InferenceHistoryPeopleTracking"]] = relationship(
        back_populates="inference_history"
    )

    __table_args__ = (
        CheckConstraint("credits_used >= 0", name="inference_history_credits_used_nonneg_check"),
    )
