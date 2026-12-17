from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, Integer, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship

from core.database import Base

if TYPE_CHECKING:
    from . import InferenceHistory


class InferenceHistoryPeopleTracking(Base):
    __tablename__ = "inference_history_people_tracking"

    id: Mapped[int] = mapped_column(primary_key=True)
    people_tracked: Mapped[int] = mapped_column(Integer, nullable=False)

    inference_history_id: Mapped[int] = mapped_column(
        ForeignKey("inference_history.id", ondelete="CASCADE"), unique=True, index=True, nullable=False
    )
    inference_history: Mapped["InferenceHistory"] = relationship(
        back_populates="inference_history_people_tracking"
    )

    __table_args__ = (
        CheckConstraint("people_tracked >= 0", name="ih_people_tracking_count_nonneg_check"),
    )
