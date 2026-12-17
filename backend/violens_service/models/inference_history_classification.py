from typing import Optional, TYPE_CHECKING

from sqlalchemy import CheckConstraint, ForeignKey, Integer
from sqlalchemy.orm import Mapped, mapped_column, relationship

from core.database import Base

if TYPE_CHECKING:
    from . import InferenceHistory


class InferenceHistoryClassification(Base):
    __tablename__ = "inference_history_classification"

    id: Mapped[int] = mapped_column(primary_key=True)
    ground_truth: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    prediction: Mapped[int] = mapped_column(Integer, nullable=False)

    inference_history_id: Mapped[int] = mapped_column(
        ForeignKey("inference_history.id", ondelete="CASCADE"), unique=True, index=True, nullable=False
    )
    inference_history: Mapped["InferenceHistory"] = relationship(
        back_populates="inference_history_classification"
    )

    __table_args__ = (
        CheckConstraint("prediction IN (0, 1)", name="ih_classification_prediction_check"),
        CheckConstraint(
            "ground_truth IS NULL OR ground_truth IN (0, 1)",
            name="ih_classification_ground_truth_check",
        ),
    )
