from datetime import datetime
from typing import List, Optional, TYPE_CHECKING

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    TypeDecorator,
    func,
    text,
)
from sqlalchemy.orm import mapped_column, Mapped, relationship

from core.database import Base
from .dataset_status import DatasetStatus

if TYPE_CHECKING:
    from .inference_model import InferenceModel
    from .video import Video
    from .user import User


class DatasetStatusIntType(TypeDecorator):
    impl = Integer
    cache_ok = True

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if isinstance(value, DatasetStatus):
            return int(value.value)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
        raise ValueError(f"Invalid Action value: {value}")

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        return DatasetStatus(int(value))


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    deleted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True, index=True)
    is_official: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default=text("true"))
    status: Mapped[DatasetStatus] = mapped_column(
        DatasetStatusIntType(), nullable=False, server_default=text("10"), index=True
    )
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    inference_model_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("inference_models.id", ondelete="SET NULL"), nullable=True, index=True
    )
    inference_model: Mapped[Optional["InferenceModel"]] = relationship(back_populates="datasets")

    created_by_user_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    created_by_user: Mapped[Optional["User"]] = relationship(back_populates="datasets_created")

    videos: Mapped[List["Video"]] = relationship(back_populates="dataset")

    __table_args__ = (
        CheckConstraint("status IN (10, 20, 30)", name="datasets_status_check"),
        CheckConstraint("inference_model_id <> 0", name="datasets_inference_model_id_check"),
        CheckConstraint("length(trim(name)) > 0", name="datasets_name_nonempty_check"),
        Index(
            "uq_datasets_name_active",
            "name",
            unique=True,
            postgresql_where=text("deleted_at IS NULL"),
        ),
    )
