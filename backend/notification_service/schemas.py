from typing import Annotated, Literal, Union
from pydantic import BaseModel, EmailStr, Field


class UserRegisteredPayload(BaseModel):
    event_type: Literal["user.registered"]
    to_email: EmailStr
    verification_link: str = Field(min_length=1)


class PasswordResetRequestedPayload(BaseModel):
    event_type: Literal["user.password_reset_requested"]
    to_email: EmailStr
    reset_password_link: str = Field(min_length=1)


class UserBannedPayload(BaseModel):
    event_type: Literal["user.banned"]
    to_email: EmailStr
    reason: str


class DatasetApprovedPayload(BaseModel):
    event_type: Literal["dataset.approved"]
    to_email: EmailStr
    dataset_name: str
    comment: str = ""


class DatasetRejectedPayload(BaseModel):
    event_type: Literal["dataset.rejected"]
    to_email: EmailStr
    dataset_name: str
    comment: str = ""


EmailEventPayload = Annotated[
    Union[
        UserRegisteredPayload,
        PasswordResetRequestedPayload,
        UserBannedPayload,
        DatasetApprovedPayload,
        DatasetRejectedPayload,
    ],
    Field(discriminator="event_type"),
]
