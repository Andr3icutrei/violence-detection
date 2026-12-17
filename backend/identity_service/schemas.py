from typing import List, Optional
from pydantic import BaseModel, Field


class ReserveCreditsRequestDto(BaseModel):
    user_id: int
    action_id: int
    idempotency_key: str = Field(min_length=1, max_length=255)


class ReserveCreditsResponseDto(BaseModel):
    reservation_id: str
    user_id: int
    action_id: int
    amount: int
    status: str
    remaining_credits: int


class CommitCreditsRequestDto(BaseModel):
    reservation_id: str
    external_ref: Optional[str] = None


class ReleaseCreditsRequestDto(BaseModel):
    reservation_id: str


class ReservationStatusResponseDto(BaseModel):
    reservation_id: str
    status: str


class UserIdentityDto(BaseModel):
    id: int
    email: str
    credits: int
    is_admin: bool
    is_active: bool
    is_banned: bool


class BatchUsersRequestDto(BaseModel):
    user_ids: List[int]


class DefaultCreditsSettingDto(BaseModel):
    default_credits: int = Field(ge=0)
