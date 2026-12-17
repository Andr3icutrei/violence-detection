from pydantic import BaseModel, EmailStr, ConfigDict, Field
from typing import Optional, List


class UserBase(BaseModel):
    email: EmailStr
    credits: int = 0
    is_active: bool = True
    is_admin: bool = False
    is_banned: bool = False
    ban_reason: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)

class CreateUserDto(BaseModel):
    """Public self-registration payload.

    Deliberately *not* a `UserBase`: registration must never let the client choose
    `is_admin`, `credits`, `is_active` or the ban fields. Anything else the caller
    sends is ignored.
    """

    email: EmailStr
    password: str = Field(min_length=1, max_length=72)

    model_config = ConfigDict(extra="ignore")

class UpdateUserDto(UserBase):
    email: Optional[EmailStr] = None
    password: Optional[str] = Field(default=None, min_length=1, max_length=72)
    is_active: Optional[bool] = None
    is_admin: Optional[bool] = None
    credits: Optional[int] = None

class UserResponseDto(UserBase):
    id: int
    credits_used: Optional[int] = None
    class Config:
        from_attributes = True

class TopbarInformationDto(BaseModel):
    email: EmailStr
    credits: int
    nameInitials: str

class UserBanRequestDto(BaseModel):
    ban_reason: str

class ResetPasswordRequestDto(BaseModel):
    token: str = Field(min_length=1)
    new_password: str = Field(..., alias="newPassword", min_length=1, max_length=72)

    model_config = ConfigDict(populate_by_name=True)

class UsersStatsResponseDto(BaseModel):
    active_users: int
    inactive_users: int
    banned_users: int
    most_active_users: List[UserResponseDto]