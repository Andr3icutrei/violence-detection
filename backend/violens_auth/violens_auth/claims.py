from pydantic import BaseModel, ConfigDict


class SessionClaims(BaseModel):
    """The payload of the `access_token` cookie JWT."""

    model_config = ConfigDict(extra="ignore")

    sub: str
    email: str
    is_admin: bool = False
    exp: int | None = None

    @property
    def user_id(self) -> int:
        return int(self.sub)


class InternalIdentity(BaseModel):
    """The caller identity a service receives from the gateway on an internal hop."""

    model_config = ConfigDict(extra="ignore")

    user_id: int
    email: str
    is_admin: bool = False


__all__ = ["InternalIdentity", "SessionClaims"]
