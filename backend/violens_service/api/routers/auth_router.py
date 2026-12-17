from fastapi import APIRouter, status, Depends, Response

from api.dependencies import get_auth_service
from api.dependencies.rate_limiter import rate_limit
from models.user import User
from schemas.auth_schema import LoginRequestDto, LogoutResponseDto, TokenSchema
from schemas.users_schema import UserResponseDto
from services.auth_service import AuthService, get_current_user
from violens_auth.cookies import clear_auth_cookie, set_auth_cookie
from violens_auth.jwt import create_access_token

router = APIRouter(
    prefix="/auth",
    tags=["Authentication"]
)


def _build_token_payload(user: User) -> dict:
    return {
        "sub": str(user.id),
        "email": user.email,
        "is_admin": user.is_admin,
    }


@router.post(
    "/login",
    response_model=UserResponseDto,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit("auth_login"))],
)
async def login(
    login_dto: LoginRequestDto,
    response: Response,
    auth_service: AuthService = Depends(get_auth_service)
):
    user: User = await auth_service.login(login_dto.email, login_dto.password)
    set_auth_cookie(response, create_access_token(_build_token_payload(user)))
    return user


@router.post(
    "/google-login",
    response_model=UserResponseDto,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit("auth_google_login"))],
)
async def login_google(
    data: TokenSchema,
    response: Response,
    auth_service: AuthService = Depends(get_auth_service)
):
    user: User = await auth_service.login_google(data)
    set_auth_cookie(response, create_access_token(_build_token_payload(user)))
    return user


@router.post("/logout", response_model=LogoutResponseDto, status_code=status.HTTP_200_OK)
async def logout(
    response: Response,
    user: User = Depends(get_current_user)
):
    clear_auth_cookie(response)
    return {"message": "Logout successful."}


@router.get("/me", response_model=UserResponseDto, status_code=status.HTTP_200_OK)
async def get_current_logged_user(
    user: User = Depends(get_current_user)
):
    return user
