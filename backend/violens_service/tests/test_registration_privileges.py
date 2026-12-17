"""Registration must never let the caller choose its own privileges."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

import repositories.users_repository as users_repository
from repositories.users_repository import UsersRepository
from schemas.users_schema import CreateUserDto
from tests.fakes import make_user


def run(coro):
    return asyncio.run(coro)


def test_create_user_dto_ignores_client_supplied_privileges():
    dto = CreateUserDto.model_validate(
        {
            "email": "user@example.com",
            "password": "pass",
            "is_admin": True,
            "credits": 999_999,
            "is_banned": False,
        }
    )

    assert dto.email == "user@example.com"
    assert not hasattr(dto, "is_admin")
    assert not hasattr(dto, "credits")


def test_created_user_is_never_admin(monkeypatch):
    monkeypatch.setattr(users_repository, "load_dotenv", lambda: None)
    monkeypatch.setenv("DEFAULT_CREDITS", "5")
    db = Mock()
    db.commit = AsyncMock(return_value=None)
    db.refresh = AsyncMock(return_value=None)
    repo = UsersRepository(db)

    dto = CreateUserDto.model_validate(
        {"email": "user@example.com", "password": "pass", "is_admin": True}
    )
    user = run(repo.create_user(dto, "hashed"))

    assert user.is_admin is False


@pytest.mark.parametrize("is_admin", [True, "true", 1])
def test_create_user_endpoint_drops_is_admin_before_the_service_sees_it(app, is_admin):
    from api.dependencies import get_users_service

    received: list = []

    class RecordingUsersService:
        async def create_user(self, user_create_data, conf):
            received.append(user_create_data)
            return make_user()

    app.dependency_overrides[get_users_service] = lambda: RecordingUsersService()

    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        response = client.post(
            "/users/create",
            json={"email": "user@example.com", "password": "secret", "is_admin": is_admin},
        )

    assert response.status_code == 201
    assert len(received) == 1
    assert not hasattr(received[0], "is_admin")
    assert response.json()["is_admin"] is False
