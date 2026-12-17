import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# `violens_service` imports without a package prefix (`from services... import ...`) and
# now also depends on the sibling `violens_auth` package. Both are put on the path here so
# the suite runs identically from the repo root (CI) and from inside the service directory.
_SERVICE_DIR = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _SERVICE_DIR.parent
for _path in (_SERVICE_DIR, _BACKEND_DIR / "violens_auth"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# Must precede the `tests.fakes` import below: it pulls in `models` -> `core.database`,
# which builds the engine at import time. Keep in sync with what `import main` requires —
# the session cookie is Ed25519 now, so the suite installs a throwaway keypair rather
# than a shared secret (see tests/keys.py).
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://user:pass@localhost/db")
os.environ.setdefault("MAIL_USERNAME", "test@example.com")
os.environ.setdefault("MAIL_PASSWORD", "password")
os.environ.setdefault("SECRET_JWT_EMAIL", "test-email-secret")
os.environ.setdefault("SECRET_JWT_RESET_PASSWORD", "test-reset-secret")
os.environ.setdefault("JWT_ALGORITHM", "HS256")
os.environ.setdefault("RATE_LIMIT_ENABLED", "false")

from tests.keys import install as _install_test_keys  # noqa: E402

_install_test_keys()

from tests.fakes import (  # noqa: E402
    FakeAuthService,
    FakeCreditsService,
    FakeDatasetsService,
    FakeInferenceActionsService,
    FakeInferenceHistoryService,
    FakeUsersService,
    FakeVideosService,
    make_user,
)


@pytest.fixture(autouse=True)
def reset_settings_cache():
    """`get_settings()` is cached, so a test that changes the environment must not
    leak its Settings instance into the next one."""
    from core.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture()
def app():
    from main import app as fastapi_app
    from api.dependencies import (
        get_auth_service,
        get_credits_service,
        get_datasets_service,
        get_inference_actions_service,
        get_inference_history_service,
        get_users_service,
        get_videos_service,
    )
    from services.auth_service import get_current_admin_user, get_current_user

    fastapi_app.dependency_overrides[get_auth_service] = lambda: FakeAuthService()
    fastapi_app.dependency_overrides[get_credits_service] = lambda: FakeCreditsService()
    fastapi_app.dependency_overrides[get_datasets_service] = lambda: FakeDatasetsService()
    fastapi_app.dependency_overrides[get_inference_actions_service] = lambda: FakeInferenceActionsService()
    fastapi_app.dependency_overrides[get_inference_history_service] = lambda: FakeInferenceHistoryService()
    fastapi_app.dependency_overrides[get_users_service] = lambda: FakeUsersService()
    fastapi_app.dependency_overrides[get_videos_service] = lambda: FakeVideosService()
    fastapi_app.dependency_overrides[get_current_user] = lambda: make_user()
    fastapi_app.dependency_overrides[get_current_admin_user] = lambda: make_user(is_admin=True)

    yield fastapi_app
    fastapi_app.dependency_overrides.clear()


@pytest.fixture()
def client(app):
    with TestClient(app) as client_instance:
        yield client_instance
