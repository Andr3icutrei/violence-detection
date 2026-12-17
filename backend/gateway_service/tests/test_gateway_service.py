import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

_SERVICE_DIR = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _SERVICE_DIR.parent
for _p in (_SERVICE_DIR, _BACKEND_DIR / "violens_auth"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from main import _resolve_upstream, health  # noqa: E402
from violens_auth.internal_jwt import AUD_IDENTITY, AUD_VIOLENS  # noqa: E402


def test_health_endpoint():
    assert health() == {"status": "ok", "service": "gateway_service"}


def test_internal_paths_are_blocked():
    with pytest.raises(HTTPException) as exc:
        _resolve_upstream("internal/credits/reserve")
    assert exc.value.status_code == 404


def test_routing_resolution():
    _, aud_id = _resolve_upstream("identity/users/1")
    _, aud_v = _resolve_upstream("videos/get_videos_paged")
    assert aud_id == AUD_IDENTITY
    assert aud_v == AUD_VIOLENS
