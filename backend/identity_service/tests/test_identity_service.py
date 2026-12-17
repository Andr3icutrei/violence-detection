import sys
from pathlib import Path

_SERVICE_DIR = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _SERVICE_DIR.parent
for _p in (_SERVICE_DIR, _BACKEND_DIR / "violens_auth"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from models import ReservationStatus  # noqa: E402
from schemas import ReserveCreditsRequestDto  # noqa: E402


def test_reservation_status_values():
    assert {s.value for s in ReservationStatus} == {"HELD", "COMMITTED", "RELEASED"}


def test_reserve_credits_dto_validation():
    dto = ReserveCreditsRequestDto(user_id=1, action_id=10, idempotency_key="req-123")
    assert dto.user_id == 1
    assert dto.action_id == 10
    assert dto.idempotency_key == "req-123"
