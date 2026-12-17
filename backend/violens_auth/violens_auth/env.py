import os
from functools import lru_cache

from dotenv import load_dotenv


@lru_cache()
def _load_env_once() -> None:
    load_dotenv()


def get_env(name: str, default: str | None = None) -> str | None:
    """Read an environment variable, loading the process `.env` file on first use.

    Deliberately reads `os.environ` on every call rather than caching a settings
    object: tests (and the reset-password flow) rely on being able to change a
    variable between calls.
    """
    _load_env_once()
    return os.getenv(name, default)


def require_env(name: str) -> str:
    value = get_env(name)
    if not value:
        raise MissingConfigurationError(name)
    return value


def get_env_int(name: str, default: int) -> int:
    raw = get_env(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable '{name}' must be an integer.") from exc


def get_env_bool(name: str, default: bool) -> bool:
    raw = get_env(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class MissingConfigurationError(RuntimeError):
    """Raised when a required secret or setting is absent from the environment."""

    def __init__(self, name: str) -> None:
        self.name = name
        super().__init__(
            f"Environment variable '{name}' is not set. Refusing to fall back to a "
            "default value for a security-critical setting."
        )
