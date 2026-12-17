from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

from violens_auth.env import MissingConfigurationError
from violens_auth.jwt import DEFAULT_ACCESS_TOKEN_TTL_SECONDS, DEFAULT_JWT_ALGORITHM


class Settings(BaseSettings):
    """Typed view over `violens_service/.env`.

    Field names map 1:1 onto their upper-case environment variable
    (`classification_service_url` <- `CLASSIFICATION_SERVICE_URL`).

    Everything carries a default so importing the app never fails on a missing
    variable; the places that genuinely cannot work without a value (the database
    URL, the JWT secrets) still raise at the point of use.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- database -------------------------------------------------------------
    database_url: str = ""
    migration_url: str = ""

    # --- session / auth -------------------------------------------------------
    secret_jwt_key: str = ""
    secret_jwt_email: str = ""
    secret_jwt_reset_password: str = ""
    jwt_algorithm: str = DEFAULT_JWT_ALGORITHM
    access_token_ttl_seconds: int = DEFAULT_ACCESS_TOKEN_TTL_SECONDS
    access_token_cookie_samesite: str = "none"
    access_token_cookie_secure: bool = True
    access_token_cookie_domain: str = ""
    google_auth_client_id: str = ""

    # --- http surface ---------------------------------------------------------
    cors_allow_origins: str = "https://localhost:4200"

    # --- downstream services --------------------------------------------------
    classification_service_url: str = ""
    people_tracking_service_url: str = ""
    inference_http_timeout_seconds: float = 500.0
    classification_request_timeout_seconds: float = 500.0
    #: The backend services speak HTTPS to each other with self-signed certificates on
    #: the private `violens_net` bridge, so verification is off by default. Phase 4 of
    #: the gateway/identity split drops internal TLS entirely.
    internal_http_verify: bool = False

    # --- identity service (not deployed yet; see REFACTOR_PLAN.md Phase 1) -----
    identity_service_url: str = ""
    internal_key: str = ""

    # --- credits --------------------------------------------------------------
    default_credits: int = 0

    # --- messaging (RabbitMQ) -------------------------------------------------
    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/"
    rabbitmq_exchange: str = "violens.events"

    # --- redis (Pub/Sub WebSockets & rate limiting) ---------------------------
    redis_url: str = "redis://localhost:6379/0"
    rate_limit_enabled: bool = True
    auth_rate_limit_requests: int = 10
    auth_rate_limit_window_seconds: int = 60

    @property
    def cors_allow_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_allow_origins.split(",") if origin.strip()]

    def require(self, field: str) -> str:
        """Read a setting that has no usable default, raising if it was never configured.

        Fields default to `""` so that importing the app never fails; call sites that
        genuinely cannot proceed without a value go through here instead.
        """
        value = getattr(self, field)
        if not value:
            raise MissingConfigurationError(field.upper())
        return value


@lru_cache()
def get_settings() -> Settings:
    return Settings()
