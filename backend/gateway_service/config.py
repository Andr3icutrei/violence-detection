from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    violens_service_url: str = "https://violens_service:8000"
    identity_service_url: str = "http://identity_service:8003"
    cors_allow_origins: str = "https://localhost:4200"
    internal_http_verify: bool = False
    proxy_timeout_seconds: float = 120.0
    mint_internal_jwt: bool = True

    @property
    def cors_allow_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allow_origins.split(",") if o.strip()]


@lru_cache()
def get_settings() -> Settings:
    return Settings()
