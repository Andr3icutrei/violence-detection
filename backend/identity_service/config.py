from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    database_url: str = "postgresql+asyncpg://identity:identity@identity-db:5432/identity"
    default_credits: int = 100
    credit_reservation_ttl_seconds: int = 900
    credit_sweeper_interval_minutes: int = 5
    rabbitmq_url: str = "amqp://guest:guest@rabbitmq:5672/"
    rabbitmq_exchange: str = "violens.events"


@lru_cache()
def get_settings() -> Settings:
    return Settings()
