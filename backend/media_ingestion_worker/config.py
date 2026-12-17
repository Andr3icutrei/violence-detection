from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    rabbitmq_url: str = "amqp://guest:guest@rabbitmq:5672/"
    rabbitmq_exchange: str = "violens.events"
    rabbitmq_queue: str = "media.ingest"
    rabbitmq_prefetch_count: int = 2

    account_id: str = ""
    access_key: str = ""
    secret_aws_key: str = ""
    bucket_name_datasets: str = ""
    bucket_name_models: str = ""


@lru_cache()
def get_settings() -> Settings:
    return Settings()
