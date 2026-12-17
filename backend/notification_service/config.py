from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- RabbitMQ -------------------------------------------------------------
    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/"
    rabbitmq_exchange: str = "violens.events"
    rabbitmq_dlx_exchange: str = "violens.dlx"
    rabbitmq_queue: str = "notifications.email"
    rabbitmq_dlq: str = "notifications.email.dlq"
    rabbitmq_prefetch_count: int = 10
    rabbitmq_max_retries: int = 3
    rabbitmq_retry_delay_seconds: float = 2.0

    # --- SMTP -----------------------------------------------------------------
    mail_username: str = ""
    mail_password: str = ""
    mail_from: str = ""
    mail_server: str = "smtp.gmail.com"
    mail_port: int = 587
    mail_starttls: bool = True
    mail_ssl_tls: bool = False
    mail_timeout_seconds: float = 30.0

    @property
    def effective_mail_from(self) -> str:
        return self.mail_from or self.mail_username


@lru_cache()
def get_settings() -> Settings:
    return Settings()
