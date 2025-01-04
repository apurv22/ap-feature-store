"""Application settings using pydantic-settings."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Feature store configuration loaded from environment variables."""

    postgres_url: str = (
        "postgresql://featurestore:featurestore@localhost:5432/featurestore"
    )
    redis_url: str = "redis://localhost:6379/0"
    s3_bucket: str = "ap-feature-store-snapshots"
    s3_region: str = "us-east-1"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    log_level: str = "INFO"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
