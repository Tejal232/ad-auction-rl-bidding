"""Environment-driven settings. Plain pydantic v2, no pydantic-settings dependency."""

from __future__ import annotations

import os

from pydantic import BaseModel, Field

_PREFIX = "PACING_"


class Settings(BaseModel):
    """Runtime configuration for the pacing service and batch jobs."""

    data_dir: str = "./data"
    model_dir: str = "./models"
    seed: int = 0
    log_level: str = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    model_version: str = "v0.1.0-tabular"
    hours_per_day: int = Field(default=24, ge=1, le=48)
    default_budget: float = Field(default=200.0, gt=0.0)

    @classmethod
    def from_env(cls) -> Settings:
        """Build from PACING_* environment variables; unset fields keep defaults."""
        kwargs: dict[str, str] = {}
        for name in cls.model_fields:
            env_value = os.environ.get(f"{_PREFIX}{name.upper()}")
            if env_value is not None:
                kwargs[name] = env_value
        return cls(**kwargs)
