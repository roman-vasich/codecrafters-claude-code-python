import logging
import sys
from typing import Literal

import structlog
from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class LogSettings(BaseSettings):
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["json", "console"] = "console"
    log_console_stream: Literal["stdout", "stderr"] = "stderr"

    model_config = SettingsConfigDict(env_prefix="LOG_")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_nested_delimiter="__", env_file=".env", extra="ignore"
    )
    base_model: str = Field(
        validation_alias=AliasChoices("BASE_MODEL", "OPENROUTER_BASE_MODEL"),
        default="anthropic/claude-haiku-4.5",
    )
    base_url: str = Field(
        validation_alias=AliasChoices("BASE_URL", "OPENROUTER_BASE_URL"),
        default="https://openrouter.ai/api/v1",
    )
    api_key: SecretStr = Field(
        validation_alias=AliasChoices("API_KEY", "OPENROUTER_API_KEY")
    )
    log_settings: LogSettings = Field(default_factory=LogSettings)

    def configure_logging(self) -> None:
        """configure_logging sets up struct logger basedo on the parser log_settings"""
        settings = self.log_settings

        # Shared processors for both structlog and standard library logging
        shared_processors: list[structlog.types.Processor] = [
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
        ]

        # Choose renderer based on Pydantic settings
        if settings.log_format == "json":
            renderer = structlog.processors.JSONRenderer()
        else:
            renderer = structlog.dev.ConsoleRenderer(colors=True)

        structlog.configure(
            processors=shared_processors
            + [
                structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
            ],
            logger_factory=structlog.stdlib.LoggerFactory(),
            wrapper_class=structlog.stdlib.BoundLogger,
            cache_logger_on_first_use=True,
        )

        # Route standard library logs (e.g., uvicorn, sqlalchemy) through structlog
        formatter = structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared_processors,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                renderer,
            ],
        )

        # TODO: Move into dedicated module
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        stream = sys.stdout
        if settings.log_console_stream == "stderr":
            stream = sys.stderr

        handler = logging.StreamHandler(stream)
        handler.setFormatter(formatter)

        root_logger = logging.getLogger()
        root_logger.handlers.clear()
        root_logger.addHandler(handler)
        root_logger.setLevel(settings.log_level)
