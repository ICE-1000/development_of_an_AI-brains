"""Configuration for AI brains.

Settings are loaded from environment variables prefixed with ``AI_BRAINS_``
and from an optional ``.env`` file in the working directory. Every value has
a safe offline default, so the library, CLI and API run with no
configuration. The defaults are a local SQLite file, the deterministic
hashing embedder, the echo LLM adapter and PII redaction turned on.

Storage backend selection (FR10)
--------------------------------
* ``AI_BRAINS_STORAGE_BACKEND=sqlite`` always uses ``AI_BRAINS_SQLITE_PATH``.
* ``AI_BRAINS_STORAGE_BACKEND=postgres`` requires ``AI_BRAINS_POSTGRES_URL``.
  ``AI_BRAINS_DATABASE_URL`` and ``DATABASE_URL`` are accepted as aliases.
* ``AI_BRAINS_STORAGE_BACKEND=auto`` is the default. It uses PostgreSQL when a
  URL is configured and SQLite otherwise.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = [
    "Settings",
    "StorageBackend",
    "get_settings",
    "load_settings",
    "reset_settings_cache",
]

StorageBackend = Literal["sqlite", "postgres"]

_POSTGRES_SCHEMES = {
    "postgres",
    "postgresql",
    "postgresql+psycopg",
    "postgresql+psycopg2",
    "postgresql+asyncpg",
}


def _normalise_postgres_url(url: str) -> str:
    """Return a libpq-compatible ``postgresql://`` URL."""
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in _POSTGRES_SCHEMES:
        raise ValueError(
            f"unsupported PostgreSQL URL scheme {parts.scheme!r}; "
            "expected a URL starting with postgresql:// or postgres://"
        )
    return urlunsplit(("postgresql",) + tuple(parts[1:]))  # type: ignore[arg-type]


def _mask_url_password(url: str) -> str:
    """Hide the password component of a URL for logs and diagnostics."""
    parts = urlsplit(url)
    if parts.password is None:
        return url
    user = parts.username or ""
    host = parts.hostname or ""
    port = f":{parts.port}" if parts.port else ""
    netloc = f"{user}:***@{host}{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


class Settings(BaseSettings):
    """Runtime settings for every AI brains component."""

    model_config = SettingsConfigDict(
        env_prefix="AI_BRAINS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
        validate_default=True,
    )

    # ------------------------------------------------------------------ storage
    storage_backend: Literal["auto", "sqlite", "postgres"] = Field(
        default="auto",
        description="Store selection: 'auto', 'sqlite' or 'postgres'.",
    )
    sqlite_path: str = Field(
        default="ai_brains.db",
        description="Path of the SQLite database file. ':memory:' is allowed.",
    )
    postgres_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "AI_BRAINS_POSTGRES_URL",
            "AI_BRAINS_DATABASE_URL",
            "DATABASE_URL",
            "postgres_url",
        ),
        description="PostgreSQL connection URL, used when the backend is postgres.",
    )
    auto_migrate: bool = Field(
        default=True, description="Create or upgrade the schema on startup."
    )

    # ---------------------------------------------------------------- embedding
    embedder: Literal["hashing"] = Field(
        default="hashing", description="Embedding backend identifier."
    )
    embedding_dim: int = Field(
        default=384, ge=8, le=8192, description="Vector dimension of the embedder."
    )

    # --------------------------------------------------------------------- LLM
    llm_adapter: Literal["echo", "openai"] = Field(
        default="echo",
        description="'echo' is offline and deterministic. 'openai' targets any "
        "OpenAI-compatible HTTP endpoint.",
    )
    llm_base_url: str = Field(default="http://localhost:11434/v1")
    llm_model: str = Field(default="gpt-4o-mini")
    llm_api_key: SecretStr | None = Field(default=None)
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_extraction_enabled: bool = Field(
        default=False, description="Use the LLM adapter to extract memories on ingest."
    )

    # ------------------------------------------------------------- namespaces
    default_namespace: str = Field(default="default", min_length=1)
    default_agent: str = Field(default="local", min_length=1)

    # -------------------------------------------------------------- retrieval
    top_k: int = Field(default=8, ge=1, le=1000)
    candidate_pool: int = Field(
        default=50, ge=1, description="Candidates scored before the top-k cut."
    )
    weight_similarity: float = Field(default=0.6, ge=0.0)
    weight_recency: float = Field(default=0.2, ge=0.0)
    weight_importance: float = Field(default=0.2, ge=0.0)
    recency_half_life_hours: float = Field(default=72.0, gt=0.0)
    min_similarity: float = Field(default=0.0, ge=-1.0, le=1.0)

    # ---------------------------------------------------------------- context
    context_token_budget: int = Field(default=1024, ge=1)
    chars_per_token: float = Field(
        default=4.0, gt=0.0, description="Heuristic used by the offline token counter."
    )
    context_header: str = Field(default="Relevant memories:")

    # --------------------------------------------------------------- lifecycle
    decay_rate_per_day: float = Field(
        default=0.05, ge=0.0, le=1.0, description="Fraction of strength lost per day."
    )
    forget_threshold: float = Field(default=0.1, ge=0.0, le=1.0)
    forget_action: Literal["keep", "archive", "delete"] = Field(
        default="keep",
        description=(
            "What consolidation does with faded memories. 'keep' (default) never "
            "removes anything; 'archive' and 'delete' must be chosen explicitly."
        ),
    )
    access_reinforcement: float = Field(
        default=0.05, ge=0.0, le=1.0, description="Strength gained per retrieval."
    )
    feedback_step: float = Field(
        default=0.1, gt=0.0, le=1.0, description="Importance delta per feedback event."
    )
    default_importance: float = Field(default=0.5, ge=0.0, le=1.0)

    # ---------------------------------------------------------------- security
    redaction_enabled: bool = Field(default=True)
    audit_enabled: bool = Field(default=True)
    bootstrap_api_keys: SecretStr | None = Field(
        default=None,
        description="Optional 'key=agent,key2=agent2' pairs registered at startup.",
    )

    # ------------------------------------------------------------------ server
    api_host: str = Field(default="127.0.0.1")
    api_port: int = Field(default=8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # -------------------------------------------------------------- validators
    @field_validator("postgres_url", mode="before")
    @classmethod
    def _clean_postgres_url(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return None
            return _normalise_postgres_url(value)
        return value

    @field_validator("sqlite_path", mode="before")
    @classmethod
    def _clean_sqlite_path(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                raise ValueError("sqlite_path must not be empty")
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: Any) -> Any:
        return value.upper() if isinstance(value, str) else value

    @field_validator("storage_backend", "forget_action", "llm_adapter", "embedder", mode="before")
    @classmethod
    def _lower_choice(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip().lower()
            if value in {"none", "off"}:
                return "keep"  # forget_action spellings for "never forget"
        return value

    @model_validator(mode="after")
    def _check_consistency(self) -> Settings:
        if self.storage_backend == "postgres" and not self.postgres_url:
            raise ValueError(
                "storage_backend is 'postgres' but no PostgreSQL URL is configured; "
                "set AI_BRAINS_POSTGRES_URL (or AI_BRAINS_DATABASE_URL / DATABASE_URL)"
            )
        total = self.weight_similarity + self.weight_recency + self.weight_importance
        if total <= 0.0:
            raise ValueError("at least one retrieval weight must be greater than zero")
        return self

    # ------------------------------------------------------------- derived values
    @property
    def resolved_storage_backend(self) -> StorageBackend:
        """The concrete backend after resolving ``auto``."""
        if self.storage_backend == "sqlite":
            return "sqlite"
        if self.storage_backend == "postgres":
            return "postgres"
        return "postgres" if self.postgres_url else "sqlite"

    @property
    def sqlite_in_memory(self) -> bool:
        """Whether the SQLite database lives only in memory."""
        return self.sqlite_path == ":memory:"

    @property
    def sqlite_file(self) -> Path | None:
        """The SQLite database path, or ``None`` for an in-memory database."""
        if self.sqlite_in_memory:
            return None
        return Path(self.sqlite_path).expanduser()

    @property
    def postgres_url_masked(self) -> str | None:
        """The PostgreSQL URL with its password hidden, safe for logs."""
        if self.postgres_url is None:
            return None
        return _mask_url_password(self.postgres_url)

    @property
    def storage_target(self) -> str:
        """A log-safe description of where memories are stored."""
        if self.resolved_storage_backend == "postgres":
            return self.postgres_url_masked or ""
        return self.sqlite_path

    def api_key_map(self) -> dict[str, str]:
        """Parse ``bootstrap_api_keys`` into a ``{key: agent}`` mapping."""
        if self.bootstrap_api_keys is None:
            return {}
        raw = self.bootstrap_api_keys.get_secret_value()
        result: dict[str, str] = {}
        for chunk in raw.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            key, sep, agent = chunk.partition("=")
            key = key.strip()
            agent = agent.strip()
            if not sep or not key or not agent:
                raise ValueError(
                    "bootstrap_api_keys entries must look like 'key=agent'"
                )
            result[key] = agent
        return result


def load_settings(**overrides: Any) -> Settings:
    """Build a fresh :class:`Settings`, applying keyword overrides."""
    return Settings(**overrides)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide cached :class:`Settings` instance."""
    return Settings()


def reset_settings_cache() -> None:
    """Forget the cached settings so the next call re-reads the environment."""
    get_settings.cache_clear()
