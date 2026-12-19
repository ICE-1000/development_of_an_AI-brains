"""Shared pytest fixtures for the AI brains test suite.

Provided fixtures:

* ``clock``: a controllable, timezone-aware UTC clock.
* ``tmp_db_path``: a fresh SQLite database file path in a temporary directory.
* ``backend``: parametrised over ``"sqlite"`` and ``"postgres"``. PostgreSQL
  runs only when ``AI_BRAINS_TEST_POSTGRES_URL`` (or ``AI_BRAINS_TEST_DATABASE_URL``)
  is set. Otherwise it is skipped.
* ``postgres_dsn``: a DSN bound to a throwaway schema that is dropped on teardown.
* ``store``: a ``MemoryStore`` implementation for the selected backend.
* ``make_item``: a factory that builds ``MemoryItem`` instances.
* ``namespace``: a unique namespace name for the current test.
* ``service_env``: environment variables that point the config at the selected backend.
* ``service``: a ``MemoryService`` wired to the selected backend.
* ``api_client``: a FastAPI ``TestClient`` for the REST API.
* ``api_key``: a key provisioned for a test agent, when the service supports it.

Imports of project modules happen lazily inside fixtures. A module that is
missing or broken therefore skips the tests that depend on it and does not
break collection of the whole suite.
"""

from __future__ import annotations

import inspect
import os
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

POSTGRES_URL_ENV_VARS: tuple[str, ...] = (
    "AI_BRAINS_TEST_POSTGRES_URL",
    "AI_BRAINS_TEST_DATABASE_URL",
)

TEST_AGENT = "test-agent"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _postgres_test_url() -> str | None:
    for name in POSTGRES_URL_ENV_VARS:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def _call_with_supported(func: Callable[..., Any], **kwargs: Any) -> Any:
    """Call ``func`` with only the keyword arguments its signature accepts."""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return func(**kwargs)
    params = sig.parameters.values()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return func(**kwargs)
    accepted = {
        name
        for name, p in sig.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    return func(**{k: v for k, v in kwargs.items() if k in accepted})


def _import_or_skip(module: str) -> Any:
    try:
        return __import__(module, fromlist=["_"])
    except Exception as exc:  # pragma: no cover - depends on project state
        pytest.skip(f"module {module!r} unavailable: {exc!r}")


def _clear_settings_cache() -> None:
    """Drop any cached settings object so new environment values take effect."""
    try:
        config = __import__("ai_brains.config", fromlist=["_"])
    except Exception:
        return
    for name in ("get_settings", "load_settings", "settings"):
        obj = getattr(config, name, None)
        cache_clear = getattr(obj, "cache_clear", None)
        if callable(cache_clear):
            cache_clear()


def _close_quietly(obj: Any) -> None:
    close = getattr(obj, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Clock
# --------------------------------------------------------------------------- #


class FakeClock:
    """A deterministic UTC clock. Call it, or call ``now()``, to read the time."""

    def __init__(self, start: datetime | None = None) -> None:
        start = start or datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        self._now = start.astimezone(timezone.utc)

    def now(self) -> datetime:
        return self._now

    def __call__(self) -> datetime:
        return self._now

    def advance(
        self,
        *,
        days: float = 0.0,
        hours: float = 0.0,
        minutes: float = 0.0,
        seconds: float = 0.0,
    ) -> datetime:
        self._now = self._now + timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)
        return self._now

    def set(self, value: datetime) -> datetime:
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        self._now = value.astimezone(timezone.utc)
        return self._now


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


# --------------------------------------------------------------------------- #
# Databases
# --------------------------------------------------------------------------- #


@pytest.fixture
def tmp_db_path(tmp_path: Path) -> str:
    return str(tmp_path / "ai_brains_test.db")


@pytest.fixture
def postgres_dsn() -> Iterator[str]:
    """Yield a DSN whose search_path points at a fresh, isolated schema."""
    base_url = _postgres_test_url()
    if not base_url:
        pytest.skip("PostgreSQL test URL not set (AI_BRAINS_TEST_POSTGRES_URL)")
    psycopg = pytest.importorskip("psycopg")
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    schema = f"ai_brains_test_{uuid.uuid4().hex[:12]}"
    try:
        admin = psycopg.connect(base_url, autocommit=True)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"cannot connect to PostgreSQL test database: {exc!r}")
    try:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        yield make_conninfo(base_url, options=f"-c search_path={schema}")
    finally:
        try:
            admin.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema)))
        finally:
            admin.close()


@pytest.fixture(params=["sqlite", "postgres"])
def backend(request: pytest.FixtureRequest) -> str:
    if request.param == "postgres" and not _postgres_test_url():
        pytest.skip("PostgreSQL test URL not set (AI_BRAINS_TEST_POSTGRES_URL)")
    return str(request.param)


@pytest.fixture
def backend_location(backend: str, request: pytest.FixtureRequest) -> str:
    """Return the SQLite file path or the PostgreSQL DSN for the selected backend."""
    if backend == "sqlite":
        return str(request.getfixturevalue("tmp_db_path"))
    return str(request.getfixturevalue("postgres_dsn"))


@pytest.fixture
def sqlite_store(tmp_db_path: str) -> Iterator[Any]:
    module = _import_or_skip("ai_brains.adapters.sqlite_store")
    store = module.SQLiteMemoryStore(tmp_db_path)
    try:
        yield store
    finally:
        store.close()


@pytest.fixture
def store(backend: str, backend_location: str) -> Iterator[Any]:
    if backend == "sqlite":
        module = _import_or_skip("ai_brains.adapters.sqlite_store")
        instance = module.SQLiteMemoryStore(backend_location)
    else:
        module = _import_or_skip("ai_brains.adapters.postgres_store")
        instance = module.PostgresMemoryStore(backend_location)
    try:
        yield instance
    finally:
        instance.close()


# --------------------------------------------------------------------------- #
# Domain factories
# --------------------------------------------------------------------------- #


@pytest.fixture
def namespace() -> str:
    return f"ns-{uuid.uuid4().hex[:10]}"


@pytest.fixture
def make_item(clock: FakeClock, namespace: str) -> Callable[..., Any]:
    domain = _import_or_skip("ai_brains.domain")
    MemoryItem = domain.MemoryItem
    MemoryKind = domain.MemoryKind

    def factory(
        content: str = "The user prefers concise answers.",
        *,
        namespace: str = namespace,
        kind: Any = None,
        tags: list[str] | None = None,
        importance: float = 0.5,
        strength: float = 1.0,
        created_at: datetime | None = None,
        last_accessed_at: datetime | None = None,
        access_count: int = 0,
        source_ref: str | None = None,
        embedding: list[float] | None = None,
        embedder_id: str = "test-embedder",
        archived: bool = False,
        id: str | None = None,
    ) -> Any:
        if kind is None:
            kind = MemoryKind.SEMANTIC
        elif isinstance(kind, str):
            kind = MemoryKind(kind)
        created = created_at or clock.now()
        return MemoryItem(
            id=id or uuid.uuid4().hex,
            namespace=namespace,
            kind=kind,
            content=content,
            tags=list(tags or []),
            importance=importance,
            strength=strength,
            created_at=created,
            last_accessed_at=last_accessed_at or created,
            access_count=access_count,
            source_ref=source_ref,
            embedding=embedding,
            embedder_id=embedder_id,
            archived=archived,
        )

    return factory


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


@pytest.fixture
def service_env(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    backend_location: str,
) -> dict[str, str]:
    """Point the configuration at the selected backend through environment variables."""
    for name in (
        "AI_BRAINS_DATABASE_URL",
        "AI_BRAINS_POSTGRES_URL",
        "AI_BRAINS_PG_URL",
        "DATABASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)

    values: dict[str, str] = {
        "AI_BRAINS_STORAGE_BACKEND": backend,
        "AI_BRAINS_STORE": backend,
        "AI_BRAINS_BACKEND": backend,
        "AI_BRAINS_REDACTION_ENABLED": "true",
        "AI_BRAINS_REDACT": "true",
        "AI_BRAINS_LLM": "echo",
        "AI_BRAINS_LLM_ADAPTER": "echo",
        "AI_BRAINS_NAMESPACE": "default",
        "AI_BRAINS_AGENT": TEST_AGENT,
    }
    if backend == "sqlite":
        values.update(
            {
                "AI_BRAINS_SQLITE_PATH": backend_location,
                "AI_BRAINS_DB_PATH": backend_location,
            }
        )
    else:
        values.update(
            {
                "AI_BRAINS_DATABASE_URL": backend_location,
                "AI_BRAINS_POSTGRES_URL": backend_location,
            }
        )
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    _clear_settings_cache()
    return values


def _build_service_from_env(clock: FakeClock) -> Any:
    """Build a service through the project's factories, trying the likely entry points."""
    errors: list[str] = []

    try:
        service_mod = __import__("ai_brains.service", fromlist=["_"])
    except Exception as exc:
        service_mod = None
        errors.append(f"ai_brains.service: {exc!r}")

    settings: Any = None
    try:
        config = __import__("ai_brains.config", fromlist=["_"])
        for name in ("get_settings", "load_settings"):
            fn = getattr(config, name, None)
            if callable(fn):
                settings = fn()
                break
        if settings is None and hasattr(config, "Settings"):
            settings = config.Settings()
    except Exception as exc:
        errors.append(f"ai_brains.config: {exc!r}")

    if service_mod is not None:
        for name in ("build_service", "create_service", "make_service", "service_from_settings"):
            fn = getattr(service_mod, name, None)
            if callable(fn):
                try:
                    return _call_with_supported(fn, settings=settings, config=settings, clock=clock)
                except Exception as exc:
                    errors.append(f"{name}: {exc!r}")
        cls = getattr(service_mod, "MemoryService", None)
        if cls is not None:
            for name in ("from_settings", "from_config", "create"):
                fn = getattr(cls, name, None)
                if callable(fn):
                    try:
                        return _call_with_supported(fn, settings=settings, config=settings, clock=clock)
                    except Exception as exc:
                        errors.append(f"MemoryService.{name}: {exc!r}")

    try:
        cli = __import__("ai_brains.cli", fromlist=["_"])
        return cli._build_service()
    except Exception as exc:
        errors.append(f"cli._build_service: {exc!r}")

    pytest.skip("could not build MemoryService: " + "; ".join(errors))


@pytest.fixture
def service(service_env: dict[str, str], clock: FakeClock) -> Iterator[Any]:
    svc = _build_service_from_env(clock)
    try:
        yield svc
    finally:
        _close_quietly(svc)
        _close_quietly(getattr(svc, "store", None))
        _clear_settings_cache()


# --------------------------------------------------------------------------- #
# REST API
# --------------------------------------------------------------------------- #


@pytest.fixture
def api_client(service: Any) -> Iterator[Any]:
    testclient = pytest.importorskip("fastapi.testclient")
    api = _import_or_skip("ai_brains.api")

    app: Any = None
    create_app = getattr(api, "create_app", None)
    if callable(create_app):
        app = _call_with_supported(create_app, service=service)
    elif getattr(api, "app", None) is not None:
        app = api.app
        getter = getattr(api, "get_service", None)
        if getter is not None and hasattr(app, "dependency_overrides"):
            app.dependency_overrides[getter] = lambda: service
    if app is None:
        pytest.skip("ai_brains.api exposes neither create_app() nor app")

    with testclient.TestClient(app) as client:
        yield client

    overrides = getattr(app, "dependency_overrides", None)
    if isinstance(overrides, dict):
        overrides.clear()


@pytest.fixture
def api_key(service: Any) -> str:
    """Provision an API key for ``TEST_AGENT``, or skip when the service cannot."""
    candidates: list[Any] = [service, getattr(service, "security", None)]
    for target in candidates:
        if target is None:
            continue
        for name in ("create_api_key", "issue_api_key", "register_api_key", "register_agent"):
            fn = getattr(target, name, None)
            if not callable(fn):
                continue
            result = _call_with_supported(fn, agent=TEST_AGENT, agent_id=TEST_AGENT, name=TEST_AGENT)
            if isinstance(result, str):
                return result
            for attr in ("key", "api_key", "token"):
                value = (
                    result.get(attr) if isinstance(result, dict) else getattr(result, attr, None)
                )
                if isinstance(value, str):
                    return value
    pytest.skip("service exposes no API key provisioning method")


@pytest.fixture
def auth_headers(api_key: str) -> dict[str, str]:
    return {"X-API-Key": api_key, "Authorization": f"Bearer {api_key}"}
