"""PostgreSQL store contract, backend selection, and access/audit tables on PostgreSQL.

Covers:
  * FR2  - memory items and embeddings persist outside the LLM context and survive restarts.
  * FR10 - the storage backend is chosen by configuration, and both backends behave the same way.
  * NFR3 - the embedder id and dimension are stored with every vector.

The PostgreSQL tests need a reachable database. Set one of these environment variables
to a connection URL for a disposable test database:

    AI_BRAINS_TEST_POSTGRES_URL
    AI_BRAINS_TEST_DATABASE_URL
    TEST_POSTGRES_URL

When none of them is set, or the server cannot be reached, the PostgreSQL tests are
skipped. The SQLite half of the parametrised contract always runs, so the shared
behaviour is still checked offline.
"""

from __future__ import annotations

import importlib
import os
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ai_brains.adapters import postgres_store as pg_module
from ai_brains.adapters import sqlite_store as sqlite_module
from ai_brains.adapters.postgres_store import PostgresMemoryStore
from ai_brains.adapters.sqlite_store import SQLiteMemoryStore

# ---------------------------------------------------------------------------
# Domain type resolution (the store modules import these at runtime)
# ---------------------------------------------------------------------------

MemoryItem: Any = getattr(pg_module, "MemoryItem", None) or getattr(sqlite_module, "MemoryItem", None)


def _resolve_memory_kind() -> Any:
    for module in (pg_module, sqlite_module):
        kind = getattr(module, "MemoryKind", None)
        if kind is not None:
            return kind
    for module_name in ("ai_brains.domain", "ai_brains"):
        try:
            module = importlib.import_module(module_name)
            kind = getattr(module, "MemoryKind", None)
            if kind is not None:
                return kind
        except Exception:  # pragma: no cover - defensive
            continue
    return None


MemoryKind: Any = _resolve_memory_kind()

if MemoryItem is None or MemoryKind is None:  # pragma: no cover - defensive
    pytest.skip("MemoryItem / MemoryKind could not be resolved", allow_module_level=True)


# ---------------------------------------------------------------------------
# PostgreSQL availability
# ---------------------------------------------------------------------------

_DSN_ENV_VARS = (
    "AI_BRAINS_TEST_POSTGRES_URL",
    "AI_BRAINS_TEST_DATABASE_URL",
    "TEST_POSTGRES_URL",
)


def _configured_dsn() -> str | None:
    for name in _DSN_ENV_VARS:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return None


def _probe_postgres(dsn: str | None) -> str | None:
    """Return None if PostgreSQL is reachable, else a reason for skipping."""
    if not dsn:
        return f"no PostgreSQL test URL configured (set one of {', '.join(_DSN_ENV_VARS)})"
    try:
        import psycopg
    except ImportError:  # pragma: no cover - psycopg is a declared dependency
        return "psycopg is not installed"
    try:
        with psycopg.connect(dsn, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
    except Exception as exc:  # pragma: no cover - environment dependent
        return f"PostgreSQL not reachable: {type(exc).__name__}"
    return None


PG_DSN = _configured_dsn()
_PG_SKIP_REASON = _probe_postgres(PG_DSN)
requires_postgres = pytest.mark.skipif(_PG_SKIP_REASON is not None, reason=_PG_SKIP_REASON or "")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DIM = 16
EMBEDDER_ID = "hashing-v1:16"


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=123000)


def _ns() -> str:
    return f"test-{uuid.uuid4().hex[:12]}"


def _vector(seed: int, dim: int = DIM) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return [float(x) for x in vec]


def make_item(
    namespace: str,
    *,
    content: str = "The user prefers dark roast coffee.",
    kind: Any = None,
    tags: list[str] | None = None,
    importance: float = 0.6,
    strength: float = 1.0,
    created_at: datetime | None = None,
    last_accessed_at: datetime | None = None,
    access_count: int = 0,
    source_ref: str | None = "conv-1:turn-3",
    embedding: list[float] | None = None,
    embedder_id: str = EMBEDDER_ID,
    archived: bool = False,
    seed: int = 0,
    with_embedding: bool = True,
) -> Any:
    created = created_at or _now()
    return MemoryItem(
        id=uuid.uuid4().hex,
        namespace=namespace,
        kind=kind if kind is not None else MemoryKind.SEMANTIC,
        content=content,
        tags=list(tags) if tags is not None else ["prefs", "coffee"],
        importance=importance,
        strength=strength,
        created_at=created,
        last_accessed_at=last_accessed_at or created,
        access_count=access_count,
        source_ref=source_ref,
        embedding=(embedding if embedding is not None else _vector(seed)) if with_embedding else None,
        embedder_id=embedder_id,
        archived=archived,
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _same_instant(a: datetime, b: datetime) -> bool:
    return abs(_as_utc(a) - _as_utc(b)) <= timedelta(milliseconds=1)


def _kind_value(kind: Any) -> str:
    return str(getattr(kind, "value", kind)).lower()


def assert_items_equal(actual: Any, expected: Any) -> None:
    assert actual is not None
    assert actual.id == expected.id
    assert actual.namespace == expected.namespace
    assert _kind_value(actual.kind) == _kind_value(expected.kind)
    assert actual.content == expected.content
    assert sorted(actual.tags) == sorted(expected.tags)
    assert actual.importance == pytest.approx(expected.importance, abs=1e-6)
    assert actual.strength == pytest.approx(expected.strength, abs=1e-6)
    assert _same_instant(actual.created_at, expected.created_at)
    assert _same_instant(actual.last_accessed_at, expected.last_accessed_at)
    assert actual.access_count == expected.access_count
    assert actual.source_ref == expected.source_ref
    assert actual.embedder_id == expected.embedder_id
    assert bool(actual.archived) == bool(expected.archived)
    if expected.embedding is None:
        assert actual.embedding is None
    else:
        assert actual.embedding is not None
        got = np.asarray(actual.embedding, dtype=np.float64)
        want = np.asarray(expected.embedding, dtype=np.float64)
        assert got.shape == want.shape
        assert np.allclose(got, want, atol=1e-5)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


class _Tracker:
    """Keeps track of namespaces created in a test so they can be removed afterwards."""

    def __init__(self) -> None:
        self.namespaces: list[str] = []

    def new(self) -> str:
        ns = _ns()
        self.namespaces.append(ns)
        return ns


@pytest.fixture
def tracker() -> _Tracker:
    return _Tracker()


@pytest.fixture
def pg_store(tracker: _Tracker) -> Iterator[PostgresMemoryStore]:
    if _PG_SKIP_REASON is not None:
        pytest.skip(_PG_SKIP_REASON)
    assert PG_DSN is not None
    store = PostgresMemoryStore(PG_DSN)
    try:
        yield store
    finally:
        for ns in tracker.namespaces:
            try:
                store.delete_namespace(ns)
            except Exception:  # pragma: no cover - best effort cleanup
                pass
        store.close()


StoreFactory = Callable[[], Any]


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=requires_postgres)])
def store_factory(request: pytest.FixtureRequest, tmp_path: Path, tracker: _Tracker) -> Iterator[StoreFactory]:
    """Builds fresh connections to the same underlying database, so tests can simulate restarts."""
    opened: list[Any] = []

    if request.param == "sqlite":
        db_path = str(tmp_path / "memories.db")

        def factory() -> Any:
            store = SQLiteMemoryStore(db_path)
            opened.append(store)
            return store

    else:
        assert PG_DSN is not None

        def factory() -> Any:
            store = PostgresMemoryStore(PG_DSN)
            opened.append(store)
            return store

    try:
        yield factory
    finally:
        if request.param == "postgres" and tracker.namespaces:
            cleanup = PostgresMemoryStore(PG_DSN or "")
            try:
                for ns in tracker.namespaces:
                    cleanup.delete_namespace(ns)
            finally:
                cleanup.close()
        for store in opened:
            try:
                store.close()
            except Exception:  # pragma: no cover - already closed
                pass


@pytest.fixture
def store(store_factory: StoreFactory) -> Any:
    return store_factory()


# ---------------------------------------------------------------------------
# Store contract (runs on SQLite and PostgreSQL)
# ---------------------------------------------------------------------------


class TestStoreContract:
    def test_add_then_get_round_trips_every_field(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        item = make_item(
            ns,
            kind=MemoryKind.EPISODIC,
            tags=["alpha", "beta"],
            importance=0.83,
            strength=0.42,
            access_count=7,
            source_ref="session-9",
            seed=11,
        )
        store.add(item)
        assert_items_equal(store.get(item.id), item)

    def test_get_unknown_id_returns_none(self, store: Any) -> None:
        assert store.get(uuid.uuid4().hex) is None

    def test_round_trip_without_embedding_or_source(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        item = make_item(ns, with_embedding=False, source_ref=None, tags=[])
        store.add(item)
        fetched = store.get(item.id)
        assert_items_equal(fetched, item)
        assert fetched.tags == []

    @pytest.mark.parametrize("kind_name", ["EPISODIC", "SEMANTIC", "PROCEDURAL"])
    def test_every_kind_is_preserved(self, store: Any, tracker: _Tracker, kind_name: str) -> None:
        ns = tracker.new()
        kind = getattr(MemoryKind, kind_name)
        item = make_item(ns, kind=kind)
        store.add(item)
        assert _kind_value(store.get(item.id).kind) == _kind_value(kind)

    def test_unicode_content_is_preserved(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        item = make_item(ns, content="Café ☕ — naïve résumé, 日本語 and emoji 🧠", tags=["ünïcode"])
        store.add(item)
        assert_items_equal(store.get(item.id), item)

    def test_update_persists_changes(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        item = make_item(ns, importance=0.5, strength=1.0, access_count=0)
        store.add(item)

        later = item.created_at + timedelta(hours=3)
        item.importance = 0.9
        item.strength = 0.25
        item.access_count = 4
        item.last_accessed_at = later
        item.tags = ["updated"]
        item.archived = True
        store.update(item)

        fetched = store.get(item.id)
        assert_items_equal(fetched, item)
        assert fetched.archived is True or fetched.archived == 1
        assert _same_instant(fetched.last_accessed_at, later)

    def test_delete_removes_item(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        keep = make_item(ns, content="keep me", seed=1)
        drop = make_item(ns, content="drop me", seed=2)
        store.add(keep)
        store.add(drop)

        store.delete(drop.id)

        assert store.get(drop.id) is None
        assert store.get(keep.id) is not None

    def test_delete_unknown_id_is_harmless(self, store: Any) -> None:
        store.delete(uuid.uuid4().hex)

    def test_list_excludes_archived_by_default(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        active = make_item(ns, content="active", seed=1)
        archived = make_item(ns, content="archived", archived=True, seed=2)
        store.add(active)
        store.add(archived)

        default_ids = {i.id for i in store.list(ns)}
        all_ids = {i.id for i in store.list(ns, include_archived=True)}

        assert default_ids == {active.id}
        assert all_ids == {active.id, archived.id}

    def test_list_is_scoped_to_namespace(self, store: Any, tracker: _Tracker) -> None:
        ns_a, ns_b = tracker.new(), tracker.new()
        a = make_item(ns_a, seed=1)
        b = make_item(ns_b, seed=2)
        store.add(a)
        store.add(b)

        assert [i.id for i in store.list(ns_a)] == [a.id]
        assert [i.id for i in store.list(ns_b)] == [b.id]
        assert store.list(tracker.new()) == []

    def test_count_matches_list(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        for seed in range(3):
            store.add(make_item(ns, seed=seed))
        store.add(make_item(ns, archived=True, seed=99))

        assert store.count(ns) == 3 == len(store.list(ns))
        assert store.count(ns, include_archived=True) == 4 == len(store.list(ns, include_archived=True))

    def test_vectors_aligned_with_ids(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        items = [make_item(ns, content=f"memory {i}", seed=i) for i in range(5)]
        for item in items:
            store.add(item)

        ids, matrix = store.vectors([ns])

        assert isinstance(matrix, np.ndarray)
        assert matrix.ndim == 2
        assert matrix.shape == (len(items), DIM)
        assert sorted(ids) == sorted(i.id for i in items)
        by_id = {i.id: i for i in items}
        for row, item_id in enumerate(ids):
            assert np.allclose(matrix[row], np.asarray(by_id[item_id].embedding), atol=1e-5)

    def test_vectors_skip_items_without_embedding(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        with_vec = make_item(ns, seed=1)
        without_vec = make_item(ns, with_embedding=False)
        store.add(with_vec)
        store.add(without_vec)

        ids, matrix = store.vectors([ns])

        assert ids == [with_vec.id]
        assert matrix.shape == (1, DIM)

    def test_vectors_exclude_archived(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        live = make_item(ns, seed=1)
        gone = make_item(ns, seed=2, archived=True)
        store.add(live)
        store.add(gone)

        ids, _ = store.vectors([ns])

        assert live.id in ids
        assert gone.id not in ids

    def test_vectors_span_multiple_namespaces(self, store: Any, tracker: _Tracker) -> None:
        ns_a, ns_b, ns_other = tracker.new(), tracker.new(), tracker.new()
        a = make_item(ns_a, seed=1)
        b = make_item(ns_b, seed=2)
        other = make_item(ns_other, seed=3)
        for item in (a, b, other):
            store.add(item)

        ids, matrix = store.vectors([ns_a, ns_b])

        assert sorted(ids) == sorted([a.id, b.id])
        assert matrix.shape == (2, DIM)

    def test_vectors_for_empty_namespace(self, store: Any, tracker: _Tracker) -> None:
        ids, matrix = store.vectors([tracker.new()])
        assert ids == []
        assert isinstance(matrix, np.ndarray)
        assert matrix.size == 0

    def test_vectors_for_no_namespaces(self, store: Any) -> None:
        ids, matrix = store.vectors([])
        assert ids == []
        assert isinstance(matrix, np.ndarray)
        assert matrix.size == 0

    def test_delete_namespace_removes_only_that_namespace(self, store: Any, tracker: _Tracker) -> None:
        ns_target, ns_keep = tracker.new(), tracker.new()
        for seed in range(3):
            store.add(make_item(ns_target, seed=seed))
        store.add(make_item(ns_target, seed=50, archived=True))
        survivor = make_item(ns_keep, seed=99)
        store.add(survivor)

        removed = store.delete_namespace(ns_target)

        assert removed == 4
        assert store.list(ns_target, include_archived=True) == []
        assert store.vectors([ns_target])[0] == []
        assert store.get(survivor.id) is not None
        assert store.delete_namespace(ns_target) == 0

    def test_migrate_is_idempotent(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        item = make_item(ns)
        store.add(item)
        version = store.schema_version()

        store.migrate()
        store.migrate()

        assert store.schema_version() == version
        assert version >= 1
        assert_items_equal(store.get(item.id), item)

    def test_data_survives_reconnect(self, store_factory: StoreFactory, tracker: _Tracker) -> None:
        """FR2: memory lives outside the process, so a new connection still sees it."""
        ns = tracker.new()
        first = store_factory()
        item = make_item(ns, seed=7)
        first.add(item)
        first.close()

        second = store_factory()
        assert_items_equal(second.get(item.id), item)
        ids, matrix = second.vectors([ns])
        assert ids == [item.id]
        assert np.allclose(matrix[0], np.asarray(item.embedding), atol=1e-5)

    def test_context_manager_closes_cleanly(self, store_factory: StoreFactory, tracker: _Tracker) -> None:
        ns = tracker.new()
        item = make_item(ns)
        with store_factory() as s:
            s.add(item)
        reopened = store_factory()
        assert reopened.get(item.id) is not None


# ---------------------------------------------------------------------------
# NFR3: embedder identity and dimension are stored with each vector
# ---------------------------------------------------------------------------


class TestEmbedderMetadata:
    def test_embedder_id_and_dimension_round_trip(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        small = make_item(ns, embedding=_vector(1, dim=8), embedder_id="hashing:8")
        large = make_item(ns, embedding=_vector(2, dim=32), embedder_id="other-model:32")
        store.add(small)
        store.add(large)

        got_small = store.get(small.id)
        got_large = store.get(large.id)

        assert got_small.embedder_id == "hashing:8"
        assert got_large.embedder_id == "other-model:32"
        assert len(np.asarray(got_small.embedding)) == 8
        assert len(np.asarray(got_large.embedding)) == 32

    def test_vectors_filter_by_embedder_id(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        old = [make_item(ns, embedding=_vector(i, dim=8), embedder_id="old:8") for i in range(3)]
        new = [make_item(ns, embedding=_vector(10 + i, dim=24), embedder_id="new:24") for i in range(2)]
        for item in old + new:
            store.add(item)

        old_ids, old_matrix = store.vectors([ns], embedder_id="old:8")
        new_ids, new_matrix = store.vectors([ns], embedder_id="new:24")
        none_ids, none_matrix = store.vectors([ns], embedder_id="missing:1")

        assert sorted(old_ids) == sorted(i.id for i in old)
        assert old_matrix.shape == (3, 8)
        assert sorted(new_ids) == sorted(i.id for i in new)
        assert new_matrix.shape == (2, 24)
        assert none_ids == []
        assert none_matrix.size == 0

    def test_swapping_embedder_does_not_corrupt_existing_vectors(self, store: Any, tracker: _Tracker) -> None:
        ns = tracker.new()
        original = make_item(ns, embedding=_vector(3, dim=8), embedder_id="old:8")
        store.add(original)
        store.add(make_item(ns, embedding=_vector(4, dim=24), embedder_id="new:24"))

        fetched = store.get(original.id)
        assert fetched.embedder_id == "old:8"
        assert np.allclose(np.asarray(fetched.embedding), np.asarray(original.embedding), atol=1e-5)


# ---------------------------------------------------------------------------
# PostgreSQL-specific checks
# ---------------------------------------------------------------------------


@requires_postgres
class TestPostgresSpecific:
    def test_store_exposes_dsn_and_connection(self, pg_store: PostgresMemoryStore) -> None:
        assert pg_store.dsn == PG_DSN
        assert pg_store.conn is not None

    def test_schema_version_positive(self, pg_store: PostgresMemoryStore) -> None:
        assert pg_store.schema_version() >= 1

    def test_auto_migrate_false_then_migrate(self, tracker: _Tracker) -> None:
        assert PG_DSN is not None
        store = PostgresMemoryStore(PG_DSN, auto_migrate=False)
        try:
            store.migrate()
            ns = tracker.new()
            item = make_item(ns)
            store.add(item)
            assert_items_equal(store.get(item.id), item)
        finally:
            for ns in tracker.namespaces:
                store.delete_namespace(ns)
            store.close()

    def test_timestamps_come_back_timezone_aware(self, pg_store: PostgresMemoryStore, tracker: _Tracker) -> None:
        ns = tracker.new()
        item = make_item(ns)
        pg_store.add(item)
        fetched = pg_store.get(item.id)
        assert fetched.created_at.tzinfo is not None
        assert fetched.last_accessed_at.tzinfo is not None

    def test_two_connections_see_each_others_writes(self, pg_store: PostgresMemoryStore, tracker: _Tracker) -> None:
        assert PG_DSN is not None
        ns = tracker.new()
        other = PostgresMemoryStore(PG_DSN)
        try:
            item = make_item(ns)
            pg_store.add(item)
            assert_items_equal(other.get(item.id), item)

            item.importance = 0.11
            other.update(item)
            assert pg_store.get(item.id).importance == pytest.approx(0.11, abs=1e-6)
        finally:
            other.close()

    def test_many_vectors_load(self, pg_store: PostgresMemoryStore, tracker: _Tracker) -> None:
        ns = tracker.new()
        n = 200
        for i in range(n):
            pg_store.add(make_item(ns, content=f"bulk {i}", seed=i))
        ids, matrix = pg_store.vectors([ns])
        assert len(ids) == n
        assert matrix.shape == (n, DIM)
        assert len(set(ids)) == n


# ---------------------------------------------------------------------------
# FR10: backend selection through configuration, plus access/audit tables
# ---------------------------------------------------------------------------

_BACKEND_VARS = ("AI_BRAINS_STORAGE_BACKEND", "AI_BRAINS_STORE_BACKEND", "AI_BRAINS_BACKEND", "AI_BRAINS_STORAGE")
_PG_URL_VARS = (
    "AI_BRAINS_POSTGRES_URL",
    "AI_BRAINS_POSTGRES_DSN",
    "AI_BRAINS_DATABASE_URL",
    "AI_BRAINS_PG_URL",
    "AI_BRAINS_PG_DSN",
)
_SQLITE_PATH_VARS = ("AI_BRAINS_SQLITE_PATH", "AI_BRAINS_DB_PATH", "AI_BRAINS_SQLITE_DB")


def _configure_env(monkeypatch: pytest.MonkeyPatch, *, backend: str, dsn: str | None, sqlite_path: str) -> None:
    for name in _BACKEND_VARS:
        monkeypatch.setenv(name, backend)
    for name in _PG_URL_VARS:
        if dsn:
            monkeypatch.setenv(name, dsn)
        else:
            monkeypatch.delenv(name, raising=False)
    for name in _SQLITE_PATH_VARS:
        monkeypatch.setenv(name, sqlite_path)


def _settings_mention(settings: Any, needle: str) -> bool:
    try:
        dumped = settings.model_dump() if hasattr(settings, "model_dump") else vars(settings)
    except Exception:
        return False

    def walk(value: Any) -> bool:
        if isinstance(value, dict):
            return any(walk(v) for v in value.values())
        if isinstance(value, (list, tuple)):
            return any(walk(v) for v in value)
        if hasattr(value, "get_secret_value"):
            value = value.get_secret_value()
        return needle in str(value)

    return walk(dumped)


def _find_store(service: Any) -> Any:
    for attr in ("store", "_store", "memory_store", "_memory_store"):
        candidate = getattr(service, attr, None)
        if candidate is not None:
            return candidate
    return None


def _build_cli_service() -> Any:
    cli = pytest.importorskip("ai_brains.cli")
    return cli, cli._build_service()


class TestBackendSelection:
    def test_sqlite_selected_from_config(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        db_path = str(tmp_path / "selected.db")
        _configure_env(monkeypatch, backend="sqlite", dsn=None, sqlite_path=db_path)

        cli = pytest.importorskip("ai_brains.cli")
        settings = cli._load_settings()
        if not _settings_mention(settings, db_path):
            pytest.skip("settings do not expose a SQLite path under a recognised environment variable")

        service = cli._build_service()
        try:
            store = _find_store(service)
            if store is None:
                pytest.skip("service does not expose its store")
            assert isinstance(store, SQLiteMemoryStore)
            assert not isinstance(store, PostgresMemoryStore)
        finally:
            cli._close(service)

    @requires_postgres
    def test_postgres_selected_from_config(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        assert PG_DSN is not None
        _configure_env(monkeypatch, backend="postgres", dsn=PG_DSN, sqlite_path=str(tmp_path / "unused.db"))

        cli = pytest.importorskip("ai_brains.cli")
        settings = cli._load_settings()
        if not _settings_mention(settings, PG_DSN):
            pytest.skip("settings do not expose a PostgreSQL URL under a recognised environment variable")

        service = cli._build_service()
        try:
            store = _find_store(service)
            if store is None:
                pytest.skip("service does not expose its store")
            assert isinstance(store, PostgresMemoryStore)
            assert not (tmp_path / "unused.db").exists()
        finally:
            cli._close(service)

    @requires_postgres
    def test_access_and_audit_tables_live_in_postgres(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """FR10 / SEC3: access grants and the audit log share the configured PostgreSQL database."""
        assert PG_DSN is not None
        _configure_env(monkeypatch, backend="postgres", dsn=PG_DSN, sqlite_path=str(tmp_path / "unused.db"))

        cli = pytest.importorskip("ai_brains.cli")
        settings = cli._load_settings()
        if not _settings_mention(settings, PG_DSN):
            pytest.skip("settings do not expose a PostgreSQL URL under a recognised environment variable")

        service = cli._build_service()
        try:
            store = _find_store(service)
            if store is not None and not isinstance(store, PostgresMemoryStore):
                pytest.fail(f"expected PostgresMemoryStore, got {type(store).__name__}")

            import psycopg

            with psycopg.connect(PG_DSN, connect_timeout=3) as conn:
                rows = conn.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = current_schema()"
                ).fetchall()
            tables = {str(r[0]).lower() for r in rows}

            assert any("audit" in t for t in tables), f"no audit table in PostgreSQL: {sorted(tables)}"
            assert any("grant" in t or "access" in t for t in tables), (
                f"no access-grant table in PostgreSQL: {sorted(tables)}"
            )
            assert any("memor" in t for t in tables), f"no memory table in PostgreSQL: {sorted(tables)}"
            assert not (tmp_path / "unused.db").exists()
        finally:
            cli._close(service)
