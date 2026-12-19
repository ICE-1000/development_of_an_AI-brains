"""Persistence and embedder-metadata tests for the memory stores (FR2, NFR3).

SQLite tests always run. PostgreSQL tests run only when the environment
variable ``AI_BRAINS_TEST_POSTGRES_URL`` holds a connection URL.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ai_brains.adapters import sqlite_store as _sqlite_module
from ai_brains.adapters.sqlite_store import SQLiteMemoryStore

try:  # Prefer the canonical domain module.
    from ai_brains.domain import MemoryItem, MemoryKind
except ImportError:  # pragma: no cover - fall back to the names the store uses
    MemoryItem = getattr(_sqlite_module, "MemoryItem")
    MemoryKind = getattr(_sqlite_module, "MemoryKind")


POSTGRES_URL_ENV = "AI_BRAINS_TEST_POSTGRES_URL"
EMBEDDER_A = "hashing-v1:8"
EMBEDDER_B = "other-embedder:4"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _make_item(
    namespace: str,
    *,
    content: str = "The user prefers dark roast coffee.",
    kind: Any = None,
    tags: list[str] | None = None,
    importance: float = 0.5,
    strength: float = 1.0,
    embedding: list[float] | None = None,
    embedder_id: str = EMBEDDER_A,
    archived: bool = False,
    source_ref: str | None = "turn-1",
    created_at: datetime | None = None,
    item_id: str | None = None,
) -> Any:
    created = created_at or _now()
    return MemoryItem(
        id=item_id or uuid.uuid4().hex,
        namespace=namespace,
        kind=kind if kind is not None else MemoryKind.SEMANTIC,
        content=content,
        tags=list(tags) if tags is not None else ["prefs", "coffee"],
        importance=importance,
        strength=strength,
        created_at=created,
        last_accessed_at=created,
        access_count=0,
        source_ref=source_ref,
        embedding=(
            embedding
            if embedding is not None
            else [0.5, -0.25, 0.125, 0.0, 1.0, -1.0, 0.75, 0.25]
        ),
        embedder_id=embedder_id,
        archived=archived,
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _same_time(a: datetime, b: datetime) -> bool:
    return abs(_as_utc(a) - _as_utc(b)) < timedelta(seconds=1)


def _kind_value(kind: Any) -> str:
    return str(getattr(kind, "value", kind))


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

StoreFactory = Callable[[], Any]


def _backends() -> list[Any]:
    params: list[Any] = ["sqlite"]
    params.append(
        pytest.param(
            "postgres",
            marks=pytest.mark.skipif(
                not os.environ.get(POSTGRES_URL_ENV),
                reason=f"set {POSTGRES_URL_ENV} to run PostgreSQL tests",
            ),
        )
    )
    return params


@pytest.fixture(params=_backends())
def backend(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def namespace() -> str:
    return f"test-{uuid.uuid4().hex[:12]}"


@pytest.fixture
def other_namespace() -> str:
    return f"test-other-{uuid.uuid4().hex[:12]}"


@pytest.fixture
def store_factory(
    backend: str,
    tmp_path: Path,
    namespace: str,
    other_namespace: str,
) -> Iterator[StoreFactory]:
    """Return a callable that opens a fresh connection to the same database."""
    opened: list[Any] = []

    if backend == "sqlite":
        db_path = str(tmp_path / "memories.db")

        def factory() -> Any:
            store = SQLiteMemoryStore(db_path)
            opened.append(store)
            return store

    else:
        from ai_brains.adapters.postgres_store import PostgresMemoryStore

        dsn = os.environ[POSTGRES_URL_ENV]

        def factory() -> Any:
            store = PostgresMemoryStore(dsn)
            opened.append(store)
            return store

    yield factory

    if backend == "postgres":
        cleanup = factory()
        for ns in (namespace, other_namespace):
            try:
                cleanup.delete_namespace(ns)
            except Exception:  # pragma: no cover - best effort cleanup
                pass

    for store in opened:
        try:
            store.close()
        except Exception:  # pragma: no cover - already closed
            pass


@pytest.fixture
def store(store_factory: StoreFactory) -> Any:
    return store_factory()


# --------------------------------------------------------------------------- #
# FR2: basic persistence
# --------------------------------------------------------------------------- #


def test_add_and_get_round_trip(store: Any, namespace: str) -> None:
    item = _make_item(namespace, kind=MemoryKind.PROCEDURAL, importance=0.8)
    store.add(item)

    loaded = store.get(item.id)
    assert loaded is not None
    assert loaded.id == item.id
    assert loaded.namespace == namespace
    assert _kind_value(loaded.kind) == _kind_value(MemoryKind.PROCEDURAL)
    assert loaded.content == item.content
    assert sorted(loaded.tags) == sorted(item.tags)
    assert loaded.importance == pytest.approx(0.8)
    assert loaded.strength == pytest.approx(1.0)
    assert _same_time(loaded.created_at, item.created_at)
    assert _same_time(loaded.last_accessed_at, item.last_accessed_at)
    assert loaded.access_count == 0
    assert loaded.source_ref == "turn-1"
    assert loaded.embedder_id == EMBEDDER_A
    assert loaded.archived is False
    assert loaded.embedding is not None
    assert np.allclose(np.asarray(loaded.embedding), np.asarray(item.embedding), atol=1e-6)


def test_get_missing_returns_none(store: Any) -> None:
    assert store.get("does-not-exist-" + uuid.uuid4().hex) is None


def test_memory_survives_store_restart(store_factory: StoreFactory, namespace: str) -> None:
    first = store_factory()
    item = _make_item(namespace, content="Project deadline is Friday.")
    first.add(item)
    first.close()

    second = store_factory()
    loaded = second.get(item.id)
    assert loaded is not None
    assert loaded.content == "Project deadline is Friday."
    assert loaded.embedder_id == EMBEDDER_A
    assert loaded.embedding is not None
    assert len(loaded.embedding) == len(item.embedding)
    assert [m.id for m in second.list(namespace)] == [item.id]


def test_update_persists_changes(store_factory: StoreFactory, namespace: str) -> None:
    store = store_factory()
    item = _make_item(namespace, importance=0.3)
    store.add(item)

    later = item.created_at + timedelta(hours=2)
    item.importance = 0.9
    item.strength = 0.4
    item.access_count = 3
    item.last_accessed_at = later
    item.tags = ["updated"]
    item.archived = True
    store.update(item)
    store.close()

    reopened = store_factory()
    loaded = reopened.get(item.id)
    assert loaded is not None
    assert loaded.importance == pytest.approx(0.9)
    assert loaded.strength == pytest.approx(0.4)
    assert loaded.access_count == 3
    assert _same_time(loaded.last_accessed_at, later)
    assert loaded.tags == ["updated"]
    assert loaded.archived is True


def test_delete_removes_item(store: Any, namespace: str) -> None:
    keep = _make_item(namespace, content="keep me")
    drop = _make_item(namespace, content="drop me")
    store.add(keep)
    store.add(drop)

    store.delete(drop.id)

    assert store.get(drop.id) is None
    assert store.get(keep.id) is not None
    assert {m.id for m in store.list(namespace)} == {keep.id}


def test_list_excludes_archived_by_default(store: Any, namespace: str) -> None:
    active = _make_item(namespace, content="active")
    archived = _make_item(namespace, content="archived", archived=True)
    store.add(active)
    store.add(archived)

    assert {m.id for m in store.list(namespace)} == {active.id}
    assert {m.id for m in store.list(namespace, include_archived=True)} == {
        active.id,
        archived.id,
    }
    assert store.count(namespace) == 1
    assert store.count(namespace, include_archived=True) == 2


def test_list_is_scoped_to_namespace(store: Any, namespace: str, other_namespace: str) -> None:
    mine = _make_item(namespace)
    theirs = _make_item(other_namespace)
    store.add(mine)
    store.add(theirs)

    assert {m.id for m in store.list(namespace)} == {mine.id}
    assert {m.id for m in store.list(other_namespace)} == {theirs.id}


def test_delete_namespace_hard_deletes_only_that_namespace(
    store: Any, namespace: str, other_namespace: str
) -> None:
    items = [_make_item(namespace, content=f"item {i}") for i in range(3)]
    items.append(_make_item(namespace, content="archived", archived=True))
    for item in items:
        store.add(item)
    survivor = _make_item(other_namespace)
    store.add(survivor)

    removed = store.delete_namespace(namespace)

    assert removed == 4
    assert store.list(namespace, include_archived=True) == []
    for item in items:
        assert store.get(item.id) is None
    assert store.get(survivor.id) is not None
    assert store.delete_namespace(namespace) == 0


def test_item_without_embedding_is_persisted(store: Any, namespace: str) -> None:
    item = _make_item(namespace)
    item.embedding = None
    store.add(item)

    loaded = store.get(item.id)
    assert loaded is not None
    assert loaded.embedding is None
    assert loaded.embedder_id == EMBEDDER_A


def test_migrate_is_idempotent(store: Any, namespace: str) -> None:
    version = store.schema_version()
    assert version >= 1

    item = _make_item(namespace)
    store.add(item)
    store.migrate()
    store.migrate()

    assert store.schema_version() == version
    assert store.get(item.id) is not None


def test_store_supports_context_manager(store_factory: StoreFactory, namespace: str) -> None:
    item = _make_item(namespace)
    with store_factory() as store:
        store.add(item)
    with store_factory() as store:
        assert store.get(item.id) is not None


# --------------------------------------------------------------------------- #
# FR2 / NFR3: vectors and embedder metadata
# --------------------------------------------------------------------------- #


def test_vectors_returns_aligned_ids_and_matrix(store: Any, namespace: str) -> None:
    a = _make_item(namespace, embedding=[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    b = _make_item(namespace, embedding=[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    store.add(a)
    store.add(b)

    ids, matrix = store.vectors([namespace])
    matrix = np.asarray(matrix)

    assert isinstance(ids, list)
    assert sorted(ids) == sorted([a.id, b.id])
    assert matrix.shape == (2, 8)
    by_id = {item.id: item for item in (a, b)}
    for row, item_id in enumerate(ids):
        assert np.allclose(matrix[row], np.asarray(by_id[item_id].embedding), atol=1e-6)


def test_vectors_respects_namespaces(store: Any, namespace: str, other_namespace: str) -> None:
    mine = _make_item(namespace)
    theirs = _make_item(other_namespace)
    store.add(mine)
    store.add(theirs)

    ids, _ = store.vectors([namespace])
    assert ids == [mine.id]

    ids_both, matrix_both = store.vectors([namespace, other_namespace])
    assert sorted(ids_both) == sorted([mine.id, theirs.id])
    assert np.asarray(matrix_both).shape[0] == 2


def test_vectors_skip_archived_and_unembedded(store: Any, namespace: str) -> None:
    active = _make_item(namespace)
    archived = _make_item(namespace, archived=True)
    unembedded = _make_item(namespace)
    unembedded.embedding = None
    for item in (active, archived, unembedded):
        store.add(item)

    ids, matrix = store.vectors([namespace])
    assert ids == [active.id]
    assert np.asarray(matrix).shape[0] == 1


def test_vectors_empty_namespace(store: Any, namespace: str) -> None:
    ids, matrix = store.vectors([namespace])
    assert ids == []
    assert np.asarray(matrix).size == 0


def test_embedder_id_and_dimension_are_persisted(
    store_factory: StoreFactory, namespace: str
) -> None:
    store = store_factory()
    eight = _make_item(namespace, embedder_id=EMBEDDER_A)
    four = _make_item(namespace, embedder_id=EMBEDDER_B, embedding=[0.5, 0.5, -0.5, 0.25])
    store.add(eight)
    store.add(four)
    store.close()

    reopened = store_factory()
    loaded_eight = reopened.get(eight.id)
    loaded_four = reopened.get(four.id)
    assert loaded_eight is not None and loaded_four is not None
    assert loaded_eight.embedder_id == EMBEDDER_A
    assert loaded_four.embedder_id == EMBEDDER_B
    assert loaded_eight.embedding is not None and len(loaded_eight.embedding) == 8
    assert loaded_four.embedding is not None and len(loaded_four.embedding) == 4
    assert np.allclose(np.asarray(loaded_four.embedding), [0.5, 0.5, -0.5, 0.25], atol=1e-6)


def test_vectors_filter_by_embedder_id_keeps_dimensions_consistent(
    store: Any, namespace: str
) -> None:
    old = [_make_item(namespace, embedder_id=EMBEDDER_A) for _ in range(3)]
    new = [
        _make_item(namespace, embedder_id=EMBEDDER_B, embedding=[0.1, 0.2, 0.3, 0.4])
        for _ in range(2)
    ]
    for item in old + new:
        store.add(item)

    ids_a, matrix_a = store.vectors([namespace], embedder_id=EMBEDDER_A)
    assert sorted(ids_a) == sorted(i.id for i in old)
    assert np.asarray(matrix_a).shape == (3, 8)

    ids_b, matrix_b = store.vectors([namespace], embedder_id=EMBEDDER_B)
    assert sorted(ids_b) == sorted(i.id for i in new)
    assert np.asarray(matrix_b).shape == (2, 4)

    ids_none, matrix_none = store.vectors([namespace], embedder_id="unknown-embedder")
    assert ids_none == []
    assert np.asarray(matrix_none).size == 0


def test_hashing_embedder_metadata_round_trip(store: Any, namespace: str) -> None:
    module = pytest.importorskip("ai_brains.adapters.hashing_embedder")
    embedder = module.HashingEmbedder(dim=32)

    assert embedder.dim == 32
    assert isinstance(embedder.id, str) and embedder.id

    vectors = np.asarray(embedder.embed(["alpha beta", "gamma delta"]))
    assert vectors.shape == (2, 32)

    items = [
        _make_item(
            namespace,
            content=text,
            embedding=[float(x) for x in vec],
            embedder_id=embedder.id,
        )
        for text, vec in zip(["alpha beta", "gamma delta"], vectors)
    ]
    for item in items:
        store.add(item)

    ids, matrix = store.vectors([namespace], embedder_id=embedder.id)
    matrix = np.asarray(matrix)
    assert sorted(ids) == sorted(i.id for i in items)
    assert matrix.shape == (2, 32)
    by_id = {i.id: i for i in items}
    for row, item_id in enumerate(ids):
        assert np.allclose(matrix[row], np.asarray(by_id[item_id].embedding), atol=1e-5)

    loaded = store.get(items[0].id)
    assert loaded is not None
    assert loaded.embedder_id == embedder.id
    assert loaded.embedding is not None and len(loaded.embedding) == embedder.dim


# --------------------------------------------------------------------------- #
# SQLite-specific persistence checks
# --------------------------------------------------------------------------- #


def test_sqlite_file_is_created_on_disk(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "brains.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = SQLiteMemoryStore(str(db_path))
    try:
        store.add(_make_item("disk-check"))
    finally:
        store.close()
    assert db_path.exists()
    assert db_path.stat().st_size > 0


def test_sqlite_many_items_persist(tmp_path: Path) -> None:
    db_path = str(tmp_path / "bulk.db")
    ns = "bulk"
    rng = np.random.default_rng(42)
    store = SQLiteMemoryStore(db_path)
    try:
        for i in range(200):
            vec = rng.standard_normal(8).astype(np.float32)
            store.add(_make_item(ns, content=f"memory {i}", embedding=[float(x) for x in vec]))
    finally:
        store.close()

    reopened = SQLiteMemoryStore(db_path)
    try:
        assert reopened.count(ns) == 200
        ids, matrix = reopened.vectors([ns])
        assert len(ids) == 200
        assert np.asarray(matrix).shape == (200, 8)
    finally:
        reopened.close()
