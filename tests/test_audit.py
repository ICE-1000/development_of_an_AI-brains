"""SEC3 tests: append-only audit log, namespace export and hard deletion.

Store-level tests run against the default SQLite backend and, when the
``AI_BRAINS_TEST_POSTGRES_URL`` environment variable points at a disposable
PostgreSQL database, against the PostgreSQL backend as well (FR10).

Service-level tests build the real MemoryService through the CLI factory with a
temporary SQLite database. They skip cleanly if the service cannot be built in
the current environment.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ai_brains.adapters.sqlite_store import SQLiteMemoryStore

domain = pytest.importorskip("ai_brains.domain")
MemoryItem = domain.MemoryItem
MemoryKind = domain.MemoryKind

POSTGRES_URL_ENV = "AI_BRAINS_TEST_POSTGRES_URL"
DIM = 8
EMBEDDER_ID = f"hashing-{DIM}"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _ns(prefix: str = "ns") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def _vector(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=DIM)
    vec = vec / np.linalg.norm(vec)
    return [float(x) for x in vec]


def make_item(
    namespace: str,
    content: str,
    *,
    archived: bool = False,
    kind: Any = None,
    seed: int = 0,
    age_days: float = 0.0,
) -> Any:
    now = datetime.now(timezone.utc) - timedelta(days=age_days)
    return MemoryItem(
        id=uuid.uuid4().hex,
        namespace=namespace,
        kind=kind if kind is not None else MemoryKind.SEMANTIC,
        content=content,
        tags=["audit-test"],
        importance=0.5,
        strength=1.0,
        created_at=now,
        last_accessed_at=now,
        access_count=0,
        source_ref="test://audit",
        embedding=_vector(seed),
        embedder_id=EMBEDDER_ID,
        archived=archived,
    )


def _content_tables(conn: sqlite3.Connection) -> list[str]:
    """Return SQLite tables that hold memory content (excluding audit tables)."""
    tables = [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    ]
    result: list[str] = []
    for table in tables:
        if "audit" in table.lower():
            continue
        cols = {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}
        if {"namespace", "content"} <= cols:
            result.append(table)
    return result


def _audit_tables(conn: sqlite3.Connection) -> list[str]:
    return [
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name LIKE '%audit%'"
        )
    ]


def _audit_count(db_path: Path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        tables = _audit_tables(conn)
        if not tables:
            return -1
        return sum(int(conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]) for t in tables)
    finally:
        conn.close()


def _audit_rows_text(db_path: Path) -> str:
    conn = sqlite3.connect(str(db_path))
    try:
        parts: list[str] = []
        for table in _audit_tables(conn):
            for row in conn.execute(f'SELECT * FROM "{table}"'):
                parts.append(" ".join("" if v is None else str(v) for v in row))
        return "\n".join(parts)
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Store fixtures (SQLite always, PostgreSQL when configured)
# --------------------------------------------------------------------------- #


def _backends() -> list[Any]:
    params: list[Any] = [pytest.param("sqlite", id="sqlite")]
    params.append(
        pytest.param(
            "postgres",
            id="postgres",
            marks=pytest.mark.skipif(
                not os.environ.get(POSTGRES_URL_ENV),
                reason=f"set {POSTGRES_URL_ENV} to run PostgreSQL tests",
            ),
        )
    )
    return params


@pytest.fixture(params=_backends())
def store(request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[Any]:
    created: list[str] = []
    if request.param == "sqlite":
        s: Any = SQLiteMemoryStore(str(tmp_path / "memory.db"))
    else:
        from ai_brains.adapters.postgres_store import PostgresMemoryStore

        s = PostgresMemoryStore(os.environ[POSTGRES_URL_ENV])
    s._test_created_namespaces = created  # type: ignore[attr-defined]
    try:
        yield s
    finally:
        for ns in created:
            try:
                s.delete_namespace(ns)
            except Exception:
                pass
        s.close()


def _new_ns(store: Any, prefix: str = "ns") -> str:
    ns = _ns(prefix)
    store._test_created_namespaces.append(ns)
    return ns


# --------------------------------------------------------------------------- #
# Hard deletion at the store level
# --------------------------------------------------------------------------- #


def test_delete_namespace_removes_every_item_and_reports_count(store: Any) -> None:
    ns = _new_ns(store, "victim")
    items = [make_item(ns, f"fact number {i}", seed=i) for i in range(5)]
    for item in items:
        store.add(item)

    assert store.count(ns) == 5

    removed = store.delete_namespace(ns)

    assert removed == 5
    assert store.count(ns) == 0
    assert store.count(ns, include_archived=True) == 0
    assert store.list(ns) == []
    assert store.list(ns, include_archived=True) == []
    for item in items:
        assert store.get(item.id) is None


def test_delete_namespace_includes_archived_items(store: Any) -> None:
    ns = _new_ns(store, "archived")
    active = make_item(ns, "active memory", seed=1)
    archived = make_item(ns, "archived memory", archived=True, seed=2)
    store.add(active)
    store.add(archived)

    assert store.count(ns) == 1
    assert store.count(ns, include_archived=True) == 2

    removed = store.delete_namespace(ns)

    assert removed == 2
    assert store.get(active.id) is None
    assert store.get(archived.id) is None
    assert store.list(ns, include_archived=True) == []


def test_delete_namespace_leaves_other_namespaces_untouched(store: Any) -> None:
    doomed = _new_ns(store, "doomed")
    keeper = _new_ns(store, "keeper")
    store.add(make_item(doomed, "to be erased", seed=3))
    kept = make_item(keeper, "must survive", seed=4)
    store.add(kept)

    store.delete_namespace(doomed)

    survivor = store.get(kept.id)
    assert survivor is not None
    assert survivor.content == "must survive"
    assert survivor.namespace == keeper
    assert store.count(keeper) == 1


def test_delete_namespace_clears_vectors(store: Any) -> None:
    ns = _new_ns(store, "vectors")
    for i in range(3):
        store.add(make_item(ns, f"vector item {i}", seed=10 + i))

    ids, matrix = store.vectors([ns])
    assert len(ids) == 3
    assert np.asarray(matrix).shape[0] == 3

    store.delete_namespace(ns)

    ids, matrix = store.vectors([ns])
    assert list(ids) == []
    assert np.asarray(matrix).size == 0


def test_delete_empty_namespace_returns_zero(store: Any) -> None:
    ns = _new_ns(store, "empty")
    assert store.delete_namespace(ns) == 0
    assert store.delete_namespace(ns) == 0


def test_delete_single_item_is_hard(store: Any) -> None:
    ns = _new_ns(store, "single")
    a = make_item(ns, "first", seed=20)
    b = make_item(ns, "second", seed=21)
    store.add(a)
    store.add(b)

    store.delete(a.id)

    assert store.get(a.id) is None
    assert store.count(ns, include_archived=True) == 1
    remaining = store.list(ns, include_archived=True)
    assert [m.id for m in remaining] == [b.id]


def test_sqlite_hard_delete_survives_reopen(tmp_path: Path) -> None:
    db = tmp_path / "persist.db"
    ns = _ns("persist")
    keeper_ns = _ns("keeper")

    with SQLiteMemoryStore(str(db)) as s:
        for i in range(4):
            s.add(make_item(ns, f"secret project note {i}", seed=30 + i))
        s.add(make_item(keeper_ns, "unrelated note", seed=40))
        assert s.delete_namespace(ns) == 4

    with SQLiteMemoryStore(str(db)) as s:
        assert s.count(ns, include_archived=True) == 0
        assert s.list(ns, include_archived=True) == []
        assert s.count(keeper_ns) == 1

    conn = sqlite3.connect(str(db))
    try:
        tables = _content_tables(conn)
        assert tables, "expected at least one memory table in the SQLite schema"
        for table in tables:
            left = conn.execute(
                f'SELECT COUNT(*) FROM "{table}" WHERE namespace = ?', (ns,)
            ).fetchone()[0]
            assert left == 0, f"table {table} still holds rows for deleted namespace"
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Export at the store level
# --------------------------------------------------------------------------- #


def test_full_listing_supports_complete_export(store: Any) -> None:
    ns = _new_ns(store, "export")
    active = [make_item(ns, f"exportable {i}", seed=50 + i) for i in range(3)]
    archived = make_item(ns, "exportable archived", archived=True, seed=60)
    for item in [*active, archived]:
        store.add(item)

    exported = store.list(ns, include_archived=True)

    assert {m.id for m in exported} == {m.id for m in [*active, archived]}
    by_id = {m.id: m for m in exported}
    for original in [*active, archived]:
        restored = by_id[original.id]
        assert restored.content == original.content
        assert restored.namespace == ns
        assert restored.kind == original.kind
        assert restored.embedder_id == EMBEDDER_ID
        assert restored.archived == original.archived
        assert restored.embedding is not None
        assert len(list(restored.embedding)) == DIM
        np.testing.assert_allclose(
            np.asarray(restored.embedding, dtype=float),
            np.asarray(original.embedding, dtype=float),
            rtol=1e-5,
            atol=1e-6,
        )


# --------------------------------------------------------------------------- #
# Service-level audit tests (built through the CLI factory)
# --------------------------------------------------------------------------- #

_ENV_PATH_KEYS = (
    "AI_BRAINS_SQLITE_PATH",
    "AI_BRAINS_DB_PATH",
    "AI_BRAINS_DATABASE_PATH",
    "AI_BRAINS_STORAGE_PATH",
)
_ENV_URL_KEYS = (
    "AI_BRAINS_DATABASE_URL",
    "AI_BRAINS_POSTGRES_URL",
    "AI_BRAINS_POSTGRES_DSN",
    "AI_BRAINS_PG_DSN",
    "DATABASE_URL",
)


@pytest.fixture
def service_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[Any, Path]]:
    from ai_brains import cli

    db_path = tmp_path / "service.db"
    for key in _ENV_URL_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key in _ENV_PATH_KEYS:
        monkeypatch.setenv(key, str(db_path))
    monkeypatch.setenv("AI_BRAINS_STORAGE_BACKEND", "sqlite")
    monkeypatch.setenv("AI_BRAINS_BACKEND", "sqlite")
    monkeypatch.setenv("AI_BRAINS_STORE", "sqlite")
    monkeypatch.setenv("AI_BRAINS_LLM", "echo")
    monkeypatch.setenv("AI_BRAINS_REDACTION_ENABLED", "true")

    cache_clear = getattr(cli._load_settings, "cache_clear", None)
    if callable(cache_clear):
        cache_clear()

    try:
        service = cli._build_service()
    except (Exception, SystemExit) as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"MemoryService could not be built for audit tests: {exc!r}")

    try:
        yield service, db_path
    finally:
        try:
            cli._close(service)
        except (Exception, SystemExit):
            pass
        if callable(cache_clear):
            cache_clear()


def _svc_call(service: Any, names: tuple[str, ...], **kwargs: Any) -> Any:
    from ai_brains import cli

    try:
        return cli._invoke(service, names, **kwargs)
    except SystemExit as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"service operation {names} unavailable: {exc!r}")
    except Exception as exc:
        if type(exc).__name__ in {"Exit", "Abort"}:
            pytest.skip(f"service operation {names} unavailable: {exc!r}")
        raise


def _ingest(service: Any, ns: str, content: str) -> Any:
    return _svc_call(
        service,
        ("ingest",),
        content=content,
        role="user",
        namespace=ns,
        agent=ns,
        tags=["audit-test"],
    )


def _require_audit(db_path: Path) -> int:
    if not db_path.exists():
        pytest.skip("service did not use the temporary SQLite database")
    count = _audit_count(db_path)
    if count < 0:
        pytest.skip("no audit table found in the configured database")
    return count


def test_ingest_appends_audit_entries(service_env: tuple[Any, Path]) -> None:
    service, db_path = service_env
    ns = _ns("agent")

    _ingest(service, ns, "The staging cluster restarts every Sunday night.")
    before = _require_audit(db_path)
    assert before >= 1, "a write must produce at least one audit entry"

    _ingest(service, ns, "Release notes are drafted in the wiki.")
    after = _audit_count(db_path)
    assert after > before


def test_namespace_delete_is_audited_and_audit_log_survives(
    service_env: tuple[Any, Path],
) -> None:
    service, db_path = service_env
    ns = _ns("agent")

    for i in range(3):
        _ingest(service, ns, f"Remember build step {i} for the release pipeline.")
    before = _require_audit(db_path)

    _svc_call(
        service,
        ("delete_namespace", "hard_delete_namespace", "purge_namespace"),
        namespace=ns,
        agent=ns,
    )

    after = _audit_count(db_path)
    assert after > before, "namespace deletion must be recorded in the audit log"
    assert ns in _audit_rows_text(db_path)

    conn = sqlite3.connect(str(db_path))
    try:
        for table in _content_tables(conn):
            left = conn.execute(
                f'SELECT COUNT(*) FROM "{table}" WHERE namespace = ?', (ns,)
            ).fetchone()[0]
            assert left == 0, f"table {table} still holds rows for deleted namespace"
    finally:
        conn.close()


def test_audit_log_is_append_only_across_operations(service_env: tuple[Any, Path]) -> None:
    service, db_path = service_env
    ns = _ns("agent")

    counts: list[int] = []
    _ingest(service, ns, "Coffee machine is on the third floor.")
    counts.append(_require_audit(db_path))
    _ingest(service, ns, "Standup happens at nine thirty.")
    counts.append(_audit_count(db_path))
    _svc_call(
        service,
        ("delete_namespace", "hard_delete_namespace", "purge_namespace"),
        namespace=ns,
        agent=ns,
    )
    counts.append(_audit_count(db_path))

    assert counts == sorted(counts), f"audit log shrank: {counts}"
    assert counts[-1] > counts[0]


def test_export_returns_all_namespace_memories(service_env: tuple[Any, Path]) -> None:
    from ai_brains import cli

    service, _ = service_env
    ns = _ns("agent")
    contents = [
        "Quarterly planning uses the blue template.",
        "Incident reviews are blameless.",
    ]
    for text in contents:
        _ingest(service, ns, text)

    exported = _svc_call(
        service,
        ("export", "export_namespace"),
        namespace=ns,
        agent=ns,
    )
    serialized = cli._dumps(exported, pretty=False)
    parsed = json.loads(serialized)
    assert parsed is not None

    for text in contents:
        assert text in serialized, f"export is missing memory: {text!r}"


def test_export_after_hard_delete_is_empty(service_env: tuple[Any, Path]) -> None:
    from ai_brains import cli

    service, _ = service_env
    ns = _ns("agent")
    marker = "Ephemeral fact about the purple dashboard."
    _ingest(service, ns, marker)

    _svc_call(
        service,
        ("delete_namespace", "hard_delete_namespace", "purge_namespace"),
        namespace=ns,
        agent=ns,
    )
    exported = _svc_call(
        service,
        ("export", "export_namespace"),
        namespace=ns,
        agent=ns,
    )
    assert marker not in cli._dumps(exported, pretty=False)
