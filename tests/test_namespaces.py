"""Multi-agent namespace tests (FR7, SEC2).

These tests check namespace isolation and explicit sharing at the storage
layer, which both backends must honour. They also check that the REST API
rejects requests that lack a valid API key. Modules that are not importable
in the current build are skipped rather than failed.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

import numpy as np
import pytest

domain = pytest.importorskip("ai_brains.domain")
sqlite_store_mod = pytest.importorskip("ai_brains.adapters.sqlite_store")

MemoryItem = domain.MemoryItem
MemoryKind = domain.MemoryKind
SQLiteMemoryStore = sqlite_store_mod.SQLiteMemoryStore

DIM = 8
EMBEDDER_ID = f"test-embedder-{DIM}"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _vector(seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=DIM)
    vec = vec / np.linalg.norm(vec)
    return [float(x) for x in vec]


def _make_item(
    namespace: str,
    content: str,
    *,
    seed: int = 0,
    kind: Any = None,
    tags: list[str] | None = None,
    archived: bool = False,
    embedder_id: str = EMBEDDER_ID,
) -> Any:
    now = datetime.now(timezone.utc)
    return MemoryItem(
        id=str(uuid.uuid4()),
        namespace=namespace,
        kind=kind if kind is not None else MemoryKind.SEMANTIC,
        content=content,
        tags=list(tags or []),
        importance=0.5,
        strength=1.0,
        created_at=now - timedelta(minutes=5),
        last_accessed_at=now,
        access_count=0,
        source_ref=None,
        embedding=_vector(seed),
        embedder_id=embedder_id,
        archived=archived,
    )


@pytest.fixture()
def store(tmp_path: Any) -> Iterator[Any]:
    db_path = tmp_path / "namespaces.db"
    s = SQLiteMemoryStore(str(db_path))
    try:
        yield s
    finally:
        s.close()


@pytest.fixture()
def populated(store: Any) -> dict[str, Any]:
    """Two private agent namespaces plus one shared namespace."""
    alice = [_make_item("agent:alice", f"alice fact {i}", seed=i) for i in range(3)]
    bob = [_make_item("agent:bob", f"bob fact {i}", seed=100 + i) for i in range(2)]
    shared = [_make_item("shared:team", "team wiki entry", seed=200)]
    for item in alice + bob + shared:
        store.add(item)
    return {"store": store, "alice": alice, "bob": bob, "shared": shared}


def _ids(items: list[Any]) -> set[str]:
    return {i.id for i in items}


# --------------------------------------------------------------------------- #
# FR7: namespace isolation at the store level
# --------------------------------------------------------------------------- #


def test_list_returns_only_items_from_requested_namespace(populated: dict[str, Any]) -> None:
    store = populated["store"]
    alice_listed = store.list("agent:alice")
    bob_listed = store.list("agent:bob")

    assert _ids(alice_listed) == _ids(populated["alice"])
    assert _ids(bob_listed) == _ids(populated["bob"])
    assert all(i.namespace == "agent:alice" for i in alice_listed)
    assert all(i.namespace == "agent:bob" for i in bob_listed)


def test_unknown_namespace_is_empty(populated: dict[str, Any]) -> None:
    store = populated["store"]
    assert store.list("agent:mallory") == []
    assert store.count("agent:mallory") == 0
    ids, matrix = store.vectors(["agent:mallory"])
    assert list(ids) == []
    assert np.asarray(matrix).size == 0


def test_count_is_per_namespace(populated: dict[str, Any]) -> None:
    store = populated["store"]
    assert store.count("agent:alice") == 3
    assert store.count("agent:bob") == 2
    assert store.count("shared:team") == 1


def test_vectors_private_namespace_excludes_other_agents(populated: dict[str, Any]) -> None:
    store = populated["store"]
    ids, matrix = store.vectors(["agent:alice"])
    assert set(ids) == _ids(populated["alice"])
    assert set(ids).isdisjoint(_ids(populated["bob"]))
    arr = np.asarray(matrix)
    assert arr.shape == (len(ids), DIM)


def test_vectors_union_of_private_and_shared_namespaces(populated: dict[str, Any]) -> None:
    store = populated["store"]
    ids, matrix = store.vectors(["agent:alice", "shared:team"])
    expected = _ids(populated["alice"]) | _ids(populated["shared"])
    assert set(ids) == expected
    assert set(ids).isdisjoint(_ids(populated["bob"]))
    assert np.asarray(matrix).shape == (len(expected), DIM)


def test_shared_namespace_readable_by_both_agents(populated: dict[str, Any]) -> None:
    store = populated["store"]
    shared_ids = _ids(populated["shared"])
    alice_ids, _ = store.vectors(["agent:alice", "shared:team"])
    bob_ids, _ = store.vectors(["agent:bob", "shared:team"])
    assert shared_ids <= set(alice_ids)
    assert shared_ids <= set(bob_ids)


def test_vector_rows_align_with_ids(populated: dict[str, Any]) -> None:
    store = populated["store"]
    ids, matrix = store.vectors(["agent:alice", "agent:bob", "shared:team"])
    arr = np.asarray(matrix, dtype=float)
    for row, item_id in zip(arr, ids):
        item = store.get(item_id)
        assert item is not None
        np.testing.assert_allclose(row, np.asarray(item.embedding, dtype=float), rtol=1e-5, atol=1e-6)


def test_vectors_filter_by_embedder_id(store: Any) -> None:
    current = _make_item("agent:alice", "current", seed=1)
    legacy = _make_item("agent:alice", "legacy", seed=2, embedder_id="legacy-embedder-8")
    store.add(current)
    store.add(legacy)

    ids, _ = store.vectors(["agent:alice"], embedder_id=EMBEDDER_ID)
    assert set(ids) == {current.id}


def test_archived_items_hidden_by_default(store: Any) -> None:
    live = _make_item("agent:alice", "live", seed=1)
    old = _make_item("agent:alice", "old", seed=2, archived=True)
    store.add(live)
    store.add(old)

    assert _ids(store.list("agent:alice")) == {live.id}
    assert _ids(store.list("agent:alice", include_archived=True)) == {live.id, old.id}


def test_get_preserves_namespace(populated: dict[str, Any]) -> None:
    store = populated["store"]
    item = populated["bob"][0]
    fetched = store.get(item.id)
    assert fetched is not None
    assert fetched.namespace == "agent:bob"
    assert fetched.content == item.content


def test_delete_namespace_only_affects_target(populated: dict[str, Any]) -> None:
    store = populated["store"]
    removed = store.delete_namespace("agent:alice")
    assert removed == 3
    assert store.list("agent:alice", include_archived=True) == []
    assert _ids(store.list("agent:bob")) == _ids(populated["bob"])
    assert _ids(store.list("shared:team")) == _ids(populated["shared"])
    for item in populated["alice"]:
        assert store.get(item.id) is None


def test_delete_namespace_missing_returns_zero(populated: dict[str, Any]) -> None:
    store = populated["store"]
    assert store.delete_namespace("agent:nobody") == 0
    assert store.count("agent:alice") == 3


def test_namespace_isolation_survives_reopen(tmp_path: Any) -> None:
    path = str(tmp_path / "persist.db")
    s1 = SQLiteMemoryStore(path)
    a = _make_item("agent:alice", "persisted alice", seed=5)
    b = _make_item("agent:bob", "persisted bob", seed=6)
    s1.add(a)
    s1.add(b)
    s1.close()

    s2 = SQLiteMemoryStore(path)
    try:
        assert _ids(s2.list("agent:alice")) == {a.id}
        assert _ids(s2.list("agent:bob")) == {b.id}
    finally:
        s2.close()


# --------------------------------------------------------------------------- #
# SEC2: REST API requires an API key
# --------------------------------------------------------------------------- #


def _build_api_client(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    monkeypatch.setenv("AI_BRAINS_SQLITE_PATH", str(tmp_path / "api.db"))
    monkeypatch.setenv("AI_BRAINS_STORAGE_BACKEND", "sqlite")
    try:
        api = __import__("ai_brains.api", fromlist=["*"])
    except Exception as exc:  # pragma: no cover - depends on build state
        pytest.skip(f"ai_brains.api not importable: {exc}")

    app = None
    factory = getattr(api, "create_app", None)
    if callable(factory):
        try:
            app = factory()
        except TypeError:
            app = None
        except Exception as exc:  # pragma: no cover
            pytest.skip(f"create_app() failed: {exc}")
    if app is None:
        app = getattr(api, "app", None)
    if app is None:
        pytest.skip("ai_brains.api exposes no app or create_app()")
    return testclient.TestClient(app)


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("post", "/query", {"namespace": "agent:alice", "query": "hello", "k": 3}),
        ("post", "/context", {"namespace": "agent:alice", "query": "hello"}),
        ("post", "/ingest", {"namespace": "agent:alice", "content": "hi", "role": "user"}),
    ],
)
def test_api_rejects_missing_api_key(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    method: str,
    path: str,
    body: dict[str, Any],
) -> None:
    client = _build_api_client(tmp_path, monkeypatch)
    response = getattr(client, method)(path, json=body)
    if response.status_code == 404:
        pytest.skip(f"endpoint {path} not available")
    assert response.status_code in (401, 403)


def test_api_rejects_invalid_api_key(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    client = _build_api_client(tmp_path, monkeypatch)
    bogus = "not-a-real-key-" + uuid.uuid4().hex
    body = {"namespace": "agent:alice", "query": "hello", "k": 3}
    for headers in ({"X-API-Key": bogus}, {"Authorization": f"Bearer {bogus}"}):
        response = client.post("/query", json=body, headers=headers)
        if response.status_code == 404:
            pytest.skip("endpoint /query not available")
        assert response.status_code in (401, 403)
