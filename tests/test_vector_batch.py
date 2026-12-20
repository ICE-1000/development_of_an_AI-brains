"""Vector batches: SQL-side filtering, the in-memory cache and exact ranking (NFR2).

Retrieval scores a namespace from a :class:`~ai_brains.ports.VectorBatch`
(ids, vectors, importance, last access) instead of loading full items. These
tests pin down that:

* kind and tag filters run in the store and match the service's semantics;
* the SQLite vector cache never serves stale data, whichever way memories
  change (this store, an update, or another connection);
* the service ranks by the exact hybrid score, so a small candidate pool
  cannot drop a recent or important memory.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pytest

from ai_brains.adapters.hashing_embedder import HashingEmbedder
from ai_brains.adapters.sqlite_store import SQLiteMemoryStore
from ai_brains.domain import MemoryItem, MemoryKind
from ai_brains.service import MemoryService, ServiceConfig

NS = "agent-cache"
DIM = 16


def _vec(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _item(seed: int, **overrides: Any) -> MemoryItem:
    fields: dict[str, Any] = {
        "namespace": NS,
        "content": f"memory {seed}",
        "embedding": _vec(seed),
        "embedder_id": "test",
    }
    fields.update(overrides)
    return MemoryItem(**fields)


@pytest.fixture()
def db_path(tmp_path: Any) -> str:
    return str(tmp_path / "batch.db")


@pytest.fixture()
def store(db_path: str) -> Any:
    s = SQLiteMemoryStore(db_path)
    yield s
    s.close()


def _ids(store: SQLiteMemoryStore, **kwargs: Any) -> set[str]:
    return set(store.vector_batch([NS], **kwargs).ids)


# --------------------------------------------------------------------------- #
# Filtering in the store
# --------------------------------------------------------------------------- #


def test_batch_carries_scoring_fields(store: SQLiteMemoryStore) -> None:
    accessed = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    item = _item(1, importance=0.7, last_accessed_at=accessed)
    store.add(item)
    batch = store.vector_batch([NS])
    assert batch.ids == [item.id]
    assert batch.matrix.shape == (1, DIM)
    np.testing.assert_allclose(batch.matrix[0], item.embedding, atol=1e-6)
    assert batch.importance[0] == pytest.approx(0.7)
    assert batch.last_accessed[0] == pytest.approx(accessed.timestamp(), abs=0.01)


def test_kind_filter(store: SQLiteMemoryStore) -> None:
    fact = _item(1, kind=MemoryKind.SEMANTIC)
    howto = _item(2, kind=MemoryKind.PROCEDURAL)
    event = _item(3, kind=MemoryKind.EPISODIC)
    for it in (fact, howto, event):
        store.add(it)
    assert _ids(store, kinds=["semantic"]) == {fact.id}
    assert _ids(store, kinds=[MemoryKind.PROCEDURAL, "EPISODIC"]) == {howto.id, event.id}


def test_tag_filter_requires_every_tag_case_insensitively(store: SQLiteMemoryStore) -> None:
    both = _item(1, tags=["Python", "deploy"])
    one = _item(2, tags=["python"])
    none = _item(3, tags=[])
    for it in (both, one, none):
        store.add(it)
    assert _ids(store, tags=["python"]) == {both.id, one.id}
    assert _ids(store, tags=["PYTHON", "Deploy"]) == {both.id}
    assert _ids(store, tags=["missing"]) == set()


def test_filters_exclude_archived_and_other_embedders(store: SQLiteMemoryStore) -> None:
    live = _item(1)
    archived = _item(2, archived=True)
    foreign = _item(3, embedder_id="other")
    for it in (live, archived, foreign):
        store.add(it)
    assert _ids(store, embedder_id="test") == {live.id}


def test_get_many_skips_missing_ids(store: SQLiteMemoryStore) -> None:
    a, b = _item(1), _item(2)
    store.add(a)
    store.add(b)
    got = store.get_many([a.id, "missing", b.id, a.id])
    assert sorted(i.id for i in got) == sorted([a.id, b.id])


# --------------------------------------------------------------------------- #
# The SQLite vector cache never serves stale data
# --------------------------------------------------------------------------- #


def test_repeated_batches_come_from_the_cache(store: SQLiteMemoryStore) -> None:
    store.add(_item(1))
    first = store.vector_batch([NS])
    assert store.vector_batch([NS]) is first
    assert not first.matrix.flags.writeable


def test_add_and_delete_are_visible(store: SQLiteMemoryStore) -> None:
    a = _item(1)
    store.add(a)
    assert _ids(store) == {a.id}
    b = _item(2)
    store.add(b)
    assert _ids(store) == {a.id, b.id}
    store.delete(a.id)
    assert _ids(store) == {b.id}
    store.delete_namespace(NS)
    assert _ids(store) == set()


def test_scoring_update_is_patched_into_the_cache(store: SQLiteMemoryStore) -> None:
    item = _item(1, importance=0.2)
    store.add(item)
    batch = store.vector_batch([NS])
    later = datetime.now(timezone.utc) + timedelta(days=1)
    item.importance = 0.9
    item.touch(later)
    store.update(item)
    again = store.vector_batch([NS])
    assert again is batch  # patched in place, not reloaded
    assert again.importance[0] == pytest.approx(0.9)
    assert again.last_accessed[0] == pytest.approx(later.timestamp(), abs=0.01)


@pytest.mark.parametrize(
    "change",
    [
        lambda it: setattr(it, "kind", MemoryKind.PROCEDURAL),
        lambda it: setattr(it, "tags", ["other"]),
        lambda it: setattr(it, "archived", True),
        lambda it: setattr(it, "embedding", list(_vec(99))),
    ],
    ids=["kind", "tags", "archived", "embedding"],
)
def test_membership_update_invalidates_the_cache(store: SQLiteMemoryStore, change: Any) -> None:
    item = _item(1, kind=MemoryKind.SEMANTIC, tags=["python"])
    store.add(item)
    before = store.vector_batch([NS], kinds=["semantic"], tags=["python"])
    assert before.ids == [item.id]
    unfiltered = store.vector_batch([NS])

    change(item)
    store.update(item)

    after = store.vector_batch([NS], kinds=["semantic"], tags=["python"])
    current = store.get(item.id)
    still_matches = (
        current.kind == MemoryKind.SEMANTIC and "python" in current.tags and not current.archived
    )
    assert after.ids == ([item.id] if still_matches else [])
    fresh = store.vector_batch([NS])
    if item.id in fresh.ids:
        row = fresh.ids.index(item.id)
        np.testing.assert_allclose(fresh.matrix[row], current.embedding, atol=1e-6)
    assert fresh is not unfiltered


def test_writes_from_another_connection_are_seen(db_path: str) -> None:
    server = SQLiteMemoryStore(db_path)
    cli = SQLiteMemoryStore(db_path)
    try:
        a = _item(1)
        server.add(a)
        assert set(server.vector_batch([NS]).ids) == {a.id}
        b = _item(2)
        cli.add(b)  # e.g. the CLI writing while the API server runs
        assert set(server.vector_batch([NS]).ids) == {a.id, b.id}
        cli.delete(a.id)
        assert set(server.vector_batch([NS]).ids) == {b.id}
    finally:
        cli.close()
        server.close()


def test_cache_can_be_disabled(db_path: str) -> None:
    s = SQLiteMemoryStore(db_path, vector_cache_size=0)
    try:
        s.add(_item(1))
        assert s.vector_batch([NS]) is not s.vector_batch([NS])
    finally:
        s.close()


def test_cache_is_bounded(db_path: str) -> None:
    s = SQLiteMemoryStore(db_path, vector_cache_size=2)
    try:
        for seed in range(3):
            s.add(_item(seed, namespace=f"ns-{seed}"))
        for seed in range(3):
            s.vector_batch([f"ns-{seed}"])
        assert len(s._vector_cache) == 2
    finally:
        s.close()


# --------------------------------------------------------------------------- #
# Exact hybrid ranking in the service
# --------------------------------------------------------------------------- #


def _brute_force_top(svc: MemoryService, query: str, k: int, **filters: Any) -> list[str]:
    """Score every matching item one by one, the slow but obviously right way."""
    now = datetime.now(timezone.utc)
    qvec = svc._embed([svc.redact(query)])[0]
    kinds = {MemoryKind(x) for x in filters.get("kinds", [])} or None
    tags = {t.lower() for t in filters.get("tags", [])} or None
    scored = []
    for it in svc.store.list(NS, False):
        if kinds and it.kind not in kinds:
            continue
        if tags and not tags.issubset({t.lower() for t in it.tags}):
            continue
        sim = float(svc._cosine(np.asarray([it.embedding], dtype=np.float32), qvec)[0])
        cand = svc._score(it, sim, now)
        scored.append((cand.score, cand.similarity, it.id))
    scored.sort(reverse=True)
    return [memory_id for _, _, memory_id in scored[:k]]


@pytest.mark.parametrize(
    "filters",
    [{}, {"kinds": ["semantic"]}, {"tags": ["t1"]}, {"kinds": ["procedural"], "tags": ["t2"]}],
    ids=["none", "kind", "tag", "kind+tag"],
)
def test_service_ranking_is_exact_even_with_a_tiny_pool(store: SQLiteMemoryStore, filters: Any) -> None:
    embedder = HashingEmbedder(dim=64)
    words = "tea coffee python docker deploy server cache port hiking budget".split()
    rng = np.random.default_rng(7)
    now = datetime.now(timezone.utc)
    kinds = list(MemoryKind)
    texts = [" ".join(rng.choice(words, size=5)) + f" n{i}" for i in range(300)]
    for i, (text, vec) in enumerate(zip(texts, embedder.embed(texts))):
        accessed = now - timedelta(hours=float(rng.uniform(0, 400)))
        store.add(
            MemoryItem(
                namespace=NS,
                content=text,
                embedding=vec,
                embedder_id=embedder.id,
                kind=kinds[i % 3],
                tags=[f"t{i % 4}"],
                importance=float(rng.uniform(0, 1)),
                created_at=accessed,
                last_accessed_at=accessed,
            )
        )
    # A pool of exactly k: ranking by similarity alone would miss recent or
    # important memories; ranking by the full score must not.
    config = ServiceConfig(candidate_pool_factor=1, min_candidate_pool=1)
    svc = MemoryService(store, embedder, config=config)
    for query in ("python deploy", "tea hiking", "cache port server"):
        got = [r.item.id for r in svc.query(query, NS, k=5, **filters)]
        assert got == _brute_force_top(svc, query, 5, **filters)
