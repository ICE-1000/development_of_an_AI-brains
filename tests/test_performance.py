"""Retrieval latency benchmark covering NFR2.

NFR2: retrieval over 10,000 memories in one namespace completes in under
200 ms on a typical laptop.

The benchmark seeds a store with 10,000 memory items that carry
deterministic, unit-normalised embeddings. It then times the retrieval
hot path:

* loading the candidate vectors for the namespace,
* computing the hybrid score (vector similarity, recency, importance),
* selecting the top-k items.

The SQLite backend always runs. The PostgreSQL backend runs only when the
``AI_BRAINS_TEST_POSTGRES_URL`` environment variable is set.

On slow shared CI runners, set ``AI_BRAINS_PERF_FACTOR`` (for example
``2.0``) to scale the latency budget. The default factor is ``1.0``, which
applies the NFR2 budget unchanged.
"""

from __future__ import annotations

import math
import os
import statistics
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterator

import numpy as np
import pytest

from ai_brains.adapters import sqlite_store as sqlite_store_module
from ai_brains.adapters.sqlite_store import SQLiteMemoryStore

N_ITEMS = 10_000
DIM = 384
TOP_K = 10
RUNS = 7
BUDGET_SECONDS = 0.200 * float(os.environ.get("AI_BRAINS_PERF_FACTOR", "1.0"))
EMBEDDER_ID = f"perf-test-random:{DIM}"
RECENCY_HALF_LIFE_HOURS = 72.0
W_SIMILARITY, W_RECENCY, W_IMPORTANCE = 0.6, 0.2, 0.2

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


# --------------------------------------------------------------------------- #
# Domain resolution
# --------------------------------------------------------------------------- #


def _resolve(name: str) -> Any:
    """Find a domain type.

    The store adapter module imports the domain types, so look there first.
    Fall back to the package's lazy top-level exports.
    """
    obj = getattr(sqlite_store_module, name, None)
    if obj is not None:
        return obj
    import ai_brains

    try:
        return getattr(ai_brains, name)
    except AttributeError:  # pragma: no cover - defensive
        pytest.skip(f"domain type {name!r} is not importable")


MemoryItem = _resolve("MemoryItem")
MemoryKind = _resolve("MemoryKind")


def _kind_values() -> list[Any]:
    try:
        return [MemoryKind.EPISODIC, MemoryKind.SEMANTIC, MemoryKind.PROCEDURAL]
    except AttributeError:  # pragma: no cover - defensive
        return list(MemoryKind)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #


class Dataset:
    def __init__(self, namespace: str, embeddings: np.ndarray, ids: list[str]) -> None:
        self.namespace = namespace
        self.embeddings = embeddings
        self.ids = ids


def _make_embeddings(n: int, dim: int, seed: int = 1234) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((n, dim)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return mat


def _make_item(
    idx: int, namespace: str, embedding: np.ndarray, now: datetime, kinds: list[Any]
) -> Any:
    created = now - timedelta(minutes=idx % (60 * 24 * 30))
    return MemoryItem(
        id=f"perf-{idx:05d}-{uuid.uuid4().hex[:8]}",
        namespace=namespace,
        kind=kinds[idx % len(kinds)],
        content=f"synthetic memory number {idx} about topic {idx % 97}",
        tags=[f"topic-{idx % 97}", "perf"],
        importance=((idx * 37) % 100) / 100.0,
        strength=1.0,
        created_at=created,
        last_accessed_at=created,
        access_count=idx % 5,
        source_ref=f"perf:{idx}",
        embedding=[float(x) for x in embedding],
        embedder_id=EMBEDDER_ID,
        archived=False,
    )


def _seed(store: Any, namespace: str) -> Dataset:
    embeddings = _make_embeddings(N_ITEMS, DIM)
    now = datetime.now(timezone.utc)
    kinds = _kind_values()
    ids: list[str] = []
    for i in range(N_ITEMS):
        item = _make_item(i, namespace, embeddings[i], now, kinds)
        store.add(item)
        ids.append(item.id)
    return Dataset(namespace, embeddings, ids)


# --------------------------------------------------------------------------- #
# Store fixtures
# --------------------------------------------------------------------------- #


def _sqlite_factory(tmp_dir: str) -> Callable[[], Any]:
    path = os.path.join(tmp_dir, "perf.sqlite3")
    return lambda: SQLiteMemoryStore(path)


def _postgres_factory() -> Callable[[], Any] | None:
    dsn = os.environ.get("AI_BRAINS_TEST_POSTGRES_URL")
    if not dsn:
        return None
    from ai_brains.adapters.postgres_store import PostgresMemoryStore

    return lambda: PostgresMemoryStore(dsn)


BACKENDS = ["sqlite", "postgres"]


@pytest.fixture(scope="module", params=BACKENDS)
def seeded(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[tuple[Any, Dataset]]:
    if request.param == "sqlite":
        factory: Callable[[], Any] | None = _sqlite_factory(
            str(tmp_path_factory.mktemp("perf"))
        )
    else:
        factory = _postgres_factory()
        if factory is None:
            pytest.skip("AI_BRAINS_TEST_POSTGRES_URL not set")

    store = factory()
    namespace = f"perf-{uuid.uuid4().hex[:12]}"
    try:
        dataset = _seed(store, namespace)
        yield store, dataset
    finally:
        try:
            store.delete_namespace(namespace)
        finally:
            close = getattr(store, "close", None)
            if callable(close):
                close()


# --------------------------------------------------------------------------- #
# Retrieval hot path
# --------------------------------------------------------------------------- #


def _recency(ts: datetime, now: datetime) -> float:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    age_h = max((now - ts).total_seconds(), 0.0) / 3600.0
    return math.exp(-math.log(2) * age_h / RECENCY_HALF_LIFE_HOURS)


def _vector_topk(store: Any, namespace: str, query: np.ndarray, k: int) -> list[str]:
    ids, mat = store.vectors([namespace])
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1)
    norms[norms == 0] = 1.0
    sims = (mat @ query) / norms
    k = min(k, len(ids))
    top = np.argpartition(-sims, k - 1)[:k]
    top = top[np.argsort(-sims[top])]
    return [ids[i] for i in top]


def _hybrid_topk(store: Any, namespace: str, query: np.ndarray, k: int) -> list[str]:
    now = datetime.now(timezone.utc)
    items = store.list(namespace, include_archived=False)
    ids = [it.id for it in items]
    mat = np.asarray([it.embedding for it in items], dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1)
    norms[norms == 0] = 1.0
    sims = (mat @ query) / norms
    sims01 = (sims + 1.0) / 2.0
    recency = np.fromiter(
        (_recency(it.last_accessed_at, now) for it in items),
        dtype=np.float32,
        count=len(items),
    )
    importance = np.fromiter(
        (float(it.importance) for it in items), dtype=np.float32, count=len(items)
    )
    score = W_SIMILARITY * sims01 + W_RECENCY * recency + W_IMPORTANCE * importance
    k = min(k, len(ids))
    top = np.argpartition(-score, k - 1)[:k]
    top = top[np.argsort(-score[top])]
    return [ids[i] for i in top]


def _time(fn: Callable[[], Any], runs: int = RUNS) -> tuple[float, Any]:
    fn()  # warm-up (page cache, prepared statements, numpy init)
    samples: list[float] = []
    result: Any = None
    for _ in range(runs):
        t0 = time.perf_counter()
        result = fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples), result


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_seeded_namespace_has_10k_items(seeded: tuple[Any, Dataset]) -> None:
    store, ds = seeded
    assert store.count(ds.namespace) == N_ITEMS
    ids, mat = store.vectors([ds.namespace])
    assert len(ids) == N_ITEMS
    assert np.asarray(mat).shape == (N_ITEMS, DIM)


def test_vector_retrieval_under_budget(seeded: tuple[Any, Dataset]) -> None:
    store, ds = seeded
    target = 4321
    query = ds.embeddings[target]

    median, top = _time(lambda: _vector_topk(store, ds.namespace, query, TOP_K))

    assert top[0] == ds.ids[target], "exact-match vector must rank first"
    assert len(top) == TOP_K
    assert median < BUDGET_SECONDS, (
        f"vector retrieval over {N_ITEMS} items took {median * 1000:.1f} ms "
        f"(budget {BUDGET_SECONDS * 1000:.0f} ms)"
    )


def test_hybrid_retrieval_under_budget(seeded: tuple[Any, Dataset]) -> None:
    store, ds = seeded
    rng = np.random.default_rng(99)
    query = rng.standard_normal(DIM).astype(np.float32)
    query /= np.linalg.norm(query)

    median, top = _time(lambda: _hybrid_topk(store, ds.namespace, query, TOP_K))

    assert len(top) == TOP_K
    assert len(set(top)) == TOP_K
    assert median < BUDGET_SECONDS, (
        f"hybrid retrieval over {N_ITEMS} items took {median * 1000:.1f} ms "
        f"(budget {BUDGET_SECONDS * 1000:.0f} ms)"
    )


def test_vectors_filtered_by_embedder_id(seeded: tuple[Any, Dataset]) -> None:
    store, ds = seeded
    ids, mat = store.vectors([ds.namespace], embedder_id=EMBEDDER_ID)
    assert len(ids) == N_ITEMS
    other_ids, other_mat = store.vectors([ds.namespace], embedder_id="other-embedder:8")
    assert len(other_ids) == 0
    assert np.asarray(other_mat).shape[0] == 0
