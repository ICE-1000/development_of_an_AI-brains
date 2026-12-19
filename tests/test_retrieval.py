"""Tests for FR3: hybrid retrieval (vector similarity + recency + importance) with kind and tag filters.

The retrieval component is located dynamically so the tests remain valid even if the
entry point is exposed as a class (e.g. ``Retriever``) or as a module-level function.
"""

from __future__ import annotations

import inspect
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pytest

domain = pytest.importorskip("ai_brains.domain")
retrieval = pytest.importorskip("ai_brains.retrieval")
sqlite_store_mod = pytest.importorskip("ai_brains.adapters.sqlite_store")

MemoryItem = domain.MemoryItem
MemoryKind = domain.MemoryKind
ScoredMemory = getattr(domain, "ScoredMemory", None)
RetrievalTrace = getattr(domain, "RetrievalTrace", None)
SQLiteMemoryStore = sqlite_store_mod.SQLiteMemoryStore


# --------------------------------------------------------------------------- #
# Deterministic test embedder
# --------------------------------------------------------------------------- #

VOCAB: dict[str, int] = {
    "python": 0,
    "coffee": 1,
    "deploy": 2,
    "music": 3,
    "travel": 4,
    "database": 5,
    "garden": 6,
    "chess": 7,
}
DIM = len(VOCAB)
EMBEDDER_ID = "test-keyword-8"


def _unit(index: int) -> list[float]:
    vec = [0.0] * DIM
    vec[index] = 1.0
    return vec


def _mix(weights: dict[str, float]) -> list[float]:
    vec = np.zeros(DIM, dtype=np.float32)
    for word, weight in weights.items():
        vec[VOCAB[word]] = weight
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return [float(x) for x in vec]


class KeywordEmbedder:
    """Maps known keywords onto fixed orthogonal axes; fully deterministic and offline."""

    id = EMBEDDER_ID
    dim = DIM

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for raw in text.lower().split():
                word = raw.strip(".,!?;:'\"()")
                if word in VOCAB:
                    out[row, VOCAB[word]] += 1.0
            norm = float(np.linalg.norm(out[row]))
            if norm > 0:
                out[row] /= norm
        return out


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

NOW = datetime.now(timezone.utc)


def make_item(
    content: str,
    embedding: list[float] | None,
    *,
    namespace: str = "agent-a",
    kind: Any = None,
    tags: Iterable[str] = (),
    importance: float = 0.5,
    age: timedelta = timedelta(0),
    archived: bool = False,
    embedder_id: str = EMBEDDER_ID,
) -> Any:
    ts = NOW - age
    return MemoryItem(
        id=str(uuid.uuid4()),
        namespace=namespace,
        kind=kind if kind is not None else MemoryKind.SEMANTIC,
        content=content,
        tags=list(tags),
        importance=importance,
        strength=1.0,
        created_at=ts,
        last_accessed_at=ts,
        access_count=0,
        source_ref=None,
        embedding=embedding,
        embedder_id=embedder_id,
        archived=archived,
    )


def _accepted(func: Callable[..., Any]) -> tuple[set[str], bool]:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return set(), True
    names = set()
    var_kw = False
    for p in sig.parameters.values():
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            var_kw = True
        elif p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
            names.add(p.name)
    return names, var_kw


def _required(func: Callable[..., Any]) -> set[str]:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return set()
    return {
        p.name
        for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
        and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        and p.name != "self"
    }


def _call(func: Callable[..., Any], candidates: dict[str, Any]) -> Any:
    names, var_kw = _accepted(func)
    kwargs = {k: v for k, v in candidates.items() if var_kw or k in names}
    missing = _required(func) - set(kwargs)
    if missing:
        pytest.skip(f"Cannot satisfy required parameters {sorted(missing)} of {func!r}")
    return func(**kwargs)


def _build_retrieve(store: Any, embedder: Any) -> Callable[..., Any]:
    ctor_args = {
        "store": store,
        "memory_store": store,
        "embedder": embedder,
    }
    for cls_name in ("Retriever", "HybridRetriever", "MemoryRetriever", "HybridScorer"):
        cls = getattr(retrieval, cls_name, None)
        if cls is None or not inspect.isclass(cls):
            continue
        instance = _call(cls, ctor_args)
        for meth in ("retrieve", "search", "query", "top_k"):
            fn = getattr(instance, meth, None)
            if callable(fn):
                return fn
    fn = getattr(retrieval, "retrieve", None)
    if callable(fn):
        return lambda **kw: _call(fn, {**ctor_args, **kw})
    pytest.skip("No retrieval entry point found in ai_brains.retrieval")
    raise AssertionError  # pragma: no cover


def _normalise(result: Any) -> list[Any]:
    """Return the list of included ScoredMemory objects, best first."""
    if RetrievalTrace is not None and isinstance(result, RetrievalTrace):
        return [c for c in result.candidates if getattr(c, "included", True)]
    if isinstance(result, tuple):
        for part in result:
            if isinstance(part, list):
                return _normalise(part)
            if RetrievalTrace is not None and isinstance(part, RetrievalTrace):
                return _normalise(part)
    if isinstance(result, list):
        if result and hasattr(result[0], "included") and hasattr(result[0], "score"):
            included = [r for r in result if r.included]
            return included if included else []
        return result
    if hasattr(result, "candidates"):
        return [c for c in result.candidates if getattr(c, "included", True)]
    raise AssertionError(f"Unrecognised retrieval result type: {type(result)!r}")


def _item_of(scored: Any) -> Any:
    return getattr(scored, "item", scored)


def _contents(results: list[Any]) -> list[str]:
    return [_item_of(r).content for r in results]


class Harness:
    def __init__(self, store: Any) -> None:
        self.store = store
        self.embedder = KeywordEmbedder()
        self._retrieve = _build_retrieve(store, self.embedder)

    def add(self, *items: Any) -> None:
        for item in items:
            self.store.add(item)

    def search(
        self,
        query: str,
        namespaces: list[str] | None = None,
        k: int = 5,
        kinds: list[Any] | None = None,
        tags: list[str] | None = None,
    ) -> list[Any]:
        ns = namespaces or ["agent-a"]
        args: dict[str, Any] = {
            "query": query,
            "text": query,
            "namespaces": ns,
            "k": k,
            "top_k": k,
            "limit": k,
            "kinds": kinds,
            "tags": tags,
            "now": NOW,
        }
        if kinds is None:
            args.pop("kinds")
        if tags is None:
            args.pop("tags")
        return _normalise(_call(self._retrieve, args))


@pytest.fixture()
def store(tmp_path: Path) -> Iterable[Any]:
    s = SQLiteMemoryStore(str(tmp_path / "retrieval.db"))
    try:
        yield s
    finally:
        s.close()


@pytest.fixture()
def h(store: Any) -> Harness:
    return Harness(store)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_empty_namespace_returns_nothing(h: Harness) -> None:
    assert h.search("python") == []


def test_respects_top_k(h: Harness) -> None:
    for i in range(10):
        h.add(make_item(f"python note {i}", _unit(VOCAB["python"])))
    results = h.search("python", k=3)
    assert len(results) == 3


def test_results_sorted_by_score_descending(h: Harness) -> None:
    h.add(
        make_item("python tips", _unit(VOCAB["python"])),
        make_item("python and coffee", _mix({"python": 1.0, "coffee": 1.0})),
        make_item("coffee beans", _unit(VOCAB["coffee"])),
    )
    results = h.search("python", k=3)
    scores = [r.score for r in results if hasattr(r, "score")]
    assert scores == sorted(scores, reverse=True)


def test_similarity_dominates_when_other_factors_equal(h: Harness) -> None:
    h.add(
        make_item("coffee brewing", _unit(VOCAB["coffee"])),
        make_item("python packaging", _unit(VOCAB["python"])),
        make_item("garden planning", _unit(VOCAB["garden"])),
    )
    results = h.search("python", k=3)
    assert results, "expected at least one result"
    assert _item_of(results[0]).content == "python packaging"


def test_partial_match_ranks_between_exact_and_unrelated(h: Harness) -> None:
    h.add(
        make_item("exact", _unit(VOCAB["python"])),
        make_item("partial", _mix({"python": 1.0, "music": 1.0})),
        make_item("unrelated", _unit(VOCAB["chess"])),
    )
    order = _contents(h.search("python", k=3))
    assert order.index("exact") < order.index("partial")
    if "unrelated" in order:
        assert order.index("partial") < order.index("unrelated")


def test_importance_breaks_similarity_ties(h: Harness) -> None:
    h.add(
        make_item("low importance", _unit(VOCAB["deploy"]), importance=0.1),
        make_item("high importance", _unit(VOCAB["deploy"]), importance=0.9),
    )
    order = _contents(h.search("deploy", k=2))
    assert order[0] == "high importance"


def test_recency_breaks_similarity_ties(h: Harness) -> None:
    h.add(
        make_item("old memory", _unit(VOCAB["travel"]), age=timedelta(days=120)),
        make_item("fresh memory", _unit(VOCAB["travel"]), age=timedelta(minutes=5)),
    )
    order = _contents(h.search("travel", k=2))
    assert order[0] == "fresh memory"


def test_score_components_are_reported(h: Harness) -> None:
    h.add(make_item("database indexing", _unit(VOCAB["database"]), importance=0.7))
    results = h.search("database", k=1)
    assert len(results) == 1
    top = results[0]
    if ScoredMemory is not None and not isinstance(top, ScoredMemory):
        pytest.skip("retriever does not return ScoredMemory objects")
    for attr in ("similarity", "recency", "importance", "score"):
        value = getattr(top, attr)
        assert isinstance(value, float)
        assert np.isfinite(value)
    assert top.similarity == pytest.approx(1.0, abs=1e-3)
    assert 0.0 <= top.recency <= 1.0 + 1e-9
    assert 0.0 <= top.importance <= 1.0 + 1e-9


def test_higher_similarity_yields_higher_similarity_component(h: Harness) -> None:
    h.add(
        make_item("exact", _unit(VOCAB["music"])),
        make_item("partial", _mix({"music": 1.0, "chess": 1.0})),
    )
    results = h.search("music", k=2)
    if not results or not hasattr(results[0], "similarity"):
        pytest.skip("retriever does not expose similarity components")
    by_content = {_item_of(r).content: r for r in results}
    assert by_content["exact"].similarity > by_content["partial"].similarity


def test_kind_filter(h: Harness) -> None:
    h.add(
        make_item("episodic python", _unit(VOCAB["python"]), kind=MemoryKind.EPISODIC),
        make_item("semantic python", _unit(VOCAB["python"]), kind=MemoryKind.SEMANTIC),
        make_item("procedural python", _unit(VOCAB["python"]), kind=MemoryKind.PROCEDURAL),
    )
    results = h.search("python", k=5, kinds=[MemoryKind.PROCEDURAL])
    assert _contents(results) == ["procedural python"]
    assert all(_item_of(r).kind == MemoryKind.PROCEDURAL for r in results)


def test_multiple_kind_filter(h: Harness) -> None:
    h.add(
        make_item("episodic", _unit(VOCAB["chess"]), kind=MemoryKind.EPISODIC),
        make_item("semantic", _unit(VOCAB["chess"]), kind=MemoryKind.SEMANTIC),
        make_item("procedural", _unit(VOCAB["chess"]), kind=MemoryKind.PROCEDURAL),
    )
    results = h.search("chess", k=5, kinds=[MemoryKind.EPISODIC, MemoryKind.SEMANTIC])
    assert sorted(_contents(results)) == ["episodic", "semantic"]


def test_tag_filter(h: Harness) -> None:
    h.add(
        make_item("tagged work", _unit(VOCAB["deploy"]), tags=["work", "ops"]),
        make_item("tagged home", _unit(VOCAB["deploy"]), tags=["home"]),
        make_item("untagged", _unit(VOCAB["deploy"])),
    )
    results = h.search("deploy", k=5, tags=["work"])
    assert _contents(results) == ["tagged work"]
    assert all("work" in _item_of(r).tags for r in results)


def test_combined_kind_and_tag_filter(h: Harness) -> None:
    h.add(
        make_item("match", _unit(VOCAB["garden"]), kind=MemoryKind.PROCEDURAL, tags=["howto"]),
        make_item("wrong kind", _unit(VOCAB["garden"]), kind=MemoryKind.EPISODIC, tags=["howto"]),
        make_item("wrong tag", _unit(VOCAB["garden"]), kind=MemoryKind.PROCEDURAL, tags=["diary"]),
    )
    results = h.search("garden", k=5, kinds=[MemoryKind.PROCEDURAL], tags=["howto"])
    assert _contents(results) == ["match"]


def test_namespace_isolation(h: Harness) -> None:
    h.add(
        make_item("mine", _unit(VOCAB["coffee"]), namespace="agent-a"),
        make_item("theirs", _unit(VOCAB["coffee"]), namespace="agent-b"),
    )
    assert _contents(h.search("coffee", namespaces=["agent-a"], k=5)) == ["mine"]
    assert _contents(h.search("coffee", namespaces=["agent-b"], k=5)) == ["theirs"]


def test_multiple_namespaces_are_merged(h: Harness) -> None:
    h.add(
        make_item("private", _unit(VOCAB["coffee"]), namespace="agent-a"),
        make_item("shared", _unit(VOCAB["coffee"]), namespace="team-shared"),
        make_item("other", _unit(VOCAB["coffee"]), namespace="agent-c"),
    )
    results = h.search("coffee", namespaces=["agent-a", "team-shared"], k=5)
    assert sorted(_contents(results)) == ["private", "shared"]


def test_archived_items_are_excluded(h: Harness) -> None:
    h.add(
        make_item("active", _unit(VOCAB["database"])),
        make_item("archived", _unit(VOCAB["database"]), archived=True),
    )
    assert _contents(h.search("database", k=5)) == ["active"]


def test_items_from_other_embedder_are_not_mixed(h: Harness) -> None:
    h.add(
        make_item("compatible", _unit(VOCAB["python"])),
        make_item(
            "incompatible",
            [1.0, 0.0, 0.0, 0.0],
            embedder_id="some-other-embedder-4",
        ),
    )
    contents = _contents(h.search("python", k=5))
    assert "compatible" in contents
    assert "incompatible" not in contents


def test_retrieval_is_deterministic(h: Harness) -> None:
    for i, word in enumerate(["python", "coffee", "deploy", "music"]):
        h.add(
            make_item(
                f"{word} {i}",
                _mix({word: 1.0, "python": 0.5}),
                importance=0.2 + 0.1 * i,
                age=timedelta(hours=i),
            )
        )
    first = _contents(h.search("python", k=4))
    second = _contents(h.search("python", k=4))
    assert first == second


def test_store_survives_reopen(tmp_path: Path) -> None:
    path = str(tmp_path / "persist.db")
    s1 = SQLiteMemoryStore(path)
    try:
        s1.add(make_item("persisted python", _unit(VOCAB["python"])))
    finally:
        s1.close()
    s2 = SQLiteMemoryStore(path)
    try:
        results = Harness(s2).search("python", k=1)
        assert _contents(results) == ["persisted python"]
    finally:
        s2.close()
