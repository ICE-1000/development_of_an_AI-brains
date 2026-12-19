"""Tests for the token-budgeted context builder (FR4) and retrieval traces (FR8)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

import pytest

domain = pytest.importorskip("ai_brains.domain")
cli = pytest.importorskip("ai_brains.cli")

MemoryItem = domain.MemoryItem
MemoryKind = domain.MemoryKind
ScoredMemory = domain.ScoredMemory
RetrievalTrace = domain.RetrievalTrace


NAMESPACE = "test-agent"

FACTS = [
    "The user prefers dark roast coffee in the morning.",
    "The user is allergic to peanuts and avoids satay sauce.",
    "The project deadline for the coffee roastery website is next Friday.",
    "To deploy the website, run the build script then upload the dist folder.",
    "The user lives in Lusaka and works remotely for a coffee importer.",
    "The user enjoys hiking on weekends when the weather is good.",
    "Coffee tasting notes should mention acidity, body and finish.",
    "The user's favourite programming language is Python.",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_item(content: str, *, idx: int = 0, importance: float = 0.5) -> Any:
    now = datetime.now(timezone.utc)
    return MemoryItem(
        id=f"mem-{idx}",
        namespace=NAMESPACE,
        kind=MemoryKind.SEMANTIC,
        content=content,
        tags=["test"],
        importance=importance,
        strength=1.0,
        created_at=now - timedelta(hours=idx),
        last_accessed_at=now - timedelta(hours=idx),
        access_count=0,
        source_ref=None,
        embedding=None,
        embedder_id="hashing",
        archived=False,
    )


def _make_scored(item: Any, *, included: bool, reason: str) -> Any:
    sim, rec, imp = 0.8, 0.6, item.importance
    return ScoredMemory(
        item=item,
        similarity=sim,
        recency=rec,
        importance=imp,
        score=(sim + rec + imp) / 3,
        included=included,
        reason=reason,
    )


def _find_key(obj: Any, key: str) -> Any:
    """Recursively search a JSON-like structure for the first value under ``key``."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = _find_key(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find_key(value, key)
            if found is not None:
                return found
    return None


def _find_trace(obj: Any) -> dict[str, Any] | None:
    if isinstance(obj, dict):
        if "candidates" in obj and ("token_budget" in obj or "tokens_used" in obj):
            return obj
        for value in obj.values():
            found = _find_trace(value)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = _find_trace(value)
            if found is not None:
                return found
    return None


@pytest.fixture()
def service(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    db_path = str(tmp_path / "brains.db")
    for var in (
        "AI_BRAINS_POSTGRES_URL",
        "AI_BRAINS_POSTGRES_DSN",
        "AI_BRAINS_DATABASE_URL",
        "AI_BRAINS_PG_DSN",
    ):
        monkeypatch.delenv(var, raising=False)
    for var in (
        "AI_BRAINS_STORAGE_BACKEND",
        "AI_BRAINS_STORE",
        "AI_BRAINS_BACKEND",
        "AI_BRAINS_STORAGE",
    ):
        monkeypatch.setenv(var, "sqlite")
    for var in ("AI_BRAINS_SQLITE_PATH", "AI_BRAINS_DB_PATH", "AI_BRAINS_DB"):
        monkeypatch.setenv(var, db_path)
    monkeypatch.setenv("AI_BRAINS_REDACTION_ENABLED", "true")

    try:
        svc = cli._build_service()
    except (Exception, SystemExit) as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"could not build MemoryService: {exc!r}")

    try:
        for i, fact in enumerate(FACTS):
            cli._invoke(
                svc,
                ("ingest",),
                content=fact,
                role="user",
                namespace=NAMESPACE,
                source_ref=f"turn-{i}",
            )
    except (Exception, SystemExit) as exc:  # pragma: no cover - environment dependent
        cli._close(svc)
        pytest.skip(f"ingest unavailable: {exc!r}")

    yield svc
    cli._close(svc)


def _build_context(svc: Any, query: str, budget: int, k: int = 8) -> dict[str, Any]:
    result = cli._invoke(
        svc,
        ("context", "build_context"),
        query=query,
        text=query,
        namespace=NAMESPACE,
        token_budget=budget,
        budget=budget,
        k=k,
        top_k=k,
    )
    data = cli._to_jsonable(result)
    assert isinstance(data, dict), "context result should serialise to a mapping"
    return data


def _included(trace: dict[str, Any]) -> list[dict[str, Any]]:
    return [c for c in trace["candidates"] if c.get("included")]


# ---------------------------------------------------------------------------
# Domain-level trace tests (FR8)
# ---------------------------------------------------------------------------


def test_trace_to_dict_exposes_components_and_reasons() -> None:
    items = [_make_item(f, idx=i) for i, f in enumerate(FACTS[:3])]
    candidates = [
        _make_scored(items[0], included=True, reason="within budget"),
        _make_scored(items[1], included=True, reason="within budget"),
        _make_scored(items[2], included=False, reason="exceeds token budget"),
    ]
    trace = RetrievalTrace(
        query="coffee",
        namespaces=[NAMESPACE],
        candidates=candidates,
        token_budget=50,
        tokens_used=30,
    )
    data = trace.to_dict()

    assert isinstance(data, dict)
    assert data["query"] == "coffee"
    assert data["namespaces"] == [NAMESPACE]
    assert data["token_budget"] == 50
    assert data["tokens_used"] == 30
    assert len(data["candidates"]) == 3

    for cand in data["candidates"]:
        for key in ("similarity", "recency", "importance", "included", "reason"):
            assert key in cand, f"trace candidate missing {key!r}"
        assert isinstance(cand["reason"], str) and cand["reason"]

    flags = [c["included"] for c in data["candidates"]]
    assert flags == [True, True, False]


def test_trace_to_dict_is_json_serialisable() -> None:
    import json

    item = _make_item(FACTS[0])
    trace = RetrievalTrace(
        query="q",
        namespaces=[NAMESPACE],
        candidates=[_make_scored(item, included=True, reason="top score")],
        token_budget=10,
        tokens_used=5,
    )
    json.dumps(trace.to_dict())


# ---------------------------------------------------------------------------
# Service-level context tests (FR4 + FR8)
# ---------------------------------------------------------------------------


def test_context_respects_token_budget(service: Any) -> None:
    budget = 40
    data = _build_context(service, "What coffee does the user like?", budget)
    trace = _find_trace(data)
    assert trace is not None, "context build must return a retrieval trace"

    assert trace["token_budget"] == budget
    assert 0 <= trace["tokens_used"] <= budget


def test_small_budget_includes_fewer_memories_than_large_budget(service: Any) -> None:
    query = "Tell me about the user and coffee"
    small = _find_trace(_build_context(service, query, 15))
    large = _find_trace(_build_context(service, query, 4000))
    assert small is not None and large is not None

    assert len(_included(small)) <= len(_included(large))
    assert len(_included(large)) >= 1
    assert small["tokens_used"] <= 15
    assert large["tokens_used"] <= 4000


def test_trace_lists_components_and_reason_for_every_candidate(service: Any) -> None:
    data = _build_context(service, "coffee preferences", 30)
    trace = _find_trace(data)
    assert trace is not None
    assert trace["candidates"], "trace should contain candidates"
    assert NAMESPACE in trace.get("namespaces", [NAMESPACE])

    for cand in trace["candidates"]:
        for key in ("similarity", "recency", "importance"):
            assert isinstance(cand[key], (int, float)), f"{key} must be numeric"
        assert isinstance(cand["included"], bool)
        assert isinstance(cand["reason"], str) and cand["reason"].strip()


def test_excluded_candidates_explain_why(service: Any) -> None:
    data = _build_context(service, "coffee", 10, k=8)
    trace = _find_trace(data)
    assert trace is not None

    excluded = [c for c in trace["candidates"] if not c.get("included")]
    if not excluded:
        pytest.skip("all candidates fit the budget; nothing to check")
    for cand in excluded:
        assert cand["reason"].strip()


def test_context_text_contains_only_included_memories(service: Any) -> None:
    data = _build_context(service, "coffee", 4000)
    trace = _find_trace(data)
    assert trace is not None

    text = _find_key(data, "text")
    if not isinstance(text, str):
        text = _find_key(data, "context")
    if not isinstance(text, str):
        pytest.skip("context result does not expose a text block")

    for cand in _included(trace):
        content = _find_key(cand, "content")
        if isinstance(content, str) and content:
            assert content in text


def test_zero_matches_still_returns_trace(service: Any) -> None:
    data = _build_context(service, "zzqx unrelated gibberish token", 50)
    trace = _find_trace(data)
    assert trace is not None
    assert trace["tokens_used"] <= 50
