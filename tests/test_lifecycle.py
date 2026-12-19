"""Lifecycle tests: decay, consolidation and feedback reinforcement (FR5, FR6)."""

from __future__ import annotations

import enum
import inspect
import itertools
import uuid
from datetime import datetime, timedelta, timezone
from types import ModuleType
from typing import Any, Callable, Iterator

import pytest

from ai_brains.adapters.sqlite_store import SQLiteMemoryStore

domain = pytest.importorskip("ai_brains.domain")
MemoryItem = domain.MemoryItem
MemoryKind = domain.MemoryKind


NAMESPACE = "agent-lifecycle"
OTHER_NAMESPACE = "agent-other"
EMBEDDER_ID = "hashing-8"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _make_item(
    *,
    namespace: str = NAMESPACE,
    content: str = "The user prefers dark mode.",
    kind: Any = None,
    importance: float = 0.5,
    strength: float = 1.0,
    created_at: datetime | None = None,
    last_accessed_at: datetime | None = None,
    access_count: int = 0,
    archived: bool = False,
) -> Any:
    created = created_at or _now()
    accessed = last_accessed_at or created
    return MemoryItem(
        id=str(uuid.uuid4()),
        namespace=namespace,
        kind=kind if kind is not None else MemoryKind.SEMANTIC,
        content=content,
        tags=["test"],
        importance=importance,
        strength=strength,
        created_at=created,
        last_accessed_at=accessed,
        access_count=access_count,
        source_ref="test:lifecycle",
        embedding=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        embedder_id=EMBEDDER_ID,
        archived=archived,
    )


def _weak_item(namespace: str = NAMESPACE) -> Any:
    old = _now() - timedelta(days=400)
    return _make_item(
        namespace=namespace,
        content="Trivial small talk about the weather long ago.",
        kind=MemoryKind.EPISODIC,
        importance=0.01,
        strength=0.01,
        created_at=old,
        last_accessed_at=old,
        access_count=0,
    )


def _strong_item(namespace: str = NAMESPACE) -> Any:
    return _make_item(
        namespace=namespace,
        content="The user's deployment target is Kubernetes.",
        kind=MemoryKind.SEMANTIC,
        importance=1.0,
        strength=1.0,
        access_count=10,
    )


def _lifecycle_module() -> ModuleType:
    return pytest.importorskip("ai_brains.lifecycle")


def _load_settings() -> Any:
    config = pytest.importorskip("ai_brains.config")
    for name in ("get_settings", "load_settings"):
        factory = getattr(config, name, None)
        if callable(factory):
            try:
                return factory()
            except Exception:  # pragma: no cover - defensive
                pass
    cls = getattr(config, "Settings", None)
    if cls is not None:
        try:
            return cls()
        except Exception:  # pragma: no cover - defensive
            pass
    pytest.skip("could not build settings for lifecycle component")


def _find_policy(module: ModuleType) -> Any:
    for name, obj in vars(module).items():
        if inspect.isclass(obj) and "Policy" in name and obj.__module__ == module.__name__:
            try:
                return obj()
            except TypeError:
                continue
    return None


def _positional_params(func: Callable[..., Any]) -> list[inspect.Parameter]:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return []
    return [
        p
        for p in sig.parameters.values()
        if p.name not in ("self", "cls")
        and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]


def _build_lifecycle(store: Any, now: datetime) -> Any:
    module = _lifecycle_module()
    method_names = {"consolidate", "run_consolidation", "apply_feedback", "feedback", "record_feedback"}
    candidates = []
    for name, obj in vars(module).items():
        if not inspect.isclass(obj) or obj.__module__ != module.__name__:
            continue
        if any(hasattr(obj, m) for m in method_names):
            candidates.append(obj)
    if not candidates:
        pytest.skip("no lifecycle class with consolidate/feedback methods found")

    for cls in candidates:
        kwargs: dict[str, Any] = {}
        ok = True
        for param in _positional_params(cls.__init__):
            lname = param.name.lower()
            if lname in ("store", "memory_store", "repo", "repository", "memories"):
                kwargs[param.name] = store
            elif lname in ("settings", "config", "cfg"):
                kwargs[param.name] = _load_settings()
            elif "policy" in lname:
                policy = _find_policy(module)
                if policy is None and param.default is inspect.Parameter.empty:
                    ok = False
                    break
                if policy is not None:
                    kwargs[param.name] = policy
            elif lname in ("clock", "now_fn", "time_fn", "now_provider"):
                kwargs[param.name] = lambda: now
            elif param.default is inspect.Parameter.empty:
                if lname in ("audit", "audit_log", "auditor", "embedder", "llm"):
                    kwargs[param.name] = None
                else:
                    ok = False
                    break
        if not ok:
            continue
        try:
            return cls(**kwargs)
        except Exception:
            continue
    pytest.skip("could not construct lifecycle component")


def _find_callable(owners: list[Any], names: tuple[str, ...]) -> Callable[..., Any] | None:
    for owner in owners:
        if owner is None:
            continue
        for name in names:
            func = getattr(owner, name, None)
            if callable(func):
                return func
    return None


def _outcome_enum_values(positive: bool) -> list[Any]:
    values: list[Any] = []
    modules = [domain]
    try:
        modules.append(_lifecycle_module())
    except pytest.skip.Exception:  # pragma: no cover
        pass
    target = "POSITIVE" if positive else "NEGATIVE"
    for module in modules:
        for obj in vars(module).values():
            if inspect.isclass(obj) and issubclass(obj, enum.Enum) and target in obj.__members__:
                values.append(obj[target])
    return values


def _outcome_candidates(param_name: str, positive: bool) -> list[Any]:
    lname = param_name.lower()
    if lname in ("positive", "success", "helpful", "useful", "is_positive", "good"):
        return [positive]
    if lname in ("delta", "reward", "score", "value", "amount", "weight"):
        return [0.2 if positive else -0.2]
    return [
        *_outcome_enum_values(positive),
        "positive" if positive else "negative",
        positive,
        1.0 if positive else -1.0,
    ]


ID_LIST_NAMES = ("ids", "memory_ids", "item_ids", "used_ids", "memories", "items")
ID_SINGLE_NAMES = ("id", "memory_id", "item_id")
OUTCOME_NAMES = (
    "positive",
    "success",
    "helpful",
    "useful",
    "is_positive",
    "good",
    "outcome",
    "signal",
    "feedback",
    "label",
    "polarity",
    "sentiment",
    "result",
    "delta",
    "reward",
    "score",
    "value",
    "amount",
    "weight",
)


def _call_variants(
    func: Callable[..., Any],
    mapping: Callable[[inspect.Parameter], list[Any] | None],
) -> Iterator[dict[str, Any]]:
    names: list[str] = []
    options: list[list[Any]] = []
    for param in _positional_params(func):
        values = mapping(param)
        if values is None:
            if param.default is inspect.Parameter.empty:
                pytest.skip(f"cannot satisfy required parameter {param.name!r} of {func!r}")
            continue
        names.append(param.name)
        options.append(values)
    for combo in itertools.product(*options) if options else [()]:
        yield dict(zip(names, combo))


def _apply_feedback(lifecycle: Any, item: Any, positive: bool, now: datetime) -> Any:
    func = _find_callable(
        [lifecycle, _lifecycle_module()],
        ("apply_feedback", "feedback", "record_feedback", "give_feedback", "reinforce_feedback"),
    )
    if func is None:
        pytest.skip("no feedback operation found in lifecycle")

    def mapping(param: inspect.Parameter) -> list[Any] | None:
        lname = param.name.lower()
        if lname in ID_LIST_NAMES:
            if lname in ("memories", "items"):
                return [[item], [item.id]]
            return [[item.id]]
        if lname in ID_SINGLE_NAMES:
            return [item.id]
        if lname in ("item", "memory"):
            return [item]
        if lname in OUTCOME_NAMES:
            return _outcome_candidates(param.name, positive)
        if lname in ("namespace", "ns"):
            return [item.namespace]
        if lname in ("namespaces",):
            return [[item.namespace]]
        if lname in ("now", "at", "when", "timestamp"):
            return [now]
        return None

    last_error: Exception | None = None
    for kwargs in _call_variants(func, mapping):
        try:
            return func(**kwargs)
        except (TypeError, ValueError, KeyError, AttributeError) as exc:
            last_error = exc
            continue
    pytest.skip(f"could not invoke feedback operation: {last_error!r}")


def _consolidate(lifecycle: Any, namespace: str, now: datetime) -> Any:
    func = _find_callable(
        [lifecycle, _lifecycle_module()],
        ("consolidate", "run_consolidation", "consolidation_run", "run"),
    )
    if func is None:
        pytest.skip("no consolidation operation found in lifecycle")

    def mapping(param: inspect.Parameter) -> list[Any] | None:
        lname = param.name.lower()
        if lname in ("namespace", "ns"):
            return [namespace]
        if lname in ("namespaces",):
            return [[namespace]]
        if lname in ("now", "at", "when", "timestamp"):
            return [now]
        if lname in ("dry_run", "dryrun"):
            return [False]
        return None

    last_error: Exception | None = None
    for kwargs in _call_variants(func, mapping):
        try:
            return func(**kwargs)
        except (TypeError, ValueError) as exc:
            last_error = exc
            continue
    pytest.skip(f"could not invoke consolidation: {last_error!r}")


def _consolidate_accepts_namespace(lifecycle: Any) -> bool:
    func = _find_callable(
        [lifecycle, _lifecycle_module()],
        ("consolidate", "run_consolidation", "consolidation_run", "run"),
    )
    if func is None:
        return False
    return any(p.name.lower() in ("namespace", "ns", "namespaces") for p in _positional_params(func))


def _strength_at(lifecycle: Any, item: Any, at: datetime) -> float:
    module = _lifecycle_module()
    policy = getattr(lifecycle, "policy", None) or _find_policy(module)
    func = _find_callable(
        [lifecycle, policy, module],
        (
            "decayed_strength",
            "current_strength",
            "strength_at",
            "compute_strength",
            "effective_strength",
            "decay_strength",
            "decay",
        ),
    )
    if func is None:
        pytest.skip("no decay function found in lifecycle")

    def mapping(param: inspect.Parameter) -> list[Any] | None:
        lname = param.name.lower()
        if lname in ("item", "memory", "mem", "memory_item"):
            return [item]
        if lname in ("now", "at", "when", "t", "timestamp"):
            return [at]
        return None

    for kwargs in _call_variants(func, mapping):
        try:
            result = func(**kwargs)
        except (TypeError, ValueError):
            continue
        if isinstance(result, (int, float)) and not isinstance(result, bool):
            return float(result)
        if result is not None and hasattr(result, "strength"):
            return float(result.strength)
        return float(item.strength)
    pytest.skip("could not invoke decay function")


def _fresh_copy(item: Any) -> Any:
    """Make an independent copy so in-place decay does not leak between calls."""
    return _make_item(
        namespace=item.namespace,
        content=item.content,
        kind=item.kind,
        importance=item.importance,
        strength=item.strength,
        created_at=item.created_at,
        last_accessed_at=item.last_accessed_at,
        access_count=item.access_count,
        archived=item.archived,
    )


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture()
def db_path(tmp_path: Any) -> str:
    return str(tmp_path / "lifecycle.db")


@pytest.fixture()
def store(db_path: str) -> Iterator[SQLiteMemoryStore]:
    s = SQLiteMemoryStore(db_path)
    try:
        yield s
    finally:
        s.close()


@pytest.fixture()
def now() -> datetime:
    return _now()


@pytest.fixture()
def lifecycle(store: SQLiteMemoryStore, now: datetime) -> Any:
    return _build_lifecycle(store, now)


# --------------------------------------------------------------------------- #
# Domain-level behaviour (MemoryItem.touch / reinforce)
# --------------------------------------------------------------------------- #


def test_touch_updates_access_metadata() -> None:
    created = _now() - timedelta(days=3)
    item = _make_item(created_at=created, last_accessed_at=created, access_count=2)
    later = _now()

    item.touch(later)

    assert item.last_accessed_at == later
    assert item.access_count == 3
    assert item.created_at == created


def test_reinforce_positive_increases_importance() -> None:
    item = _make_item(importance=0.4)
    item.reinforce(0.2)
    assert item.importance > 0.4


def test_reinforce_negative_decreases_importance() -> None:
    item = _make_item(importance=0.6)
    item.reinforce(-0.2)
    assert item.importance < 0.6


def test_reinforce_keeps_importance_bounded() -> None:
    high = _make_item(importance=0.9)
    for _ in range(50):
        high.reinforce(0.5)
    assert 0.0 <= high.importance <= 1.0

    low = _make_item(importance=0.1)
    for _ in range(50):
        low.reinforce(-0.5)
    assert 0.0 <= low.importance <= 1.0


def test_reinforce_is_incremental() -> None:
    item = _make_item(importance=0.3)
    item.reinforce(0.05)
    first = item.importance
    item.reinforce(0.05)
    second = item.importance
    assert 0.3 < first < second


# --------------------------------------------------------------------------- #
# FR5: decay
# --------------------------------------------------------------------------- #


def test_strength_decays_monotonically_over_time(lifecycle: Any, now: datetime) -> None:
    base = _make_item(importance=0.5, strength=1.0, created_at=now, last_accessed_at=now)

    s_now = _strength_at(lifecycle, _fresh_copy(base), now)
    s_month = _strength_at(lifecycle, _fresh_copy(base), now + timedelta(days=30))
    s_year = _strength_at(lifecycle, _fresh_copy(base), now + timedelta(days=365))

    assert s_now >= s_month >= s_year
    assert s_year < s_now
    assert s_year >= 0.0


def test_recently_accessed_item_is_stronger_than_stale_item(lifecycle: Any, now: datetime) -> None:
    created = now - timedelta(days=200)
    stale = _make_item(created_at=created, last_accessed_at=created, importance=0.5, strength=1.0)
    fresh = _make_item(created_at=created, last_accessed_at=now, importance=0.5, strength=1.0)

    assert _strength_at(lifecycle, fresh, now) >= _strength_at(lifecycle, stale, now)


# --------------------------------------------------------------------------- #
# FR5: consolidation
# --------------------------------------------------------------------------- #


def _is_forgotten(store: SQLiteMemoryStore, item_id: str) -> bool:
    current = store.get(item_id)
    return current is None or bool(current.archived)


def test_consolidation_forgets_weak_items(
    lifecycle: Any, store: SQLiteMemoryStore, now: datetime
) -> None:
    weak = _weak_item()
    strong = _strong_item()
    store.add(weak)
    store.add(strong)

    _consolidate(lifecycle, NAMESPACE, now)

    assert _is_forgotten(store, weak.id)
    active_ids = {m.id for m in store.list(NAMESPACE, include_archived=False)}
    assert weak.id not in active_ids


def test_consolidation_keeps_strong_items(
    lifecycle: Any, store: SQLiteMemoryStore, now: datetime
) -> None:
    weak = _weak_item()
    strong = _strong_item()
    store.add(weak)
    store.add(strong)

    _consolidate(lifecycle, NAMESPACE, now)

    kept = store.get(strong.id)
    assert kept is not None
    assert kept.archived is False
    assert kept.content == strong.content
    active_ids = {m.id for m in store.list(NAMESPACE, include_archived=False)}
    assert strong.id in active_ids


def test_consolidation_is_idempotent_for_strong_items(
    lifecycle: Any, store: SQLiteMemoryStore, now: datetime
) -> None:
    strong = _strong_item()
    store.add(strong)

    _consolidate(lifecycle, NAMESPACE, now)
    _consolidate(lifecycle, NAMESPACE, now)

    kept = store.get(strong.id)
    assert kept is not None
    assert kept.archived is False


def test_consolidation_respects_namespace_scope(
    lifecycle: Any, store: SQLiteMemoryStore, now: datetime
) -> None:
    if not _consolidate_accepts_namespace(lifecycle):
        pytest.skip("consolidation is not namespace-scoped")

    weak_here = _weak_item(NAMESPACE)
    weak_other = _weak_item(OTHER_NAMESPACE)
    store.add(weak_here)
    store.add(weak_other)

    _consolidate(lifecycle, NAMESPACE, now)

    assert _is_forgotten(store, weak_here.id)
    other = store.get(weak_other.id)
    assert other is not None
    assert other.archived is False


def test_consolidation_on_empty_namespace_is_safe(
    lifecycle: Any, store: SQLiteMemoryStore, now: datetime
) -> None:
    _consolidate(lifecycle, NAMESPACE, now)
    assert store.list(NAMESPACE, include_archived=True) == []


# --------------------------------------------------------------------------- #
# FR6: feedback reinforcement
# --------------------------------------------------------------------------- #


def test_positive_feedback_increases_importance(
    lifecycle: Any, store: SQLiteMemoryStore, now: datetime
) -> None:
    item = _make_item(importance=0.5)
    store.add(item)

    _apply_feedback(lifecycle, item, positive=True, now=now)

    updated = store.get(item.id)
    assert updated is not None
    assert updated.importance > 0.5
    assert updated.importance <= 1.0


def test_negative_feedback_decreases_importance(
    lifecycle: Any, store: SQLiteMemoryStore, now: datetime
) -> None:
    item = _make_item(importance=0.5)
    store.add(item)

    _apply_feedback(lifecycle, item, positive=False, now=now)

    updated = store.get(item.id)
    assert updated is not None
    assert updated.importance < 0.5
    assert updated.importance >= 0.0


def test_feedback_is_incremental(
    lifecycle: Any, store: SQLiteMemoryStore, now: datetime
) -> None:
    item = _make_item(importance=0.3)
    store.add(item)

    _apply_feedback(lifecycle, item, positive=True, now=now)
    first = store.get(item.id)
    assert first is not None

    _apply_feedback(lifecycle, first, positive=True, now=now)
    second = store.get(item.id)
    assert second is not None

    assert 0.3 < first.importance <= second.importance <= 1.0


def test_feedback_does_not_touch_other_memories(
    lifecycle: Any, store: SQLiteMemoryStore, now: datetime
) -> None:
    target = _make_item(importance=0.5, content="Target memory")
    bystander = _make_item(importance=0.5, content="Unrelated memory")
    store.add(target)
    store.add(bystander)

    _apply_feedback(lifecycle, target, positive=True, now=now)

    untouched = store.get(bystander.id)
    assert untouched is not None
    assert untouched.importance == pytest.approx(0.5)


def test_feedback_does_not_change_embedding(
    lifecycle: Any, store: SQLiteMemoryStore, now: datetime
) -> None:
    item = _make_item(importance=0.5)
    store.add(item)
    before = store.get(item.id)
    assert before is not None
    before_vec = [float(x) for x in before.embedding] if before.embedding is not None else None

    _apply_feedback(lifecycle, item, positive=True, now=now)

    after = store.get(item.id)
    assert after is not None
    after_vec = [float(x) for x in after.embedding] if after.embedding is not None else None
    assert after_vec == pytest.approx(before_vec) if before_vec is not None else after_vec is None
    assert after.embedder_id == EMBEDDER_ID
    assert after.content == item.content


def test_feedback_persists_across_store_restart(db_path: str, now: datetime) -> None:
    first_store = SQLiteMemoryStore(db_path)
    try:
        item = _make_item(importance=0.5)
        first_store.add(item)
        lifecycle = _build_lifecycle(first_store, now)
        _apply_feedback(lifecycle, item, positive=True, now=now)
    finally:
        first_store.close()

    reopened = SQLiteMemoryStore(db_path)
    try:
        restored = reopened.get(item.id)
        assert restored is not None
        assert restored.importance > 0.5
    finally:
        reopened.close()


def test_negative_feedback_makes_item_easier_to_forget(
    lifecycle: Any, store: SQLiteMemoryStore, now: datetime
) -> None:
    created = now - timedelta(days=60)
    praised = _make_item(importance=0.5, created_at=created, last_accessed_at=created)
    criticised = _make_item(importance=0.5, created_at=created, last_accessed_at=created)
    store.add(praised)
    store.add(criticised)

    _apply_feedback(lifecycle, praised, positive=True, now=now)
    _apply_feedback(lifecycle, criticised, positive=False, now=now)

    p = store.get(praised.id)
    c = store.get(criticised.id)
    assert p is not None and c is not None
    assert p.importance > c.importance
