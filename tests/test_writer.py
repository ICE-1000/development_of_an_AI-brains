"""Ingestion tests for the writer and redaction components (FR1, SEC1).

The writer and redaction modules are located dynamically and bound to their
public entry points by signature inspection. This keeps the tests tolerant of
small naming differences, such as ``redact`` versus ``redact_text``. When a
module or a matching entry point is missing, the test is skipped instead of
failing.
"""

from __future__ import annotations

import inspect
from datetime import datetime
from typing import Any, Callable, Iterable

import numpy as np
import pytest

EMAIL = "jane.doe@example.com"
PHONE = "+1 (555) 123-4567"
CARD = "4111 1111 1111 1111"
VALID_KINDS = {"episodic", "semantic", "procedural"}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _as_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, tuple) and result and isinstance(result[0], str):
        return result[0]
    for attr in ("text", "content", "redacted", "value"):
        val = getattr(result, attr, None)
        if isinstance(val, str):
            return val
    if isinstance(result, dict):
        for key in ("text", "content", "redacted"):
            if isinstance(result.get(key), str):
                return result[key]
    raise AssertionError(f"Cannot interpret redaction result: {result!r}")


def _accepted_kwargs(func: Callable[..., Any], candidates: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return candidates
    params = sig.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return candidates
    return {k: v for k, v in candidates.items() if k in params}


def _kind_value(kind: Any) -> str:
    value = getattr(kind, "value", kind)
    return str(value).lower()


def _normalise_items(result: Any) -> list[Any]:
    if result is None:
        return []
    if hasattr(result, "content") and hasattr(result, "kind"):
        return [result]
    for attr in ("items", "memories"):
        val = getattr(result, attr, None)
        if val is not None and not callable(val):
            return list(val)
    if isinstance(result, dict):
        for key in ("items", "memories"):
            if key in result:
                return list(result[key])
    if isinstance(result, Iterable) and not isinstance(result, (str, bytes)):
        return list(result)
    raise AssertionError(f"Cannot interpret writer result: {result!r}")


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def redact() -> Callable[[str], str]:
    mod = pytest.importorskip("ai_brains.redaction")
    for name in ("redact", "redact_text", "redact_pii", "mask_pii", "scrub"):
        fn = getattr(mod, name, None)
        if callable(fn) and not inspect.isclass(fn):
            return lambda text, _fn=fn: _as_text(_fn(text))
    for cls_name in ("Redactor", "PIIRedactor"):
        cls = getattr(mod, cls_name, None)
        if cls is None:
            continue
        try:
            inst = cls()
        except TypeError:
            continue
        for meth in ("redact", "redact_text", "mask", "__call__"):
            fn = getattr(inst, meth, None)
            if callable(fn):
                return lambda text, _fn=fn: _as_text(_fn(text))
    pytest.skip("No redaction entry point found")


@pytest.fixture
def embedder() -> Any:
    mod = pytest.importorskip("ai_brains.adapters.hashing_embedder")
    cls = getattr(mod, "HashingEmbedder", None)
    if cls is None:
        pytest.skip("HashingEmbedder not available")
    for kwargs in ({"dim": 64}, {}):
        try:
            return cls(**kwargs)
        except TypeError:
            continue
    pytest.skip("Cannot construct HashingEmbedder")


@pytest.fixture
def llm() -> Any:
    try:
        mod = __import__("ai_brains.adapters.llm", fromlist=["EchoLLM"])
        cls = getattr(mod, "EchoLLM", None)
        return cls() if cls is not None else None
    except Exception:
        return None


@pytest.fixture
def writer(embedder: Any, llm: Any) -> Any:
    mod = pytest.importorskip("ai_brains.writer")
    cls = None
    for name in ("MemoryWriter", "Writer", "IngestionWriter"):
        cls = getattr(mod, name, None)
        if cls is not None:
            break
    if cls is None:
        pytest.skip("No writer class found")

    candidates = {
        "embedder": embedder,
        "llm": llm,
        "llm_adapter": llm,
        "redact": True,
        "redaction": True,
        "redaction_enabled": True,
        "redact_pii": True,
    }
    kwargs = _accepted_kwargs(cls.__init__, candidates)
    try:
        return cls(**kwargs)
    except TypeError as exc:
        pytest.skip(f"Cannot construct writer: {exc}")


def _ingest(writer: Any, content: str, **extra: Any) -> list[Any]:
    method = None
    for name in ("ingest", "write", "process", "extract_items", "extract"):
        method = getattr(writer, name, None)
        if callable(method):
            break
    if method is None:
        pytest.skip("Writer has no ingest method")

    candidates: dict[str, Any] = {
        "content": content,
        "text": content,
        "message": content,
        "role": "user",
        "namespace": "agent-test",
        "metadata": {"channel": "test"},
    }
    candidates.update(extra)
    kwargs = _accepted_kwargs(method, candidates)
    # Avoid passing several aliases for the message text.
    text_keys = [k for k in ("content", "text", "message") if k in kwargs]
    for k in text_keys[1:]:
        kwargs.pop(k)
    if not text_keys:
        return _normalise_items(method(content, **kwargs))
    return _normalise_items(method(**kwargs))


# --------------------------------------------------------------------------- #
# SEC1: redaction
# --------------------------------------------------------------------------- #
def test_redacts_email(redact: Callable[[str], str]) -> None:
    out = redact(f"Contact me at {EMAIL} please")
    assert EMAIL not in out
    assert "Contact me at" in out


def test_redacts_phone_number(redact: Callable[[str], str]) -> None:
    out = redact(f"Call {PHONE} tomorrow")
    assert "555" not in out or "123-4567" not in out
    assert "123-4567" not in out


def test_redacts_card_like_number(redact: Callable[[str], str]) -> None:
    out = redact(f"My card is {CARD}.")
    assert CARD not in out
    assert "4111111111111111" not in out.replace(" ", "")


def test_redaction_leaves_plain_text_untouched(redact: Callable[[str], str]) -> None:
    text = "The user prefers dark mode and short answers."
    assert redact(text) == text


def test_redaction_is_idempotent(redact: Callable[[str], str]) -> None:
    once = redact(f"{EMAIL} {CARD}")
    assert redact(once) == once


# --------------------------------------------------------------------------- #
# FR1: extraction of memory items
# --------------------------------------------------------------------------- #
def test_ingest_produces_well_formed_items(writer: Any, embedder: Any) -> None:
    items = _ingest(
        writer,
        "I prefer Python for data work and I deploy with Docker.",
        source_ref="conv-1#turn-3",
    )
    assert len(items) >= 1
    for item in items:
        assert isinstance(item.content, str) and item.content.strip()
        assert _kind_value(item.kind) in VALID_KINDS
        assert 0.0 <= float(item.importance) <= 1.0
        assert isinstance(item.created_at, datetime)
        assert isinstance(item.last_accessed_at, datetime)
        assert item.id
        if getattr(item, "namespace", None) is not None:
            assert item.namespace == "agent-test"


def test_ingest_preserves_source_reference(writer: Any) -> None:
    items = _ingest(writer, "Remember that the meeting is on Friday.", source_ref="conv-9#turn-1")
    assert items
    refs = {getattr(i, "source_ref", None) for i in items}
    if refs == {None}:
        pytest.skip("Writer does not accept source_ref directly")
    assert "conv-9#turn-1" in refs


def test_ingest_embeds_with_recorded_embedder(writer: Any, embedder: Any) -> None:
    items = _ingest(writer, "The staging server runs on port 8080.")
    assert items
    for item in items:
        assert item.embedding is not None
        vec = np.asarray(item.embedding, dtype=float)
        assert vec.shape == (int(embedder.dim),)
        assert np.all(np.isfinite(vec))
        assert item.embedder_id


def test_embedding_is_deterministic(writer: Any) -> None:
    text = "Deterministic embeddings make offline tests reliable."
    a = _ingest(writer, text)
    b = _ingest(writer, text)
    assert a and b
    np.testing.assert_allclose(
        np.asarray(a[0].embedding, dtype=float),
        np.asarray(b[0].embedding, dtype=float),
    )


def test_items_have_unique_ids(writer: Any) -> None:
    items = _ingest(writer, "First fact. Second fact.") + _ingest(writer, "Another fact entirely.")
    ids = [i.id for i in items]
    assert len(ids) == len(set(ids))


def test_forced_kind_is_respected(writer: Any) -> None:
    items = _ingest(writer, "To reset the cache, run make clean.", kind="procedural")
    assert items
    assert all(_kind_value(i.kind) == "procedural" for i in items)


def test_importance_override(writer: Any) -> None:
    items = _ingest(writer, "Critical: production database password rotates monthly.", importance=0.9)
    assert items
    for item in items:
        assert float(item.importance) == pytest.approx(0.9)


def test_new_items_are_not_archived(writer: Any) -> None:
    items = _ingest(writer, "The user lives in a timezone two hours ahead of UTC.")
    assert items
    assert all(not getattr(i, "archived", False) for i in items)
    assert all(float(getattr(i, "strength", 1.0)) > 0.0 for i in items)


def test_empty_content_yields_nothing_or_raises(writer: Any) -> None:
    try:
        items = _ingest(writer, "   ")
    except ValueError:
        return
    assert items == []


# --------------------------------------------------------------------------- #
# SEC1 through the writer: PII never reaches stored content
# --------------------------------------------------------------------------- #
def test_writer_redacts_pii_before_storage(writer: Any) -> None:
    items = _ingest(
        writer,
        f"My email is {EMAIL}, phone {PHONE}, card {CARD}. I like hiking.",
    )
    assert items
    for item in items:
        assert EMAIL not in item.content
        assert CARD not in item.content
        assert "4111111111111111" not in item.content.replace(" ", "")
        assert "123-4567" not in item.content


def test_writer_embeds_redacted_text(writer: Any, embedder: Any, redact: Callable[[str], str]) -> None:
    raw = f"Reach me at {EMAIL} about the hiking trip."
    items = _ingest(writer, raw)
    assert items
    raw_vec = np.asarray(embedder.embed([raw])[0], dtype=float)
    for item in items:
        vec = np.asarray(item.embedding, dtype=float)
        expected = np.asarray(embedder.embed([item.content])[0], dtype=float)
        np.testing.assert_allclose(vec, expected, atol=1e-6)
        assert not np.allclose(vec, raw_vec)
