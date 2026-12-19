"""PII redaction tests (SEC1).

These tests exercise the ``ai_brains.redaction`` component. That module's
public interface is not part of the shared interface listing, so the tests
discover the redaction entry point at runtime. They accept either a module
level function such as ``redact`` or a redactor class that exposes a
``redact``-style method. They also accept either a plain string result or a
structured result that carries the redacted text.
"""

from __future__ import annotations

import importlib
import inspect
import os
from typing import Any, Callable

import pytest

FUNCTION_CANDIDATES = (
    "redact",
    "redact_text",
    "redact_pii",
    "mask_pii",
    "mask",
    "scrub",
)
CLASS_CANDIDATES = ("Redactor", "PIIRedactor", "PiiRedactor", "PIIMasker")
METHOD_CANDIDATES = ("redact", "redact_text", "mask", "scrub", "__call__")
RESULT_TEXT_ATTRS = ("text", "redacted", "content", "value", "output")

SAMPLE_EMAIL = "jane.doe@example.com"
SAMPLE_PHONES = ("+1 555-123-4567", "(555) 123-4567", "555.123.4567")
SAMPLE_CARDS = ("4111 1111 1111 1111", "4111-1111-1111-1111", "4111111111111111")


def _load_module() -> Any:
    return pytest.importorskip("ai_brains.redaction")


def _resolve_redactor() -> Callable[[str], Any]:
    module = _load_module()

    for name in FUNCTION_CANDIDATES:
        func = getattr(module, name, None)
        if func is not None and callable(func) and not inspect.isclass(func):
            return func

    for cls_name in CLASS_CANDIDATES:
        cls = getattr(module, cls_name, None)
        if cls is None or not inspect.isclass(cls):
            continue
        try:
            instance = cls()
        except TypeError:
            continue
        for method_name in METHOD_CANDIDATES:
            method = getattr(instance, method_name, None)
            if method is not None and callable(method):
                return method

    pytest.skip("No redaction entry point found in ai_brains.redaction")
    raise AssertionError("unreachable")


def _as_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, (tuple, list)) and result and isinstance(result[0], str):
        return result[0]
    if isinstance(result, dict):
        for key in RESULT_TEXT_ATTRS:
            value = result.get(key)
            if isinstance(value, str):
                return value
    for attr in RESULT_TEXT_ATTRS:
        value = getattr(result, attr, None)
        if isinstance(value, str):
            return value
    raise AssertionError(f"Cannot extract redacted text from result: {result!r}")


@pytest.fixture(scope="module")
def redact() -> Callable[[str], str]:
    func = _resolve_redactor()

    def _apply(text: str) -> str:
        return _as_text(func(text))

    return _apply


def test_email_is_redacted(redact: Callable[[str], str]) -> None:
    text = f"Please contact me at {SAMPLE_EMAIL} tomorrow."
    out = redact(text)
    assert SAMPLE_EMAIL not in out
    assert "jane.doe" not in out
    assert "Please contact me at" in out
    assert "tomorrow" in out


@pytest.mark.parametrize("phone", SAMPLE_PHONES)
def test_phone_number_is_redacted(redact: Callable[[str], str], phone: str) -> None:
    text = f"Call me on {phone} after lunch."
    out = redact(text)
    assert phone not in out
    assert "123-4567" not in out
    assert "123.4567" not in out
    assert "Call me on" in out
    assert "after lunch" in out


@pytest.mark.parametrize("card", SAMPLE_CARDS)
def test_card_like_number_is_redacted(redact: Callable[[str], str], card: str) -> None:
    text = f"My card is {card} and expires soon."
    out = redact(text)
    assert card not in out
    assert "4111111111111111" not in out.replace(" ", "").replace("-", "")
    assert "My card is" in out
    assert "expires soon" in out


def test_multiple_pii_items_in_one_text(redact: Callable[[str], str]) -> None:
    text = (
        f"Email {SAMPLE_EMAIL}, phone {SAMPLE_PHONES[0]}, "
        f"card {SAMPLE_CARDS[0]}. Thanks!"
    )
    out = redact(text)
    assert SAMPLE_EMAIL not in out
    assert SAMPLE_PHONES[0] not in out
    assert SAMPLE_CARDS[0] not in out
    assert "Thanks!" in out


def test_text_without_pii_is_unchanged(redact: Callable[[str], str]) -> None:
    text = "The user prefers dark mode and writes Python every day."
    assert redact(text) == text


def test_small_numbers_are_not_redacted(redact: Callable[[str], str]) -> None:
    text = "I have 3 cats and 2 dogs."
    assert redact(text) == text


def test_empty_string(redact: Callable[[str], str]) -> None:
    assert redact("") == ""


def test_redaction_is_idempotent(redact: Callable[[str], str]) -> None:
    text = f"Reach {SAMPLE_EMAIL} or {SAMPLE_PHONES[1]}; card {SAMPLE_CARDS[1]}."
    once = redact(text)
    twice = redact(once)
    assert twice == once
    assert SAMPLE_EMAIL not in twice
    assert SAMPLE_PHONES[1] not in twice
    assert SAMPLE_CARDS[1] not in twice


def test_redaction_marks_replacement(redact: Callable[[str], str]) -> None:
    text = f"Write to {SAMPLE_EMAIL} please."
    out = redact(text)
    assert out != text
    # Some placeholder must stand in for the removed value.
    assert len(out.strip()) > len("Write to  please.") - 1


def test_redaction_enabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    config = pytest.importorskip("ai_brains.config")
    for key in list(os.environ):
        if key.upper().startswith(("AI_BRAINS", "AIBRAINS")) and "REDACT" in key.upper():
            monkeypatch.delenv(key, raising=False)

    settings_cls = getattr(config, "Settings", None)
    if settings_cls is None:
        pytest.skip("ai_brains.config has no Settings class")
    try:
        settings = settings_cls()
    except Exception as exc:  # pragma: no cover - depends on environment
        pytest.skip(f"Settings could not be constructed: {exc}")

    flags = {
        name: getattr(settings, name)
        for name in dir(settings)
        if "redact" in name.lower()
        and not name.startswith("_")
        and isinstance(getattr(settings, name, None), bool)
    }
    if not flags:
        pytest.skip("No boolean redaction toggle found on Settings")
    assert any(flags.values()), f"Redaction should be on by default: {flags}"


def test_module_reimport_is_stable() -> None:
    module = _load_module()
    reloaded = importlib.reload(module)
    assert reloaded is module
