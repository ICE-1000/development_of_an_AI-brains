"""PII detection and masking.

The :class:`Redactor` masks common personally identifiable information before
content is stored or embedded (SEC1). Redaction is on by default and needs no
third-party packages.

Detected categories, applied in this order:

* ``EMAIL``: e-mail addresses.
* ``CARD``: card-like numbers, which are runs of 13 to 19 digits that may be
  separated by spaces or hyphens. A Luhn check can be required as an option.
* ``PHONE``: phone numbers with 7 to 15 digits, in international or local
  formats. Date-like strings are ignored.

Each match is replaced with a placeholder such as ``[EMAIL]``. You can set the
placeholder format, turn individual categories off and add extra patterns.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_CATEGORIES",
    "RedactionMatch",
    "RedactionResult",
    "Redactor",
    "luhn_valid",
    "redact",
]

DEFAULT_PLACEHOLDER = "[{label}]"
DEFAULT_CATEGORIES: tuple[str, ...] = ("EMAIL", "CARD", "PHONE")

_EMAIL_RE = re.compile(
    r"(?<![\w.+-])"
    r"[A-Za-z0-9._%+-]+"
    r"@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,63}"
    r"(?![\w-])"
)

# 13-19 digits, optionally grouped with single spaces or hyphens.
_CARD_RE = re.compile(r"(?<![\w-])(?:\d[ -]?){12,18}\d(?![\w-])")

_PHONE_RE = re.compile(
    r"(?<![\w+])"
    r"(?:\+\d{1,3}[\s.-]?)?"
    r"(?:\(\d{1,4}\)[\s.-]?)?"
    r"\d{2,4}"
    r"(?:[\s.-]?\d{2,4}){1,4}"
    r"(?![\w])"
)

_DATE_LIKE_RE = re.compile(
    r"^(?:\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}[-./]\d{1,2}[-./]\d{2,4})$"
)
_NON_DIGIT_RE = re.compile(r"\D")


def luhn_valid(number: str) -> bool:
    """Return True when the digits in *number* pass the Luhn checksum."""
    digits = [int(ch) for ch in number if ch.isdigit()]
    if len(digits) < 2:
        return False
    total = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _digit_count(text: str) -> int:
    return len(_NON_DIGIT_RE.sub("", text))


@dataclass(frozen=True)
class RedactionMatch:
    """A single span that was masked in the original text."""

    label: str
    start: int
    end: int

    def to_dict(self) -> dict[str, Any]:
        return {"label": self.label, "start": self.start, "end": self.end}


@dataclass
class RedactionResult:
    """The redacted text plus a summary of what was masked.

    The original values are never kept, so the result is safe to log.
    """

    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def redacted(self) -> bool:
        return any(self.counts.values())

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "counts": dict(self.counts), "total": self.total}


Validator = Callable[[str], bool]


@dataclass(frozen=True)
class _Rule:
    label: str
    pattern: re.Pattern[str]
    validator: Validator | None = None


class Redactor:
    """Masks PII patterns in free text.

    Parameters
    ----------
    enabled:
        When False, :meth:`redact` returns the text unchanged.
    placeholder:
        Format string for replacements. ``{label}`` is replaced with the
        upper-case category name.
    categories:
        The built-in categories to apply. The default is all of them.
    luhn_check:
        When True, a card-like number is masked only if it passes the Luhn
        check. The default is False, so every card-like number is masked.
    extra_patterns:
        Extra ``label -> regex`` rules, applied after the built-in ones.
    """

    def __init__(
        self,
        enabled: bool = True,
        *,
        placeholder: str = DEFAULT_PLACEHOLDER,
        categories: Iterable[str] | None = None,
        luhn_check: bool = False,
        extra_patterns: Mapping[str, str | re.Pattern[str]] | None = None,
    ) -> None:
        if "{label}" not in placeholder:
            raise ValueError("placeholder must contain '{label}'")
        self.enabled = enabled
        self.placeholder = placeholder
        self.luhn_check = luhn_check

        selected = (
            [c.strip().upper() for c in categories if c and c.strip()]
            if categories is not None
            else list(DEFAULT_CATEGORIES)
        )
        unknown = set(selected) - set(DEFAULT_CATEGORIES)
        if unknown:
            raise ValueError(f"unknown redaction categories: {sorted(unknown)}")

        builtin: dict[str, _Rule] = {
            "EMAIL": _Rule("EMAIL", _EMAIL_RE),
            "CARD": _Rule("CARD", _CARD_RE, self._valid_card),
            "PHONE": _Rule("PHONE", _PHONE_RE, self._valid_phone),
        }
        # Keep the canonical order so emails and cards are masked before phones.
        self._rules: list[_Rule] = [builtin[c] for c in DEFAULT_CATEGORIES if c in selected]

        for label, pattern in (extra_patterns or {}).items():
            compiled = re.compile(pattern) if isinstance(pattern, str) else pattern
            self._rules.append(_Rule(str(label).strip().upper() or "PII", compiled))

    # ------------------------------------------------------------------ factory

    @classmethod
    def from_settings(cls, settings: Any) -> Redactor:
        """Build a redactor from a settings object, using defaults for missing fields."""
        enabled = bool(getattr(settings, "redaction_enabled", True))
        placeholder = getattr(settings, "redaction_placeholder", None) or DEFAULT_PLACEHOLDER
        categories = getattr(settings, "redaction_categories", None)
        if isinstance(categories, str):
            categories = [c for c in categories.split(",") if c.strip()]
        luhn = bool(getattr(settings, "redaction_luhn_check", False))
        return cls(
            enabled,
            placeholder=placeholder,
            categories=categories or None,
            luhn_check=luhn,
        )

    # --------------------------------------------------------------- validators

    def _valid_card(self, value: str) -> bool:
        digits = _digit_count(value)
        if not 13 <= digits <= 19:
            return False
        return luhn_valid(value) if self.luhn_check else True

    @staticmethod
    def _valid_phone(value: str) -> bool:
        stripped = value.strip()
        digits = _digit_count(stripped)
        if not 7 <= digits <= 15:
            return False
        if _DATE_LIKE_RE.match(stripped):
            return False
        has_formatting = stripped.startswith("+") or any(ch in stripped for ch in " .-()")
        if not has_formatting and digits < 10:
            # A bare short number is more likely an id or a quantity than a phone.
            return False
        # A single dot between two digit runs is a decimal number, not a phone.
        if re.fullmatch(r"\d+\.\d+", stripped):
            return False
        return True

    # ------------------------------------------------------------------- public

    @property
    def categories(self) -> list[str]:
        return [rule.label for rule in self._rules]

    def mask(self, label: str) -> str:
        return self.placeholder.format(label=label)

    def redact_with_report(self, text: str) -> RedactionResult:
        """Redact *text* and return the masked text with per-category counts."""
        if not text or not self.enabled:
            return RedactionResult(text=text or "", counts={})

        counts: dict[str, int] = {}
        result = text
        for rule in self._rules:
            replacement = self.mask(rule.label)

            def _sub(match: re.Match[str], _rule: _Rule = rule, _rep: str = replacement) -> str:
                value = match.group(0)
                if _rule.validator is not None and not _rule.validator(value):
                    return value
                counts[_rule.label] = counts.get(_rule.label, 0) + 1
                return _rep

            result = rule.pattern.sub(_sub, result)
        return RedactionResult(text=result, counts=counts)

    def redact(self, text: str) -> str:
        """Return *text* with all detected PII masked."""
        return self.redact_with_report(text).text

    def find(self, text: str) -> list[RedactionMatch]:
        """List the PII spans in *text* without changing it.

        Spans refer to the original text. A span that overlaps one found by an
        earlier rule is skipped.
        """
        if not text or not self.enabled:
            return []
        found: list[RedactionMatch] = []
        for rule in self._rules:
            for match in rule.pattern.finditer(text):
                value = match.group(0)
                if rule.validator is not None and not rule.validator(value):
                    continue
                start, end = match.span()
                if any(start < m.end and end > m.start for m in found):
                    continue
                found.append(RedactionMatch(rule.label, start, end))
        found.sort(key=lambda m: m.start)
        return found

    def contains_pii(self, text: str) -> bool:
        return bool(self.find(text))

    def redact_value(self, value: Any) -> Any:
        """Redact strings inside nested dicts, lists and tuples. Other values pass through."""
        if isinstance(value, str):
            return self.redact(value)
        if isinstance(value, Mapping):
            return {k: self.redact_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.redact_value(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self.redact_value(v) for v in value)
        return value

    def __call__(self, text: str) -> str:
        return self.redact(text)

    def __repr__(self) -> str:
        return (
            f"Redactor(enabled={self.enabled!r}, categories={self.categories!r}, "
            f"luhn_check={self.luhn_check!r})"
        )


_DEFAULT_REDACTOR = Redactor()


def redact(text: str) -> str:
    """Redact *text* with the default redactor."""
    return _DEFAULT_REDACTOR.redact(text)
