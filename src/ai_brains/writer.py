"""MemoryWriter ingestion pipeline.

Turns a raw interaction (a user or agent message plus metadata) into one or
more :class:`~ai_brains.domain.MemoryItem` objects:

1. PII redaction (on by default, SEC1). It runs before anything is stored or
   embedded.
2. Extraction. A heuristic, deterministic splitter and classifier is used by
   default. An LLM adapter can be used optionally (NFR1), with a fallback to
   the heuristic when the LLM output cannot be parsed.
3. Importance estimation.
4. Embedding, with the embedder id and dimension recorded on each item (NFR3).
5. Optional persistence through a :class:`~ai_brains.ports.MemoryStore`.
"""

from __future__ import annotations

import json
import math
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Sequence

from ai_brains.domain import MemoryItem, MemoryKind

try:  # pragma: no cover - import shape depends on the ports module
    from ai_brains.ports import Embedder, LLMAdapter, MemoryStore
except Exception:  # pragma: no cover
    Embedder = Any  # type: ignore[misc,assignment]
    LLMAdapter = Any  # type: ignore[misc,assignment]
    MemoryStore = Any  # type: ignore[misc,assignment]

try:  # pragma: no cover - redaction module API is resolved defensively
    from ai_brains import redaction as _redaction_module
except Exception:  # pragma: no cover
    _redaction_module = None  # type: ignore[assignment]


__all__ = [
    "Interaction",
    "MemoryWriter",
    "classify_kind",
    "estimate_importance",
    "parse_kind",
    "redact_text",
    "split_sentences",
]


# --------------------------------------------------------------------------- #
# Redaction
# --------------------------------------------------------------------------- #

# Fallback patterns. They are used only if the redaction module is unavailable
# or exposes an unexpected API.
_FALLBACK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), "[EMAIL]"),
    (re.compile(r"\b(?:\d[ -]?){13,19}\b"), "[CARD]"),
    (
        re.compile(
            r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?"
            r"\d{3,4}[\s.-]?\d{3,4}(?:[\s.-]?\d{2,4})?(?!\w)"
        ),
        "[PHONE]",
    ),
)


def _fallback_redact(text: str) -> str:
    for pattern, token in _FALLBACK_PATTERNS:
        text = pattern.sub(token, text)
    return text


def _coerce_redaction_result(result: Any) -> str | None:
    if isinstance(result, str):
        return result
    if isinstance(result, tuple) and result and isinstance(result[0], str):
        return result[0]
    for attr in ("text", "redacted", "content", "value"):
        value = getattr(result, attr, None)
        if isinstance(value, str):
            return value
    if isinstance(result, Mapping):
        for key in ("text", "redacted", "content"):
            value = result.get(key)
            if isinstance(value, str):
                return value
    return None


def _resolve_redactor() -> Callable[[str], str]:
    mod = _redaction_module
    if mod is not None:
        for name in ("redact", "redact_text", "mask", "mask_pii", "scrub"):
            func = getattr(mod, name, None)
            if callable(func):

                def _call(text: str, _f: Callable[..., Any] = func) -> str:
                    out = _coerce_redaction_result(_f(text))
                    return out if out is not None else _fallback_redact(text)

                return _call
        for cls_name in ("Redactor", "PIIRedactor"):
            cls = getattr(mod, cls_name, None)
            if cls is None:
                continue
            try:
                inst = cls()
            except Exception:
                continue
            for meth in ("redact", "mask", "__call__"):
                func = getattr(inst, meth, None)
                if callable(func):

                    def _call_inst(text: str, _f: Callable[..., Any] = func) -> str:
                        out = _coerce_redaction_result(_f(text))
                        return out if out is not None else _fallback_redact(text)

                    return _call_inst
    return _fallback_redact


_DEFAULT_REDACTOR: Callable[[str], str] | None = None


def redact_text(text: str) -> str:
    """Mask PII in *text* using the project redaction module, if available."""
    global _DEFAULT_REDACTOR
    if _DEFAULT_REDACTOR is None:
        _DEFAULT_REDACTOR = _resolve_redactor()
    return _DEFAULT_REDACTOR(text)


# --------------------------------------------------------------------------- #
# Interaction
# --------------------------------------------------------------------------- #


@dataclass
class Interaction:
    """A single message to be turned into memory."""

    content: str
    namespace: str
    role: str = "user"
    metadata: dict[str, Any] = field(default_factory=dict)
    kind: MemoryKind | str | None = None
    tags: list[str] = field(default_factory=list)
    importance: float | None = None
    source_ref: str | None = None
    timestamp: datetime | None = None


# --------------------------------------------------------------------------- #
# Heuristics
# --------------------------------------------------------------------------- #

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

_PROCEDURAL_PATTERNS = re.compile(
    r"^\s*(?:how to|to \w+[^,]*,|step \d+|first,|then,|finally,|always|never|"
    r"make sure|remember to|don't forget to|do not|run|use|install|click|"
    r"open|set|configure|when \w+.*,\s*(?:do|use|run|call))\b"
    r"|\b(?:step by step|steps?:|procedure|workflow|instructions?)\b",
    re.IGNORECASE,
)

_SEMANTIC_PATTERNS = re.compile(
    r"\b(?:i am|i'm|my name is|my \w+ is|i (?:prefer|like|love|hate|dislike|"
    r"work|live|use)|we (?:prefer|use)|is a|is an|are|means|refers to|"
    r"defined as|favou?rite|birthday|allergic)\b",
    re.IGNORECASE,
)

_EPISODIC_PATTERNS = re.compile(
    r"\b(?:yesterday|today|tomorrow|last (?:week|month|year|night)|this "
    r"(?:morning|afternoon|evening)|just now|earlier|ago|i (?:went|did|met|"
    r"saw|had|called|visited|finished|started))\b",
    re.IGNORECASE,
)

_IMPORTANCE_BOOST = re.compile(
    r"\b(?:important|remember|never|always|must|critical|urgent|deadline|"
    r"allerg\w*|password|preference|prefer|key|essential|do not forget|"
    r"don't forget)\b",
    re.IGNORECASE,
)

_LOW_VALUE = re.compile(
    r"^\s*(?:ok(?:ay)?|thanks?|thank you|cool|nice|great|sure|yes|no|hi|"
    r"hello|hey|bye|lol|k)\s*[.!?]*\s*$",
    re.IGNORECASE,
)


def split_sentences(text: str) -> list[str]:
    """Split text into trimmed, non-empty sentences."""
    parts = (p.strip() for p in _SENTENCE_SPLIT.split(text or ""))
    return [p for p in parts if p]


def parse_kind(value: MemoryKind | str | None) -> MemoryKind | None:
    """Parse a kind from an enum, its value or its name. Return None if unknown."""
    if value is None:
        return None
    if isinstance(value, MemoryKind):
        return value
    raw = str(value).strip()
    if not raw:
        return None
    for candidate in (raw, raw.lower(), raw.upper()):
        try:
            return MemoryKind(candidate)
        except (ValueError, KeyError):
            pass
        try:
            return MemoryKind[candidate.upper()]
        except KeyError:
            pass
    return None


def classify_kind(text: str) -> MemoryKind:
    """Classify text deterministically as episodic, semantic or procedural."""
    if _PROCEDURAL_PATTERNS.search(text):
        return MemoryKind.PROCEDURAL
    if _EPISODIC_PATTERNS.search(text):
        return MemoryKind.EPISODIC
    if _SEMANTIC_PATTERNS.search(text):
        return MemoryKind.SEMANTIC
    return MemoryKind.EPISODIC


def estimate_importance(text: str, kind: MemoryKind, role: str = "user") -> float:
    """Estimate importance in [0, 1] using cheap, deterministic signals."""
    if not text.strip():
        return 0.0
    if _LOW_VALUE.match(text):
        return 0.05
    score = 0.3
    if kind == MemoryKind.SEMANTIC:
        score += 0.15
    elif kind == MemoryKind.PROCEDURAL:
        score += 0.2
    boosts = len(_IMPORTANCE_BOOST.findall(text))
    score += min(0.3, 0.1 * boosts)
    if "!" in text:
        score += 0.05
    if any(ch.isdigit() for ch in text):
        score += 0.05
    words = len(text.split())
    # Very short or very long content is slightly less useful as a memory unit.
    if words < 4:
        score -= 0.1
    elif words > 120:
        score -= 0.05
    else:
        score += min(0.1, math.log1p(words) / 50.0)
    if (role or "").lower() == "user":
        score += 0.05
    return float(max(0.0, min(1.0, score)))


def _normalise_tags(tags: Iterable[Any] | None) -> list[str]:
    seen: dict[str, None] = {}
    for tag in tags or ():
        if tag is None:
            continue
        for part in str(tag).split(","):
            clean = part.strip().lower()
            if clean:
                seen.setdefault(clean, None)
    return list(seen)


def _clamp01(value: Any, default: float) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(f):
        return default
    return max(0.0, min(1.0, f))


# --------------------------------------------------------------------------- #
# LLM extraction
# --------------------------------------------------------------------------- #

_EXTRACTION_PROMPT = """You extract long-term memories from a conversation message.
Return ONLY a JSON array. Each element must be an object with keys:
  "content": a short self-contained statement,
  "kind": one of "episodic", "semantic", "procedural",
  "importance": a number between 0 and 1,
  "tags": a list of short lowercase strings.
Return [] if nothing is worth remembering.

Speaker role: {role}
Message:
\"\"\"{content}\"\"\"
"""

_JSON_ARRAY = re.compile(r"\[.*\]", re.DOTALL)


@dataclass
class _Draft:
    content: str
    kind: MemoryKind
    importance: float
    tags: list[str]


def _parse_llm_output(raw: str) -> list[dict[str, Any]] | None:
    if not raw:
        return None
    text = raw.strip()
    if text.startswith("```"):
        # Strip a Markdown code fence such as ```json ... ```.
        text = text.strip("`").strip()
        if text[:4].lower() == "json":
            text = text[4:].strip()
    match = _JSON_ARRAY.search(text)
    if match is None:
        return None
    try:
        data = json.loads(match.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, list):
        return None
    return [entry for entry in data if isinstance(entry, dict)]


# --------------------------------------------------------------------------- #
# MemoryWriter
# --------------------------------------------------------------------------- #


class MemoryWriter:
    """Turn interactions into embedded, redacted :class:`MemoryItem` objects.

    Extraction is heuristic and deterministic by default. Pass ``use_llm=True``
    together with an ``llm`` adapter to extract with the LLM instead; output
    that cannot be parsed falls back to the heuristic. When a ``store`` is
    given, every produced item is also added to it.
    """

    def __init__(
        self,
        embedder: Embedder,
        llm: LLMAdapter | None = None,
        *,
        store: MemoryStore | None = None,
        redact: bool = True,
        redactor: Callable[[str], str] | None = None,
        use_llm: bool = False,
        default_namespace: str = "default",
    ) -> None:
        self.embedder = embedder
        self.llm = llm
        self.store = store
        self.redact = bool(redact)
        self._redactor = redactor
        self.use_llm = bool(use_llm)
        self.default_namespace = default_namespace

    @property
    def embedder_id(self) -> str:
        return str(getattr(self.embedder, "id", type(self.embedder).__name__))

    def _redact(self, text: str) -> str:
        if not self.redact:
            return text
        return (self._redactor or redact_text)(text)

    # -- extraction ------------------------------------------------------- #

    def _heuristic_drafts(self, text: str, role: str) -> list[_Draft]:
        drafts: list[_Draft] = []
        for sentence in split_sentences(text):
            if _LOW_VALUE.match(sentence):
                continue
            kind = classify_kind(sentence)
            drafts.append(_Draft(sentence, kind, estimate_importance(sentence, kind, role), []))
        return drafts

    def _llm_drafts(self, text: str, role: str) -> list[_Draft] | None:
        if self.llm is None:
            return None
        try:
            raw = self.llm.complete(_EXTRACTION_PROMPT.format(role=role, content=text))
        except Exception:  # noqa: BLE001 - any adapter failure falls back
            return None
        entries = _parse_llm_output(raw)
        if entries is None:
            return None
        drafts: list[_Draft] = []
        for entry in entries:
            content = str(entry.get("content") or "").strip()
            if not content:
                continue
            # The LLM saw redacted text, but redact its output again in case it
            # produced PII-shaped strings of its own.
            content = self._redact(content)
            kind = parse_kind(entry.get("kind")) or classify_kind(content)
            importance = _clamp01(entry.get("importance"), estimate_importance(content, kind, role))
            drafts.append(_Draft(content, kind, importance, _normalise_tags(entry.get("tags"))))
        return drafts

    # -- public API ------------------------------------------------------- #

    def ingest(
        self,
        content: str | Interaction,
        namespace: str | None = None,
        *,
        role: str = "user",
        metadata: Mapping[str, Any] | None = None,
        kind: MemoryKind | str | None = None,
        tags: Iterable[Any] | None = None,
        importance: float | None = None,
        source_ref: str | None = None,
        timestamp: datetime | None = None,
    ) -> list[MemoryItem]:
        """Extract, embed and (optionally) store memories from one message."""
        if isinstance(content, Interaction):
            return self.ingest_interaction(content)
        return self.ingest_interaction(
            Interaction(
                content=content,
                namespace=namespace or self.default_namespace,
                role=role,
                metadata=dict(metadata or {}),
                kind=kind,
                tags=list(tags or []),
                importance=importance,
                source_ref=source_ref,
                timestamp=timestamp,
            )
        )

    def ingest_interaction(self, interaction: Interaction) -> list[MemoryItem]:
        text = self._redact(str(interaction.content or "")).strip()
        if not text:
            return []

        drafts: list[_Draft] | None = None
        if self.use_llm:
            drafts = self._llm_drafts(text, interaction.role)
        if drafts is None:
            drafts = self._heuristic_drafts(text, interaction.role)
        if not drafts:
            return []

        forced_kind = parse_kind(interaction.kind)
        if interaction.kind is not None and forced_kind is None:
            raise ValueError(f"Unknown memory kind: {interaction.kind!r}")
        extra_tags = _normalise_tags(interaction.tags)
        source_ref = interaction.source_ref or (interaction.metadata or {}).get("source_ref")
        created = interaction.timestamp or datetime.now(timezone.utc)

        vectors = self.embedder.embed([d.content for d in drafts])
        items: list[MemoryItem] = []
        for draft, vector in zip(drafts, vectors):
            item = MemoryItem(
                namespace=interaction.namespace,
                content=draft.content,
                id=uuid.uuid4().hex,
                kind=forced_kind or draft.kind,
                tags=_normalise_tags([*draft.tags, *extra_tags]),
                importance=(
                    _clamp01(interaction.importance, draft.importance)
                    if interaction.importance is not None
                    else draft.importance
                ),
                created_at=created,
                source_ref=str(source_ref) if source_ref else None,
                embedding=[float(x) for x in vector],
                embedder_id=self.embedder_id,
            )
            items.append(item)

        if self.store is not None:
            for item in items:
                self.store.add(item)
        return items

    write = ingest
