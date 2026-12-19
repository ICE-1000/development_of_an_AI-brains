"""Core domain entities and value objects for AI brains.

This module has no dependencies on other project components. It defines:

* :class:`MemoryKind` - the category of a memory item.
* :class:`MemoryItem` - a single persisted memory, with lifecycle helpers.
* :class:`ScoredMemory` - a memory with its hybrid retrieval score breakdown.
* :class:`RetrievalTrace` - an explainable record of one retrieval or context build.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

__all__ = [
    "MemoryKind",
    "MemoryItem",
    "ScoredMemory",
    "RetrievalTrace",
    "utcnow",
    "new_id",
]


def utcnow() -> datetime:
    """Return the current time as a timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


def new_id() -> str:
    """Return a new random memory identifier."""
    return uuid.uuid4().hex


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _parse_dt(value: Any) -> datetime:
    if isinstance(value, datetime):
        return _ensure_utc(value)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return _ensure_utc(datetime.fromisoformat(text))
    raise TypeError(f"Cannot interpret {value!r} as a datetime")


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    number = float(value)
    if math.isnan(number):
        return low
    return max(low, min(high, number))


def _normalise_tags(tags: Iterable[str] | None) -> list[str]:
    if not tags:
        return []
    seen: set[str] = set()
    result: list[str] = []
    for tag in tags:
        if tag is None:
            continue
        cleaned = str(tag).strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return result


def _normalise_embedding(embedding: Any) -> list[float] | None:
    if embedding is None:
        return None
    if hasattr(embedding, "astype") and hasattr(embedding, "ravel"):
        # numpy arrays: convert to Python floats in one vectorised call.
        return embedding.astype("float64").ravel().tolist()
    if hasattr(embedding, "tolist"):
        embedding = embedding.tolist()
    return [float(x) for x in embedding]


def _round(value: float, digits: int = 6) -> float:
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return 0.0
    return round(number, digits)


class MemoryKind(str, Enum):
    """Category of a memory item."""

    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"

    @classmethod
    def parse(cls, value: "MemoryKind | str") -> "MemoryKind":
        """Parse a kind from an enum member, value or name (case-insensitive)."""
        if isinstance(value, MemoryKind):
            return value
        text = str(value).strip().lower()
        for member in cls:
            if member.value == text or member.name.lower() == text:
                return member
        valid = ", ".join(m.value for m in cls)
        raise ValueError(f"Unknown memory kind {value!r}; expected one of: {valid}")

    def __str__(self) -> str:
        return self.value


@dataclass(kw_only=True)
class MemoryItem:
    """A single long-term memory stored outside the LLM context."""

    namespace: str
    content: str
    id: str = field(default_factory=new_id)
    kind: MemoryKind = MemoryKind.EPISODIC
    tags: list[str] = field(default_factory=list)
    importance: float = 0.5
    strength: float = 1.0
    created_at: datetime = field(default_factory=utcnow)
    last_accessed_at: datetime | None = None
    access_count: int = 0
    source_ref: str | None = None
    embedding: list[float] | None = None
    embedder_id: str = ""
    archived: bool = False

    def __post_init__(self) -> None:
        if not self.namespace or not str(self.namespace).strip():
            raise ValueError("MemoryItem.namespace must be a non-empty string")
        self.namespace = str(self.namespace).strip()
        self.id = str(self.id) if self.id else new_id()
        self.kind = MemoryKind.parse(self.kind)
        self.content = "" if self.content is None else str(self.content)
        self.tags = _normalise_tags(self.tags)
        self.importance = _clamp(self.importance)
        self.strength = _clamp(self.strength)
        self.created_at = _parse_dt(self.created_at)
        if self.last_accessed_at is None:
            self.last_accessed_at = self.created_at
        else:
            self.last_accessed_at = _parse_dt(self.last_accessed_at)
        self.access_count = max(0, int(self.access_count or 0))
        self.embedding = _normalise_embedding(self.embedding)
        self.embedder_id = str(self.embedder_id or "")
        self.archived = bool(self.archived)

    @property
    def dim(self) -> int | None:
        """Dimension of the stored embedding, or ``None`` when absent."""
        return None if self.embedding is None else len(self.embedding)

    def touch(self, now: datetime | None = None) -> None:
        """Record an access: update the last-access time and increment the count."""
        moment = _ensure_utc(now) if now is not None else utcnow()
        self.last_accessed_at = moment
        self.access_count += 1

    def reinforce(self, delta: float) -> None:
        """Adjust importance (and strength) by ``delta``, clamped to [0, 1].

        Positive feedback raises both values; negative feedback lowers them.
        No model retraining is involved.
        """
        change = float(delta)
        if math.isnan(change):
            return
        self.importance = _clamp(self.importance + change)
        self.strength = _clamp(self.strength + change)

    def age_seconds(self, now: datetime | None = None) -> float:
        """Seconds since the item was last accessed (never negative)."""
        moment = _ensure_utc(now) if now is not None else utcnow()
        reference = self.last_accessed_at or self.created_at
        return max(0.0, (moment - reference).total_seconds())

    def to_dict(self, include_embedding: bool = False) -> dict[str, Any]:
        """Serialise to a JSON-friendly dictionary."""
        data: dict[str, Any] = {
            "id": self.id,
            "namespace": self.namespace,
            "kind": self.kind.value,
            "content": self.content,
            "tags": list(self.tags),
            "importance": self.importance,
            "strength": self.strength,
            "created_at": self.created_at.isoformat(),
            "last_accessed_at": (
                self.last_accessed_at.isoformat() if self.last_accessed_at else None
            ),
            "access_count": self.access_count,
            "source_ref": self.source_ref,
            "embedder_id": self.embedder_id,
            "archived": self.archived,
        }
        if include_embedding:
            data["embedding"] = list(self.embedding) if self.embedding is not None else None
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MemoryItem":
        """Build an item from a dictionary produced by :meth:`to_dict`."""
        kwargs: dict[str, Any] = {
            "namespace": data["namespace"],
            "content": data.get("content", ""),
            "kind": data.get("kind", MemoryKind.EPISODIC),
            "tags": data.get("tags") or [],
            "importance": data.get("importance", 0.5),
            "strength": data.get("strength", 1.0),
            "access_count": data.get("access_count", 0),
            "source_ref": data.get("source_ref"),
            "embedding": data.get("embedding"),
            "embedder_id": data.get("embedder_id", ""),
            "archived": data.get("archived", False),
        }
        if data.get("id"):
            kwargs["id"] = data["id"]
        if data.get("created_at") is not None:
            kwargs["created_at"] = data["created_at"]
        if data.get("last_accessed_at") is not None:
            kwargs["last_accessed_at"] = data["last_accessed_at"]
        return cls(**kwargs)


@dataclass(kw_only=True)
class ScoredMemory:
    """A memory item with the components of its hybrid retrieval score."""

    item: MemoryItem
    similarity: float = 0.0
    recency: float = 0.0
    importance: float = 0.0
    score: float = 0.0
    included: bool = False
    reason: str = ""
    tokens: int = 0

    def to_dict(self, include_content: bool = True) -> dict[str, Any]:
        """Serialise the score breakdown and decision to a dictionary."""
        data: dict[str, Any] = {
            "id": self.item.id,
            "namespace": self.item.namespace,
            "kind": self.item.kind.value,
            "tags": list(self.item.tags),
            "similarity": _round(self.similarity),
            "recency": _round(self.recency),
            "importance": _round(self.importance),
            "score": _round(self.score),
            "included": self.included,
            "reason": self.reason,
            "tokens": self.tokens,
        }
        if include_content:
            data["content"] = self.item.content
        return data


@dataclass(kw_only=True)
class RetrievalTrace:
    """Explainable record of one retrieval / context build."""

    query: str
    namespaces: list[str] = field(default_factory=list)
    candidates: list[ScoredMemory] = field(default_factory=list)
    token_budget: int = 0
    tokens_used: int = 0
    created_at: datetime = field(default_factory=utcnow)

    def __post_init__(self) -> None:
        self.namespaces = list(self.namespaces)
        self.candidates = list(self.candidates)
        self.token_budget = max(0, int(self.token_budget))
        self.tokens_used = max(0, int(self.tokens_used))
        self.created_at = _parse_dt(self.created_at)

    @property
    def included(self) -> list[ScoredMemory]:
        """Candidates selected into the context."""
        return [c for c in self.candidates if c.included]

    @property
    def excluded(self) -> list[ScoredMemory]:
        """Candidates left out of the context."""
        return [c for c in self.candidates if not c.included]

    def extend(self, candidates: Sequence[ScoredMemory]) -> None:
        """Append further candidates to the trace."""
        self.candidates.extend(candidates)

    def to_dict(self) -> dict[str, Any]:
        """Serialise the full trace to a JSON-friendly dictionary."""
        return {
            "query": self.query,
            "namespaces": list(self.namespaces),
            "token_budget": self.token_budget,
            "tokens_used": self.tokens_used,
            "created_at": self.created_at.isoformat(),
            "included_count": len(self.included),
            "excluded_count": len(self.excluded),
            "candidates": [c.to_dict() for c in self.candidates],
        }
