"""Hybrid retrieval: vector similarity + recency + importance, with traces.

The :class:`Retriever` scores every eligible memory in the requested
namespaces and selects the top-k. Each candidate gets a
:class:`~ai_brains.domain.ScoredMemory` that records its similarity,
recency and importance components, its weighted score, and the reason it
was included or excluded. The context builder then packs the included
memories into a token budget (FR3, FR8).

Scoring is fully vectorised with numpy, so a namespace of 10,000 memories
can be scored well within the NFR2 latency target.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

import numpy as np

from ai_brains.domain import MemoryItem, MemoryKind, RetrievalTrace, ScoredMemory
from ai_brains.ports import Embedder, MemoryStore

__all__ = [
    "RetrievalWeights",
    "Retriever",
    "cosine_similarities",
    "recency_scores",
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RetrievalWeights:
    """Weights for the three hybrid score components.

    The weights are normalised so they sum to 1. This keeps the final score
    in ``[0, 1]`` whenever the components are in ``[0, 1]``.
    """

    similarity: float = 0.6
    recency: float = 0.2
    importance: float = 0.2

    def normalised(self) -> "RetrievalWeights":
        sim = max(0.0, float(self.similarity))
        rec = max(0.0, float(self.recency))
        imp = max(0.0, float(self.importance))
        total = sim + rec + imp
        if total <= 0.0:
            return RetrievalWeights(1.0, 0.0, 0.0)
        return RetrievalWeights(sim / total, rec / total, imp / total)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc(value: datetime | None, default: datetime) -> datetime:
    if value is None:
        return default
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _kind_value(kind: Any) -> str:
    if isinstance(kind, MemoryKind):
        return str(kind.value).lower()
    raw = getattr(kind, "value", kind)
    return str(raw).strip().lower()


def _normalise_kinds(kinds: Iterable[Any] | None) -> set[str] | None:
    if not kinds:
        return None
    values = {_kind_value(k) for k in kinds if k is not None and str(k).strip()}
    return values or None


def _normalise_tags(tags: Iterable[str] | None) -> set[str] | None:
    if not tags:
        return None
    values = {str(t).strip().lower() for t in tags if t is not None and str(t).strip()}
    return values or None


def _dedupe(namespaces: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for ns in namespaces:
        if ns and ns not in seen:
            seen.add(ns)
            out.append(ns)
    return out


def cosine_similarities(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Return cosine similarity between ``query`` (dim,) and each row of ``matrix``."""
    if matrix.size == 0:
        return np.zeros((matrix.shape[0] if matrix.ndim == 2 else 0,), dtype=np.float32)
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    m = np.asarray(matrix, dtype=np.float32)
    q_norm = float(np.linalg.norm(q))
    if q_norm == 0.0:
        return np.zeros((m.shape[0],), dtype=np.float32)
    row_norms = np.linalg.norm(m, axis=1)
    row_norms[row_norms == 0.0] = 1.0
    sims = (m @ q) / (row_norms * q_norm)
    return np.clip(sims, -1.0, 1.0).astype(np.float32)


def recency_scores(ages_hours: np.ndarray, half_life_hours: float) -> np.ndarray:
    """Exponential decay with the given half-life. Age 0 gives 1.0."""
    ages = np.maximum(np.asarray(ages_hours, dtype=np.float64), 0.0)
    if half_life_hours <= 0.0:
        return np.ones_like(ages, dtype=np.float64)
    return np.exp(-math.log(2.0) * ages / float(half_life_hours))


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------


class Retriever:
    """Hybrid scorer and top-k selector with explainable traces."""

    def __init__(
        self,
        store: MemoryStore,
        embedder: Embedder,
        *,
        weights: RetrievalWeights | None = None,
        recency_half_life_hours: float = 72.0,
        min_score: float = 0.0,
        min_similarity: float | None = None,
        default_k: int = 5,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.weights = (weights or RetrievalWeights()).normalised()
        self.recency_half_life_hours = float(recency_half_life_hours)
        self.min_score = float(min_score)
        self.min_similarity = None if min_similarity is None else float(min_similarity)
        self.default_k = max(1, int(default_k))

    # -- construction -----------------------------------------------------

    @classmethod
    def from_settings(
        cls, store: MemoryStore, embedder: Embedder, settings: Any
    ) -> "Retriever":
        """Build a retriever from a settings object, tolerating missing fields."""

        def pick(*names: str, default: Any) -> Any:
            for name in names:
                value = getattr(settings, name, None)
                if value is not None:
                    return value
            return default

        weights = RetrievalWeights(
            similarity=float(pick("weight_similarity", "w_similarity", default=0.6)),
            recency=float(pick("weight_recency", "w_recency", default=0.2)),
            importance=float(pick("weight_importance", "w_importance", default=0.2)),
        )
        return cls(
            store,
            embedder,
            weights=weights,
            recency_half_life_hours=float(
                pick("recency_half_life_hours", "half_life_hours", default=72.0)
            ),
            min_score=float(pick("min_score", "retrieval_min_score", default=0.0)),
            min_similarity=pick("min_similarity", default=None),
            default_k=int(pick("top_k", "default_k", "retrieval_k", default=5)),
        )

    # -- public API -------------------------------------------------------

    @property
    def embedder_id(self) -> str:
        return str(getattr(self.embedder, "id", type(self.embedder).__name__))

    def embed_query(self, query: str) -> np.ndarray:
        vectors = np.asarray(self.embedder.embed([query]), dtype=np.float32)
        if vectors.ndim == 1:
            return vectors
        return vectors[0]

    def score(
        self,
        query: str,
        namespaces: Sequence[str],
        *,
        k: int | None = None,
        kinds: Iterable[Any] | None = None,
        tags: Iterable[str] | None = None,
        match_all_tags: bool = False,
        now: datetime | None = None,
    ) -> list[ScoredMemory]:
        """Score every candidate and mark the top-k as included.

        Returns all candidates (included and excluded), sorted by score
        descending, so that traces can explain every decision.
        """
        top_k = self.default_k if k is None else max(0, int(k))
        now_utc = _utc(now, datetime.now(timezone.utc))
        ns_list = _dedupe(list(namespaces))
        kind_filter = _normalise_kinds(kinds)
        tag_filter = _normalise_tags(tags)

        items = self._load_items(ns_list)
        if not items:
            return []

        filtered: list[ScoredMemory] = []
        eligible: list[MemoryItem] = []
        for item in items:
            reason = self._filter_reason(item, kind_filter, tag_filter, match_all_tags)
            if reason is None:
                eligible.append(item)
            else:
                filtered.append(
                    self._scored(item, 0.0, 0.0, self._importance(item), 0.0, False, reason)
                )

        scored = self._score_items(query, eligible, now_utc)
        scored.sort(key=lambda s: (s.score, s.similarity), reverse=True)

        selected = 0
        for entry in scored:
            if entry.reason:  # already excluded (e.g. incompatible embedding)
                continue
            if self.min_similarity is not None and entry.similarity < self.min_similarity:
                entry.included = False
                entry.reason = (
                    f"excluded: similarity {entry.similarity:.3f} below "
                    f"threshold {self.min_similarity:.3f}"
                )
                continue
            if entry.score < self.min_score:
                entry.included = False
                entry.reason = (
                    f"excluded: score {entry.score:.3f} below threshold {self.min_score:.3f}"
                )
                continue
            if selected < top_k:
                selected += 1
                entry.included = True
                entry.reason = f"included: rank {selected} of top-{top_k}"
            else:
                entry.included = False
                entry.reason = f"excluded: outside top-{top_k}"

        filtered.sort(key=lambda s: s.item.id)
        return scored + filtered

    def retrieve(
        self,
        query: str,
        namespaces: Sequence[str],
        *,
        k: int | None = None,
        kinds: Iterable[Any] | None = None,
        tags: Iterable[str] | None = None,
        match_all_tags: bool = False,
        now: datetime | None = None,
    ) -> list[ScoredMemory]:
        """Return only the included top-k memories, best first."""
        candidates = self.score(
            query,
            namespaces,
            k=k,
            kinds=kinds,
            tags=tags,
            match_all_tags=match_all_tags,
            now=now,
        )
        return [c for c in candidates if c.included]

    def trace(
        self,
        query: str,
        namespaces: Sequence[str],
        *,
        k: int | None = None,
        kinds: Iterable[Any] | None = None,
        tags: Iterable[str] | None = None,
        match_all_tags: bool = False,
        now: datetime | None = None,
        token_budget: int = 0,
    ) -> RetrievalTrace:
        """Score candidates and wrap them in a :class:`RetrievalTrace`."""
        candidates = self.score(
            query,
            namespaces,
            k=k,
            kinds=kinds,
            tags=tags,
            match_all_tags=match_all_tags,
            now=now,
        )
        return RetrievalTrace(
            query=query,
            namespaces=_dedupe(list(namespaces)),
            candidates=candidates,
            token_budget=int(token_budget),
            tokens_used=0,
        )

    def mark_accessed(
        self, memories: Iterable[ScoredMemory | MemoryItem], now: datetime | None = None
    ) -> None:
        """Touch and persist memories that were actually used in a context."""
        now_utc = _utc(now, datetime.now(timezone.utc))
        for entry in memories:
            item = entry.item if isinstance(entry, ScoredMemory) else entry
            item.touch(now_utc)
            self.store.update(item)

    # -- internals --------------------------------------------------------

    def _load_items(self, namespaces: list[str]) -> list[MemoryItem]:
        items: list[MemoryItem] = []
        seen: set[str] = set()
        for ns in namespaces:
            for item in self.store.list(ns, include_archived=False):
                if item.archived or item.id in seen:
                    continue
                seen.add(item.id)
                items.append(item)
        return items

    @staticmethod
    def _filter_reason(
        item: MemoryItem,
        kind_filter: set[str] | None,
        tag_filter: set[str] | None,
        match_all_tags: bool,
    ) -> str | None:
        if kind_filter is not None and _kind_value(item.kind) not in kind_filter:
            return f"excluded: kind '{_kind_value(item.kind)}' not in filter"
        if tag_filter is not None:
            item_tags = {str(t).strip().lower() for t in (item.tags or [])}
            if match_all_tags:
                if not tag_filter.issubset(item_tags):
                    return "excluded: missing required tags"
            elif not (tag_filter & item_tags):
                return "excluded: no matching tags"
        return None

    @staticmethod
    def _importance(item: MemoryItem) -> float:
        try:
            value = float(item.importance)
        except (TypeError, ValueError):
            value = 0.0
        if math.isnan(value):
            value = 0.0
        return min(1.0, max(0.0, value))

    @staticmethod
    def _scored(
        item: MemoryItem,
        similarity: float,
        recency: float,
        importance: float,
        score: float,
        included: bool,
        reason: str,
    ) -> ScoredMemory:
        return ScoredMemory(
            item=item,
            similarity=float(similarity),
            recency=float(recency),
            importance=float(importance),
            score=float(score),
            included=included,
            reason=reason,
        )

    def _score_items(
        self, query: str, items: list[MemoryItem], now: datetime
    ) -> list[ScoredMemory]:
        if not items:
            return []

        n = len(items)
        query_vec = self.embed_query(query)
        dim = int(query_vec.shape[0])
        embedder_id = self.embedder_id

        # Similarity: only for items embedded by the same embedder (NFR3).
        compatible = np.zeros(n, dtype=bool)
        rows: list[np.ndarray] = []
        row_index: list[int] = []
        for i, item in enumerate(items):
            emb = item.embedding
            if emb is None or item.embedder_id != embedder_id:
                continue
            vec = np.asarray(emb, dtype=np.float32).reshape(-1)
            if vec.shape[0] != dim:
                continue
            compatible[i] = True
            rows.append(vec)
            row_index.append(i)

        similarity = np.zeros(n, dtype=np.float64)
        if rows:
            matrix = np.vstack(rows)
            sims = cosine_similarities(query_vec, matrix)
            similarity[np.asarray(row_index, dtype=np.int64)] = np.clip(sims, 0.0, 1.0)

        # Recency from last access (falls back to creation time).
        ages = np.empty(n, dtype=np.float64)
        for i, item in enumerate(items):
            ref = _utc(getattr(item, "last_accessed_at", None) or item.created_at, now)
            ages[i] = (now - ref).total_seconds() / 3600.0
        recency = recency_scores(ages, self.recency_half_life_hours)

        importance = np.fromiter(
            (self._importance(item) for item in items), dtype=np.float64, count=n
        )

        w = self.weights
        scores = w.similarity * similarity + w.recency * recency + w.importance * importance

        out: list[ScoredMemory] = []
        for i, item in enumerate(items):
            if compatible[i]:
                reason = ""
            elif item.embedding is None:
                reason = "excluded: memory has no embedding"
            elif item.embedder_id != embedder_id:
                reason = (
                    f"excluded: embedder mismatch ('{item.embedder_id}' != '{embedder_id}')"
                )
            else:
                reason = "excluded: embedding dimension mismatch"
            out.append(
                self._scored(
                    item,
                    similarity[i],
                    recency[i],
                    importance[i],
                    scores[i] if compatible[i] else 0.0,
                    False,
                    reason,
                )
            )
        return out
