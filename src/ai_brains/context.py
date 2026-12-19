"""Token-budgeted context packing with explainable retrieval traces.

The context window of an LLM is volatile: it is rebuilt on every request.
:class:`ContextBuilder` takes hybrid-scored candidates (normally produced by the
retrieval component), selects the subset that fits a configurable token budget,
orders it, renders a prompt block, and records, for every candidate, whether it
was included and why (FR4, FR8).
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Protocol, runtime_checkable

from ai_brains.domain import RetrievalTrace, ScoredMemory

__all__ = [
    "TokenCounter",
    "HeuristicTokenCounter",
    "Retriever",
    "ContextResult",
    "ContextBuilder",
    "estimate_tokens",
]

OrderMode = Literal["score", "chronological", "kind"]

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_WS_RE = re.compile(r"\s+")

_KIND_ORDER = {"semantic": 0, "procedural": 1, "episodic": 2}

# Reason strings recorded in the trace.
REASON_INCLUDED = "included: fits token budget"
REASON_INCLUDED_TRUNCATED = "included: truncated to fit token budget"
REASON_ARCHIVED = "excluded: archived"
REASON_BELOW_MIN_SCORE = "excluded: score below minimum"
REASON_DUPLICATE = "excluded: duplicate content"
REASON_MAX_ITEMS = "excluded: max items reached"
REASON_OVER_BUDGET = "excluded: exceeds remaining token budget"
REASON_EMPTY = "excluded: empty content"
REASON_NO_BUDGET = "excluded: token budget exhausted by header"

_ELLIPSIS = "..."


# --------------------------------------------------------------------------- #
# Token counting
# --------------------------------------------------------------------------- #


@runtime_checkable
class TokenCounter(Protocol):
    """Anything that can estimate the token count of a string."""

    def __call__(self, text: str) -> int: ...


def estimate_tokens(text: str) -> int:
    """Model-agnostic token estimate.

    Uses the maximum of a word/punctuation count and a characters/4 estimate,
    which tracks common BPE tokenizers closely enough for budgeting while
    staying deterministic and dependency-free (NFR1).
    """
    if not text:
        return 0
    pieces = len(_WORD_RE.findall(text))
    by_chars = math.ceil(len(text) / 4)
    return max(pieces, by_chars)


class HeuristicTokenCounter:
    """Default, deterministic token counter."""

    def __call__(self, text: str) -> int:
        return estimate_tokens(text)


# --------------------------------------------------------------------------- #
# Retriever protocol (duck-typed so this module stays decoupled)
# --------------------------------------------------------------------------- #


@runtime_checkable
class Retriever(Protocol):
    """Minimal interface the builder needs from the retrieval component."""

    def retrieve(self, *args: Any, **kwargs: Any) -> Any: ...


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #


@dataclass
class ContextResult:
    """Output of a context build: rendered block, selected memories and trace."""

    text: str
    trace: RetrievalTrace
    included: list[ScoredMemory] = field(default_factory=list)
    excluded: list[ScoredMemory] = field(default_factory=list)

    @property
    def tokens_used(self) -> int:
        return int(getattr(self.trace, "tokens_used", 0))

    @property
    def token_budget(self) -> int:
        return int(getattr(self.trace, "token_budget", 0))

    @property
    def memory_ids(self) -> list[str]:
        return [sm.item.id for sm in self.included]

    def to_dict(self, include_trace: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "text": self.text,
            "memory_ids": self.memory_ids,
            "tokens_used": self.tokens_used,
            "token_budget": self.token_budget,
        }
        if include_trace:
            data["trace"] = self.trace.to_dict()
        return data


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _kind_value(kind: Any) -> str:
    value = getattr(kind, "value", kind)
    return str(value).lower() if value is not None else "unknown"


def _as_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return datetime.min.replace(tzinfo=timezone.utc)


def _normalise(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def _mark(sm: ScoredMemory, included: bool, reason: str) -> ScoredMemory:
    """Set ``included``/``reason`` on a scored memory, copying if immutable."""
    try:
        sm.included = included
        sm.reason = reason
        return sm
    except (AttributeError, TypeError, ValueError):
        pass
    if dataclasses.is_dataclass(sm) and not isinstance(sm, type):
        return dataclasses.replace(sm, included=included, reason=reason)
    model_copy = getattr(sm, "model_copy", None)
    if callable(model_copy):
        return model_copy(update={"included": included, "reason": reason})  # type: ignore[no-any-return]
    raise TypeError(f"Cannot update ScoredMemory of type {type(sm)!r}")


def _filter_kwargs(func: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return kwargs
    params = sig.parameters.values()
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return kwargs
    names = set(sig.parameters)
    return {k: v for k, v in kwargs.items() if k in names}


def _extract_candidates(result: Any) -> list[ScoredMemory]:
    if result is None:
        return []
    candidates = getattr(result, "candidates", None)
    if candidates is not None:
        return list(candidates)
    if isinstance(result, tuple) and result:
        first = result[0]
        if isinstance(first, (list, tuple)):
            return list(first)
        cands = getattr(first, "candidates", None)
        if cands is not None:
            return list(cands)
    if isinstance(result, Iterable):
        return list(result)
    raise TypeError(f"Unsupported retriever result type: {type(result)!r}")


def _is_archived(item: Any) -> bool:
    if bool(getattr(item, "archived", False)):
        return True
    status = getattr(item, "status", None)
    if status is not None and _kind_value(status) == "archived":
        return True
    return getattr(item, "archived_at", None) is not None


def _score_of(sm: ScoredMemory) -> float:
    try:
        return float(getattr(sm, "score", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


# --------------------------------------------------------------------------- #
# Builder
# --------------------------------------------------------------------------- #


class ContextBuilder:
    """Packs scored memories into a token-budgeted prompt block.

    Selection is greedy by descending hybrid score: each candidate is admitted
    if its rendered line fits the remaining budget; otherwise it is skipped and
    smaller, lower-scored candidates may still fit. Every candidate ends up in
    the trace with an inclusion flag and a human-readable reason.
    """

    def __init__(
        self,
        retriever: Retriever | None = None,
        *,
        token_budget: int = 1024,
        top_k: int = 20,
        token_counter: [REDACTED:assigned_secret], int] | None = None,
        header: str = "Relevant memories:",
        order: OrderMode = "score",
        min_score: float | None = None,
        max_items: int | None = None,
        dedupe: bool = True,
        truncate_oversized: bool = True,
        min_truncated_tokens: int = 16,
        show_timestamps: bool = True,
        show_tags: bool = True,
    ) -> None:
        if token_budget <= 0:
            raise ValueError("token_budget must be positive")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if order not in ("score", "chronological", "kind"):
            raise ValueError(f"Unknown order mode: {order!r}")
        if max_items is not None and max_items < 0:
            raise ValueError("max_items must be non-negative")
        if min_truncated_tokens < 1:
            raise ValueError("min_truncated_tokens must be at least 1")
        self.retriever = retriever
        self.token_budget = int(token_budget)
        self.top_k = int(top_k)
        self.token_counter: [REDACTED:assigned_secret], int] = token_counter or HeuristicTokenCounter()
        self.header = header or ""
        self.order: OrderMode = order
        self.min_score = min_score
        self.max_items = max_items
        self.dedupe = dedupe
        self.truncate_oversized = truncate_oversized
        self.min_truncated_tokens = int(min_truncated_tokens)
        self.show_timestamps = show_timestamps
        self.show_tags = show_tags

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def count_tokens(self, text: str) -> int:
        return int(self.token_counter(text))

    def build(
        self,
        query: str = "",
        candidates: Sequence[ScoredMemory] | None = None,
        *,
        token_budget: int | None = None,
        top_k: int | None = None,
        **retrieve_kwargs: Any,
    ) -> ContextResult:
        """Retrieve (if needed) and pack candidates into a context block."""
        if candidates is None:
            if self.retriever is None:
                raise ValueError("No candidates given and no retriever configured")
            kwargs: dict[str, Any] = {"query": query, "top_k": top_k or self.top_k}
            kwargs.update(retrieve_kwargs)
            result = self.retriever.retrieve(**_filter_kwargs(self.retriever.retrieve, kwargs))
            candidates = _extract_candidates(result)
        return self.build_from_candidates(
            candidates, query=query, token_budget=[REDACTED:assigned_secret], **retrieve_kwargs
        )

    def build_from_candidates(
        self,
        candidates: Iterable[ScoredMemory],
        *,
        query: str = "",
        token_budget: int | None = None,
        **trace_extra: Any,
    ) -> ContextResult:
        """Select, order and render the given candidates within the budget."""
        budget = self.token_budget if token_budget is None else int(token_budget)
        if budget <= 0:
            raise ValueError("token_budget must be positive")

        ranked = sorted(
            list(candidates),
            key=lambda sm: (-_score_of(sm), str(getattr(sm.item, "id", ""))),
        )

        marked: list[ScoredMemory] = []
        included: list[ScoredMemory] = []
        excluded: list[ScoredMemory] = []
        included_lines: list[tuple[ScoredMemory, str]] = []
        seen: set[str] = set()

        header_tokens = self.count_tokens(self.header) if self.header else 0
        header_exhausts = bool(self.header) and header_tokens >= budget

        for sm in ranked:
            item = sm.item
            content = str(getattr(item, "content", "") or "")
            reason: str
            line: str | None = None

            if header_exhausts:
                reason = REASON_NO_BUDGET
            elif _is_archived(item):
                reason = REASON_ARCHIVED
            elif self.min_score is not None and _score_of(sm) < self.min_score:
                reason = REASON_BELOW_MIN_SCORE
            elif not content.strip():
                reason = REASON_EMPTY
            elif self.dedupe and _normalise(content) in seen:
                reason = REASON_DUPLICATE
            elif self.max_items is not None and len(included_lines) >= self.max_items:
                reason = REASON_MAX_ITEMS
            else:
                current = [ln for _, ln in included_lines]
                full_line = self.render_item(sm)
                if self._fits(current + [full_line], budget):
                    line = full_line
                    reason = REASON_INCLUDED
                elif self.truncate_oversized:
                    line = self._truncate_to_fit(sm, current, budget)
                    reason = REASON_INCLUDED_TRUNCATED if line is not None else REASON_OVER_BUDGET
                else:
                    reason = REASON_OVER_BUDGET

            is_included = line is not None
            new_sm = _mark(sm, is_included, reason)
            marked.append(new_sm)
            if is_included:
                assert line is not None
                included_lines.append((new_sm, line))
                included.append(new_sm)
                if self.dedupe:
                    seen.add(_normalise(content))
            else:
                excluded.append(new_sm)

        ordered = self._order(included_lines)
        text = self._render([ln for _, ln in ordered])
        tokens_used = self.count_tokens(text) if text else 0

        trace = self._make_trace(
            query=query,
            candidates=marked,
            token_budget=budget,
            tokens_used=[REDACTED:assigned_secret],
            extra=trace_extra,
        )
        return ContextResult(
            text=text,
            trace=trace,
            included=[sm for sm, _ in ordered],
            excluded=excluded,
        )

    def render_item(self, sm: ScoredMemory, content: str | None = None) -> str:
        """Render a single memory as one prompt line."""
        item = sm.item
        body = _WS_RE.sub(" ", str(content if content is not None else getattr(item, "content", "") or "")).strip()
        meta = [_kind_value(getattr(item, "kind", None))]
        if self.show_timestamps:
            ts = getattr(item, "created_at", None)
            if isinstance(ts, datetime):
                meta.append(_as_datetime(ts).strftime("%Y-%m-%d %H:%M"))
        line = f"- [{', '.join(meta)}] {body}"
        if self.show_tags:
            tags = [str(t) for t in (getattr(item, "tags", None) or []) if str(t)]
            if tags:
                line += f" (tags: {', '.join(tags)})"
        return line

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _render(self, lines: list[str]) -> str:
        if not lines:
            return ""
        parts = ([self.header] if self.header else []) + lines
        return "\n".join(parts)

    def _fits(self, lines: list[str], budget: int) -> bool:
        return self.count_tokens(self._render(lines)) <= budget

    def _truncate_to_fit(
        self, sm: ScoredMemory, current: list[str], budget: int
    ) -> str | None:
        used = self.count_tokens(self._render(current)) if current else (
            self.count_tokens(self.header) if self.header else 0
        )
        if budget - used < self.min_truncated_tokens:
            return None
        content = _WS_RE.sub(" ", str(getattr(sm.item, "content", "") or "")).strip()
        lo, hi, best = 1, len(content) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = self.render_item(sm, content[:mid].rstrip() + _ELLIPSIS)
            if self._fits(current + [candidate], budget):
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if best is None:
            return None
        cut = content[:best]
        space = cut.rfind(" ")
        if space > 0 and best < len(content) and content[best] != " ":
            trimmed = cut[:space]
            if trimmed.strip():
                cut = trimmed
        line = self.render_item(sm, cut.rstrip() + _ELLIPSIS)
        new_tokens = self.count_tokens(self._render(current + [line])) - used
        if new_tokens < 1 or not self._fits(current + [line], budget):
            return None
        return line

    def _order(
        self, pairs: list[tuple[ScoredMemory, str]]
    ) -> list[tuple[ScoredMemory, str]]:
        if self.order == "chronological":
            return sorted(
                pairs,
                key=lambda p: (_as_datetime(getattr(p[0].item, "created_at", None)), -_score_of(p[0])),
            )
        if self.order == "kind":
            return sorted(
                pairs,
                key=lambda p: (
                    _KIND_ORDER.get(_kind_value(getattr(p[0].item, "kind", None)), len(_KIND_ORDER)),
                    -_score_of(p[0]),
                ),
            )
        return list(pairs)

    def _make_trace(
        self,
        *,
        query: str,
        candidates: list[ScoredMemory],
        token_budget: int,
        tokens_used: int,
        extra: dict[str, Any],
    ) -> RetrievalTrace:
        data: dict[str, Any] = dict(extra)
        data.update(
            {
                "query": query,
                "candidates": candidates,
                "token_budget": token_budget,
                "tokens_used": tokens_used,
            }
        )
        return RetrievalTrace(**_filter_kwargs(RetrievalTrace, data))
