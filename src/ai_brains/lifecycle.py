"""Memory lifecycle: forgetting/decay policy, consolidation runs and feedback reinforcement.

The LLM stays stateless, so AI brains decides when memories fade and when they
are reinforced. This module holds that logic:

* :class:`ForgettingPolicy` computes a time-decayed *effective strength* for
  each memory. A consolidation run reports items whose strength has fallen
  below a configurable threshold as *faded* (FR5). By default (``action
  "keep"``) nothing is removed: knowledge never stops growing, and decay only
  lowers how highly a memory ranks. Archiving or deleting faded items must be
  switched on explicitly with ``action "archive"`` or ``"delete"``.
* :class:`FeedbackService` applies positive or negative outcome feedback to
  memories used in a turn and updates their importance incrementally, without
  any model retraining (FR6).

Both components only talk to the :class:`~ai_brains.ports.MemoryStore` port,
so they behave identically on the SQLite and PostgreSQL backends.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ai_brains.domain import MemoryItem
    from ai_brains.ports import MemoryStore

__all__ = [
    "AuditHook",
    "ConsolidationAction",
    "ConsolidationDecision",
    "ConsolidationReport",
    "FeedbackOutcome",
    "FeedbackResult",
    "FeedbackService",
    "ForgettingPolicy",
]

logger = logging.getLogger(__name__)

ConsolidationAction = Literal["keep", "archive", "delete"]

#: Spellings accepted for the default action, which keeps faded memories.
_KEEP_ALIASES = frozenset({"keep", "none", "off"})

#: Optional audit callback: ``hook(action, details)``. The service layer wires
#: this to the append-only audit log (SEC3).
AuditHook = Callable[[str, dict[str, Any]], None]

_SECONDS_PER_DAY = 86_400.0
_LN2 = math.log(2.0)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if math.isnan(value):
        return low
    return max(low, min(high, value))


def _safe_float(value: Any, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(result) else result


def _emit_audit(hook: AuditHook | None, action: str, details: dict[str, Any]) -> None:
    if hook is None:
        return
    try:
        hook(action, details)
    except Exception:  # pragma: no cover - audit must never break the lifecycle
        logger.exception("audit hook failed for action %s", action)


# --------------------------------------------------------------------------- #
# Forgetting policy
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ConsolidationDecision:
    """What a consolidation run decided for one memory item."""

    id: str
    namespace: str
    stored_strength: float
    effective_strength: float
    action: Literal["keep", "archive", "delete", "purge"]
    reason: str
    faded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "namespace": self.namespace,
            "stored_strength": round(self.stored_strength, 6),
            "effective_strength": round(self.effective_strength, 6),
            "action": self.action,
            "reason": self.reason,
            "faded": self.faded,
        }


@dataclass
class ConsolidationReport:
    """Summary of a consolidation run over one or more namespaces."""

    namespaces: list[str]
    started_at: datetime
    finished_at: datetime | None = None
    dry_run: bool = False
    examined: int = 0
    kept: int = 0
    faded: int = 0
    archived: int = 0
    deleted: int = 0
    purged: int = 0
    decisions: list[ConsolidationDecision] = field(default_factory=list)

    @property
    def changed(self) -> int:
        return self.archived + self.deleted + self.purged

    def to_dict(self, include_decisions: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "namespaces": list(self.namespaces),
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "dry_run": self.dry_run,
            "examined": self.examined,
            "kept": self.kept,
            "faded": self.faded,
            "archived": self.archived,
            "deleted": self.deleted,
            "purged": self.purged,
        }
        if include_decisions:
            data["decisions"] = [d.to_dict() for d in self.decisions]
        return data


@dataclass
class ForgettingPolicy:
    """Exponential, importance-aware decay with threshold-based forgetting.

    The effective strength of an item is::

        strength * 2 ** (-age_days / half_life)

    where ``age_days`` is measured from ``last_accessed_at`` (falling back to
    ``created_at``) and the half life grows with importance and access count::

        half_life = half_life_days
                    * (1 + importance_weight * importance)
                    * (1 + access_weight * log1p(access_count))

    The stored ``strength`` is the value at the last access/reinforcement; the
    decay is always derived from timestamps, so running consolidation several
    times never decays an item twice.
    """

    half_life_days: float = 30.0
    threshold: float = 0.05
    action: ConsolidationAction = "keep"
    importance_weight: float = 2.0
    access_weight: float = 0.5
    min_age_days: float = 1.0
    protect_importance: float | None = 0.95
    purge_archived_after_days: float | None = None

    def __post_init__(self) -> None:
        if self.half_life_days <= 0:
            raise ValueError("half_life_days must be positive")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be within [0, 1]")
        action = str(self.action).lower()
        if action in _KEEP_ALIASES:
            action = "keep"
        if action not in ("keep", "archive", "delete"):
            raise ValueError("action must be 'keep', 'archive' or 'delete'")
        self.action = action  # type: ignore[assignment]
        if self.importance_weight < 0 or self.access_weight < 0:
            raise ValueError("decay weights must be non-negative")
        if self.min_age_days < 0:
            raise ValueError("min_age_days must be non-negative")
        if self.purge_archived_after_days is not None and self.purge_archived_after_days < 0:
            raise ValueError("purge_archived_after_days must be non-negative")

    # -- construction -------------------------------------------------------

    @classmethod
    def from_settings(cls, settings: Any) -> ForgettingPolicy:
        """Build a policy from a settings object, tolerating missing fields."""

        defaults = cls()

        def pick(*names: str, default: Any) -> Any:
            for name in names:
                value = getattr(settings, name, None)
                if value is not None:
                    return value
            return default

        protect = pick("protect_importance", "forget_protect_importance", default=None)
        purge = pick("purge_archived_after_days", "forget_purge_after_days", default=None)
        return cls(
            half_life_days=float(
                pick("decay_half_life_days", "half_life_days", default=defaults.half_life_days)
            ),
            threshold=float(
                pick("forget_threshold", "forgetting_threshold", default=defaults.threshold)
            ),
            action=str(pick("forget_action", "forgetting_action", default=defaults.action)).lower(),  # type: ignore[arg-type]
            importance_weight=float(
                pick("decay_importance_weight", default=defaults.importance_weight)
            ),
            access_weight=float(pick("decay_access_weight", default=defaults.access_weight)),
            min_age_days=float(pick("forget_min_age_days", default=defaults.min_age_days)),
            protect_importance=(
                float(protect) if protect is not None else defaults.protect_importance
            ),
            purge_archived_after_days=float(purge) if purge is not None else None,
        )

    # -- decay maths --------------------------------------------------------

    def effective_half_life(self, item: MemoryItem) -> float:
        importance = _clamp(_safe_float(getattr(item, "importance", 0.0), 0.0))
        accesses = max(0, int(getattr(item, "access_count", 0) or 0))
        return (
            self.half_life_days
            * (1.0 + self.importance_weight * importance)
            * (1.0 + self.access_weight * math.log1p(accesses))
        )

    def age_days(self, item: MemoryItem, now: datetime | None = None) -> float:
        now_utc = _as_utc(now) or _utcnow()
        reference = _as_utc(getattr(item, "last_accessed_at", None)) or _as_utc(
            getattr(item, "created_at", None)
        )
        if reference is None:
            return 0.0
        return max(0.0, (now_utc - reference).total_seconds() / _SECONDS_PER_DAY)

    def created_age_days(self, item: MemoryItem, now: datetime | None = None) -> float:
        now_utc = _as_utc(now) or _utcnow()
        created = _as_utc(getattr(item, "created_at", None))
        if created is None:
            return 0.0
        return max(0.0, (now_utc - created).total_seconds() / _SECONDS_PER_DAY)

    def decayed_strength(self, item: MemoryItem, now: datetime | None = None) -> float:
        """Return the item's current strength after time decay, in ``[0, 1]``."""

        base = _clamp(_safe_float(getattr(item, "strength", 1.0), 1.0))
        age = self.age_days(item, now)
        if age <= 0.0 or base <= 0.0:
            return base
        half_life = self.effective_half_life(item)
        return _clamp(base * math.exp(-_LN2 * age / half_life))

    def is_protected(self, item: MemoryItem) -> bool:
        if self.protect_importance is None:
            return False
        importance = _safe_float(getattr(item, "importance", 0.0), 0.0)
        return importance >= self.protect_importance

    def evaluate(self, item: MemoryItem, now: datetime | None = None) -> ConsolidationDecision:
        """Decide what should happen to a single item at ``now``."""

        now_utc = _as_utc(now) or _utcnow()
        stored = _clamp(_safe_float(getattr(item, "strength", 1.0), 1.0))
        effective = self.decayed_strength(item, now_utc)
        item_id = str(getattr(item, "id", ""))
        namespace = str(getattr(item, "namespace", ""))

        if bool(getattr(item, "archived", False)):
            if (
                self.purge_archived_after_days is not None
                and self.age_days(item, now_utc) >= self.purge_archived_after_days
            ):
                return ConsolidationDecision(
                    item_id,
                    namespace,
                    stored,
                    effective,
                    "purge",
                    f"archived and idle for >= {self.purge_archived_after_days:g} days",
                )
            return ConsolidationDecision(
                item_id, namespace, stored, effective, "keep", "already archived"
            )

        if self.is_protected(item):
            return ConsolidationDecision(
                item_id,
                namespace,
                stored,
                effective,
                "keep",
                f"protected: importance >= {self.protect_importance:g}",
            )
        if self.created_age_days(item, now_utc) < self.min_age_days:
            return ConsolidationDecision(
                item_id,
                namespace,
                stored,
                effective,
                "keep",
                f"younger than min age {self.min_age_days:g} days",
            )
        if effective < self.threshold:
            reason = f"strength {effective:.4f} below threshold {self.threshold:g}"
            if self.action == "keep":
                reason = f"faded ({reason}); kept because forgetting is off"
            return ConsolidationDecision(
                item_id, namespace, stored, effective, self.action, reason, faded=True
            )
        return ConsolidationDecision(
            item_id,
            namespace,
            stored,
            effective,
            "keep",
            f"strength {effective:.4f} at or above threshold {self.threshold:g}",
        )

    # -- consolidation ------------------------------------------------------

    def consolidate(
        self,
        store: MemoryStore,
        namespaces: str | Sequence[str],
        *,
        now: datetime | None = None,
        dry_run: bool = False,
        audit: AuditHook | None = None,
        actor: str | None = None,
    ) -> ConsolidationReport:
        """Run a consolidation pass over ``namespaces``.

        Faded memories are counted in ``report.faded``. They are archived or
        deleted only when the policy's action says so; the default keeps them.
        """

        ns_list = [namespaces] if isinstance(namespaces, str) else list(dict.fromkeys(namespaces))
        now_utc = _as_utc(now) or _utcnow()
        report = ConsolidationReport(namespaces=ns_list, started_at=now_utc, dry_run=dry_run)
        include_archived = self.purge_archived_after_days is not None

        for namespace in ns_list:
            items = store.list(namespace, include_archived)
            for item in items:
                report.examined += 1
                decision = self.evaluate(item, now_utc)
                report.decisions.append(decision)
                if decision.faded:
                    report.faded += 1

                if decision.action == "keep":
                    report.kept += 1
                    continue

                if decision.action == "archive":
                    report.archived += 1
                    if not dry_run:
                        item.archived = True
                        store.update(item)
                elif decision.action == "delete":
                    report.deleted += 1
                    if not dry_run:
                        store.delete(decision.id)
                else:  # purge
                    report.purged += 1
                    if not dry_run:
                        store.delete(decision.id)

                if not dry_run:
                    _emit_audit(
                        audit,
                        f"memory.{'delete' if decision.action == 'purge' else decision.action}",
                        {
                            "actor": actor,
                            "namespace": decision.namespace,
                            "memory_id": decision.id,
                            "reason": decision.reason,
                            "effective_strength": round(decision.effective_strength, 6),
                            "source": "consolidation",
                        },
                    )

        report.finished_at = _utcnow()
        if not dry_run and report.changed:
            _emit_audit(
                audit,
                "lifecycle.consolidate",
                {"actor": actor, **report.to_dict(include_decisions=False)},
            )
        return report


# --------------------------------------------------------------------------- #
# Feedback reinforcement
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FeedbackOutcome:
    """Result of applying feedback to a single memory."""

    id: str
    status: Literal["updated", "missing", "forbidden"]
    importance_before: float | None = None
    importance_after: float | None = None
    strength_before: float | None = None
    strength_after: float | None = None

    def to_dict(self) -> dict[str, Any]:
        def r(value: float | None) -> float | None:
            return None if value is None else round(value, 6)

        return {
            "id": self.id,
            "status": self.status,
            "importance_before": r(self.importance_before),
            "importance_after": r(self.importance_after),
            "strength_before": r(self.strength_before),
            "strength_after": r(self.strength_after),
        }


@dataclass
class FeedbackResult:
    """Aggregate result of a feedback call."""

    positive: bool
    weight: float
    outcomes: list[FeedbackOutcome] = field(default_factory=list)

    @property
    def updated(self) -> list[str]:
        return [o.id for o in self.outcomes if o.status == "updated"]

    @property
    def missing(self) -> list[str]:
        return [o.id for o in self.outcomes if o.status == "missing"]

    @property
    def forbidden(self) -> list[str]:
        return [o.id for o in self.outcomes if o.status == "forbidden"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "positive": self.positive,
            "weight": self.weight,
            "updated": self.updated,
            "missing": self.missing,
            "forbidden": self.forbidden,
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


@dataclass
class FeedbackService:
    """Incrementally updates importance and strength from outcome feedback.

    Positive feedback moves importance toward 1 and negative feedback toward 0
    using an exponential-moving-average style step::

        positive: importance += lr * weight * (1 - importance)
        negative: importance -= lr * weight * importance

    Positive feedback also restores strength (and resets the decay clock);
    negative feedback weakens it so the item fades sooner. No model is
    retrained; only stored scalars change.
    """

    store: MemoryStore
    learning_rate: float = 0.2
    strength_boost: float = 0.3
    strength_penalty: float = 0.2
    audit: AuditHook | None = None

    def __post_init__(self) -> None:
        for name in ("learning_rate", "strength_boost", "strength_penalty"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")

    @classmethod
    def from_settings(
        cls, store: MemoryStore, settings: Any, *, audit: AuditHook | None = None
    ) -> FeedbackService:
        def pick(name: str, default: float) -> float:
            value = getattr(settings, name, None)
            return default if value is None else float(value)

        return cls(
            store=store,
            learning_rate=pick("feedback_learning_rate", 0.2),
            strength_boost=pick("feedback_strength_boost", 0.3),
            strength_penalty=pick("feedback_strength_penalty", 0.2),
            audit=audit,
        )

    def importance_delta(self, importance: float, positive: bool, weight: float = 1.0) -> float:
        importance = _clamp(importance)
        step = self.learning_rate * _clamp(weight)
        return step * (1.0 - importance) if positive else -step * importance

    def apply(
        self,
        memory_ids: Iterable[str],
        positive: bool,
        *,
        weight: float = 1.0,
        allowed_namespaces: Iterable[str] | None = None,
        now: datetime | None = None,
        actor: str | None = None,
    ) -> FeedbackResult:
        """Apply feedback to the given memories.

        ``allowed_namespaces`` restricts which items may be modified (SEC2);
        items in other namespaces are reported as ``forbidden`` and untouched.
        """

        weight = _clamp(_safe_float(weight, 1.0))
        allowed = set(allowed_namespaces) if allowed_namespaces is not None else None
        now_utc = _as_utc(now) or _utcnow()
        result = FeedbackResult(positive=positive, weight=weight)

        for memory_id in dict.fromkeys(str(m) for m in memory_ids):
            item = self.store.get(memory_id)
            if item is None:
                result.outcomes.append(FeedbackOutcome(memory_id, "missing"))
                continue
            if allowed is not None and item.namespace not in allowed:
                result.outcomes.append(FeedbackOutcome(memory_id, "forbidden"))
                continue

            imp_before = _clamp(_safe_float(item.importance, 0.0))
            str_before = _clamp(_safe_float(item.strength, 1.0))
            delta = self.importance_delta(imp_before, positive, weight)

            item.reinforce(delta)
            # Normalise regardless of how MemoryItem.reinforce treats strength.
            item.importance = _clamp(imp_before + delta)
            if positive:
                item.strength = _clamp(str_before + self.strength_boost * weight * (1.0 - str_before))
                item.last_accessed_at = now_utc
            else:
                item.strength = _clamp(str_before - self.strength_penalty * weight * str_before)

            self.store.update(item)
            outcome = FeedbackOutcome(
                memory_id,
                "updated",
                importance_before=imp_before,
                importance_after=item.importance,
                strength_before=str_before,
                strength_after=item.strength,
            )
            result.outcomes.append(outcome)
            _emit_audit(
                self.audit,
                "memory.feedback",
                {
                    "actor": actor,
                    "namespace": item.namespace,
                    "memory_id": memory_id,
                    "positive": positive,
                    "weight": weight,
                    **{k: v for k, v in outcome.to_dict().items() if k not in ("id", "status")},
                },
            )

        return result

    def positive(self, memory_ids: Iterable[str], **kwargs: Any) -> FeedbackResult:
        return self.apply(memory_ids, True, **kwargs)

    def negative(self, memory_ids: Iterable[str], **kwargs: Any) -> FeedbackResult:
        return self.apply(memory_ids, False, **kwargs)
