"""MemoryService facade and factory wiring for AI brains.

The :class:`MemoryService` orchestrates the use cases of the memory layer:
ingest, query, per-turn context building, feedback, forgetting, consolidation,
export and namespace deletion. It also enforces namespace access rules and
writes the append-only audit log.

The factory (:func:`create_service`) reads the settings and picks the storage
backend: a local SQLite file by default, or PostgreSQL when a connection URL
is configured. Memory items, API keys, access grants and the audit log all
live in the selected database, so both backends behave the same way.

The service works fully offline. It needs no network access unless an
OpenAI-compatible LLM endpoint is configured explicitly.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Callable, Iterable, Sequence

import numpy as np

from .domain import MemoryItem, MemoryKind, RetrievalTrace, ScoredMemory

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .ports import Embedder, LLMAdapter, MemoryStore, VectorBatch

__all__ = [
    "AccessDeniedError",
    "AuthenticationError",
    "ConsolidationReport",
    "ContextResult",
    "MemoryService",
    "NotFoundError",
    "ServiceConfig",
    "ServiceError",
    "SecurityManager",
    "build_service",
    "create_service",
    "estimate_tokens",
]


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class ServiceError(Exception):
    """Base error raised by the memory service."""


class NotFoundError(ServiceError, KeyError):
    """Raised when a referenced memory or namespace does not exist."""

    def __str__(self) -> str:  # KeyError quotes its message; undo that
        return str(self.args[0]) if self.args else "not found"


class AccessDeniedError(ServiceError, PermissionError):
    """Raised when an agent touches a namespace it may not access."""


class AuthenticationError(ServiceError):
    """Raised when an API key is missing or unknown."""


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

_ENV_PREFIX = "AI_BRAINS_"
_TRUE = {"1", "true", "yes", "on", "y", "t"}
_FALSE = {"0", "false", "no", "off", "n", "f", ""}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: datetime | None) -> datetime:
    if value is None:
        return _now()
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    if math.isnan(value):
        return low
    return max(low, min(high, value))


def estimate_tokens(text: str) -> int:
    """Cheap, model-agnostic token estimate (about four characters per token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _unwrap_secret(value: Any) -> Any:
    getter = getattr(value, "get_secret_value", None)
    if callable(getter):
        return getter()
    return value


def _setting(settings: Any, names: Sequence[str], default: Any = None) -> Any:
    """Read the first available attribute from *settings*, then fall back to the environment."""
    for name in names:
        if settings is not None:
            try:
                value = getattr(settings, name)
            except Exception:  # noqa: BLE001 - settings objects may raise anything
                value = None
            if callable(value):
                # Settings may expose derived values as methods (for example
                # ``Settings.api_key_map()``); read them by calling them.
                try:
                    value = value()
                except TypeError:
                    value = None
            value = _unwrap_secret(value)
            if value is None or value == "":
                continue
            if isinstance(value, (dict, list, tuple)) and not value:
                continue
            return value
    for name in names:
        env = os.environ.get(_ENV_PREFIX + name.upper())
        if env is not None and env != "":
            return env
    return default


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    return default


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _as_str(value: Any, default: str | None) -> str | None:
    if value is None:
        return default
    text = str(value).strip()
    return text or default


def _jsonable(value: Any) -> Any:
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, datetime):
        return _aware(value).isoformat()
    if isinstance(value, np.ndarray):
        return value.astype(float).tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    return value


def _item_to_dict(item: MemoryItem, *, include_embedding: bool = False) -> dict[str, Any]:
    if dataclasses.is_dataclass(item) and not isinstance(item, type):
        raw = {f.name: getattr(item, f.name) for f in dataclasses.fields(item)}
    else:
        raw = {k: v for k, v in vars(item).items() if not k.startswith("_")}
    if not include_embedding:
        raw.pop("embedding", None)
    elif raw.get("embedding") is not None:
        raw["embedding"] = [float(x) for x in raw["embedding"]]
    return _jsonable(raw)


def _scored_to_dict(scored: ScoredMemory) -> dict[str, Any]:
    return {
        "id": scored.item.id,
        "namespace": scored.item.namespace,
        "kind": _jsonable(scored.item.kind),
        "content": scored.item.content,
        "tags": list(scored.item.tags or []),
        "similarity": round(float(scored.similarity), 6),
        "recency": round(float(scored.recency), 6),
        "importance": round(float(scored.importance), 6),
        "score": round(float(scored.score), 6),
        "included": bool(scored.included),
        "reason": scored.reason,
    }


def _parse_kind(value: Any) -> MemoryKind:
    if isinstance(value, MemoryKind):
        return value
    text = str(value).strip()
    try:
        return MemoryKind(text.lower())
    except ValueError:
        pass
    try:
        return MemoryKind[text.upper()]
    except KeyError as exc:
        valid = ", ".join(k.name.lower() for k in MemoryKind)
        raise ServiceError(f"unknown memory kind {value!r}; expected one of: {valid}") from exc


# --------------------------------------------------------------------------- #
# Redaction (delegates to ai_brains.redaction when available)
# --------------------------------------------------------------------------- #

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_PHONE_RE = re.compile(
    r"(?<![\w])(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){1,4}\d{2,4}(?![\w])"
)
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _fallback_redact(text: str) -> str:
    text = _EMAIL_RE.sub("[EMAIL]", text)

    def _card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group(0))
        return "[CARD]" if 13 <= len(digits) <= 19 else match.group(0)

    text = _CARD_RE.sub(_card, text)

    def _phone(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _ISO_DATE_RE.fullmatch(raw.strip()):
            return raw
        digits = re.sub(r"\D", "", raw)
        return "[PHONE]" if 7 <= len(digits) <= 15 else raw

    return _PHONE_RE.sub(_phone, text)


def _load_redactor() -> Callable[[str], str]:
    try:
        from . import redaction as _redaction  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - optional module
        return _fallback_redact

    candidate: Any = None
    for name in ("redact", "redact_text", "mask_pii"):
        candidate = getattr(_redaction, name, None)
        if callable(candidate):
            break
        candidate = None
    if candidate is None:
        cls = getattr(_redaction, "Redactor", None) or getattr(_redaction, "PIIRedactor", None)
        if cls is not None:
            try:
                instance = cls()
                candidate = getattr(instance, "redact", None)
            except Exception:  # noqa: BLE001
                candidate = None
    if not callable(candidate):
        return _fallback_redact

    func = candidate

    def _redact(text: str) -> str:
        try:
            result = func(text)
        except Exception:  # noqa: BLE001 - never store unredacted content on failure
            return _fallback_redact(text)
        if isinstance(result, str):
            return result
        if isinstance(result, tuple) and result and isinstance(result[0], str):
            return result[0]
        for attr in ("text", "redacted", "content"):
            value = getattr(result, attr, None)
            if isinstance(value, str):
                return value
        return _fallback_redact(text)

    return _redact


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass
class ServiceConfig:
    """Normalised runtime configuration used by the service and the factory."""

    backend: str = "sqlite"
    sqlite_path: str = "ai_brains.db"
    postgres_url: str | None = None
    default_namespace: str = "default"
    token_budget: int = 1024
    top_k: int = 5
    context_top_k: int = 20
    weight_similarity: float = 0.6
    weight_recency: float = 0.2
    weight_importance: float = 0.2
    min_similarity: float = 0.0
    recency_half_life_hours: float = 72.0
    decay_half_life_days: float = 30.0
    forget_threshold: float = 0.1
    forget_action: str = "keep"
    feedback_step: float = 0.1
    redaction_enabled: bool = True
    embedding_dim: int = 384
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None
    api_keys: dict[str, str] = field(default_factory=dict)
    candidate_pool_factor: int = 8
    min_candidate_pool: int = 64
    turn_cache_size: int = 1000

    @classmethod
    def from_settings(cls, settings: Any = None) -> ServiceConfig:
        d = cls()
        postgres_url = _as_str(
            _setting(settings, ("postgres_url", "postgres_dsn", "pg_dsn", "database_url")), None
        )
        sqlite_path = _as_str(
            _setting(settings, ("sqlite_path", "db_path", "database_path")), d.sqlite_path
        ) or d.sqlite_path
        backend = (
            _as_str(_setting(settings, ("storage_backend", "store_backend", "backend", "storage")), "auto")
            or "auto"
        ).lower()

        if postgres_url and postgres_url.startswith("sqlite"):
            # A database URL may point at SQLite as well.
            sqlite_path = postgres_url.split(":///", 1)[-1] or sqlite_path
            postgres_url = None
        if backend in {"auto", ""}:
            backend = "postgres" if postgres_url else "sqlite"
        if backend in {"postgresql", "pg", "psql"}:
            backend = "postgres"
        if backend not in {"sqlite", "postgres"}:
            raise ServiceError(f"unsupported storage backend {backend!r}; use 'sqlite' or 'postgres'")
        if backend == "postgres" and not postgres_url:
            raise ServiceError("storage backend 'postgres' selected but no PostgreSQL URL is configured")

        forget_action = (
            _as_str(_setting(settings, ("forget_action", "forgetting_action")), d.forget_action)
            or d.forget_action
        ).lower()
        if forget_action in {"none", "off"}:
            forget_action = "keep"
        if forget_action not in {"keep", "archive", "delete"}:
            forget_action = "keep"

        return cls(
            backend=backend,
            sqlite_path=sqlite_path,
            postgres_url=_normalise_pg_url(postgres_url) if postgres_url else None,
            default_namespace=_as_str(
                _setting(settings, ("default_namespace", "namespace")), d.default_namespace
            )
            or d.default_namespace,
            token_budget=max(1, _as_int(
                _setting(settings, ("token_budget", "default_token_budget", "context_token_budget")),
                d.token_budget,
            )),
            top_k=max(1, _as_int(_setting(settings, ("top_k", "default_top_k", "retrieval_top_k")), d.top_k)),
            context_top_k=max(1, _as_int(_setting(settings, ("context_top_k", "context_candidates")), d.context_top_k)),
            weight_similarity=_as_float(
                _setting(settings, ("weight_similarity", "similarity_weight", "w_similarity")), d.weight_similarity
            ),
            weight_recency=_as_float(
                _setting(settings, ("weight_recency", "recency_weight", "w_recency")), d.weight_recency
            ),
            weight_importance=_as_float(
                _setting(settings, ("weight_importance", "importance_weight", "w_importance")), d.weight_importance
            ),
            min_similarity=_as_float(_setting(settings, ("min_similarity", "similarity_threshold")), d.min_similarity),
            recency_half_life_hours=max(1e-6, _as_float(
                _setting(settings, ("recency_half_life_hours", "recency_half_life")), d.recency_half_life_hours
            )),
            decay_half_life_days=max(1e-6, _as_float(
                _setting(settings, ("decay_half_life_days", "decay_half_life", "strength_half_life_days")),
                d.decay_half_life_days,
            )),
            forget_threshold=_as_float(
                _setting(settings, ("forget_threshold", "strength_threshold", "decay_threshold")), d.forget_threshold
            ),
            forget_action=forget_action,
            feedback_step=_as_float(_setting(settings, ("feedback_step", "feedback_delta")), d.feedback_step),
            redaction_enabled=_as_bool(
                _setting(settings, ("redaction_enabled", "redact_pii", "redaction")), d.redaction_enabled
            ),
            embedding_dim=max(8, _as_int(_setting(settings, ("embedding_dim", "embedder_dim", "dim")), d.embedding_dim)),
            llm_base_url=_as_str(_setting(settings, ("llm_base_url", "openai_base_url")), None),
            llm_model=_as_str(_setting(settings, ("llm_model", "openai_model")), None),
            llm_api_key=_as_str(_setting(settings, ("llm_api_key", "openai_api_key")), None),
            api_keys=_parse_api_keys(_setting(settings, ("api_keys", "api_key_map"))),
        )


def _normalise_pg_url(url: str) -> str:
    for prefix in ("postgresql+psycopg://", "postgresql+psycopg2://", "postgres+psycopg://"):
        if url.startswith(prefix):
            return "postgresql://" + url[len(prefix):]
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://"):]
    return url


def _parse_api_keys(raw: Any) -> dict[str, str]:
    """Accept ``{"key": "agent"}``, a JSON object, or ``"key1:agent1,key2:agent2"``."""
    if not raw:
        return {}
    if isinstance(raw, dict):
        return {str(_unwrap_secret(k)): str(v) for k, v in raw.items() if k and v}
    text = str(_unwrap_secret(raw)).strip()
    if text.startswith("{"):
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items() if k and v}
        except json.JSONDecodeError:
            pass
    result: dict[str, str] = {}
    for part in re.split(r"[,;\s]+", text):
        if ":" in part:
            key, agent = part.split(":", 1)
            if key.strip() and agent.strip():
                result[key.strip()] = agent.strip()
    return result


# --------------------------------------------------------------------------- #
# Security: API keys, access grants and append-only audit log
# --------------------------------------------------------------------------- #

_SQLITE_SECURITY_DDL = (
    """CREATE TABLE IF NOT EXISTS ab_api_keys (
        key_hash TEXT PRIMARY KEY,
        agent TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS ab_grants (
        namespace TEXT NOT NULL,
        grantee TEXT NOT NULL,
        permission TEXT NOT NULL,
        granted_by TEXT,
        created_at TEXT NOT NULL,
        PRIMARY KEY (namespace, grantee)
    )""",
    """CREATE TABLE IF NOT EXISTS ab_audit (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL,
        actor TEXT,
        action TEXT NOT NULL,
        namespace TEXT,
        target TEXT,
        details TEXT
    )""",
    "CREATE INDEX IF NOT EXISTS ab_audit_ns_idx ON ab_audit (namespace)",
    "CREATE INDEX IF NOT EXISTS ab_grants_grantee_idx ON ab_grants (grantee)",
    """CREATE TRIGGER IF NOT EXISTS ab_audit_no_update BEFORE UPDATE ON ab_audit
       BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END""",
    """CREATE TRIGGER IF NOT EXISTS ab_audit_no_delete BEFORE DELETE ON ab_audit
       BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END""",
)

_POSTGRES_SECURITY_DDL = (
    """CREATE TABLE IF NOT EXISTS ab_api_keys (
        key_hash TEXT PRIMARY KEY,
        agent TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS ab_grants (
        namespace TEXT NOT NULL,
        grantee TEXT NOT NULL,
        permission TEXT NOT NULL,
        granted_by TEXT,
        created_at TEXT NOT NULL,
        PRIMARY KEY (namespace, grantee)
    )""",
    """CREATE TABLE IF NOT EXISTS ab_audit (
        id BIGSERIAL PRIMARY KEY,
        ts TEXT NOT NULL,
        actor TEXT,
        action TEXT NOT NULL,
        namespace TEXT,
        target TEXT,
        details TEXT
    )""",
    "CREATE INDEX IF NOT EXISTS ab_audit_ns_idx ON ab_audit (namespace)",
    "CREATE INDEX IF NOT EXISTS ab_grants_grantee_idx ON ab_grants (grantee)",
    """CREATE OR REPLACE FUNCTION ab_audit_block() RETURNS trigger AS $$
       BEGIN RAISE EXCEPTION 'audit log is append-only'; END;
       $$ LANGUAGE plpgsql""",
    "DROP TRIGGER IF EXISTS ab_audit_append_only ON ab_audit",
    """CREATE TRIGGER ab_audit_append_only BEFORE UPDATE OR DELETE ON ab_audit
       FOR EACH ROW EXECUTE FUNCTION ab_audit_block()""",
)

_PERMISSIONS = ("read", "write")


def _hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


class SecurityManager:
    """API key resolution, namespace access policy and audit logging.

    Works on the same connection as the memory store, either ``sqlite3`` or
    ``psycopg``. An agent owns the namespace equal to its name and any
    namespace prefixed with ``"<agent>/"``. Other namespaces need an explicit
    grant. An ``agent`` of ``None`` means a trusted local operator (CLI or
    library use) and bypasses namespace checks.
    """

    def __init__(self, conn: Any, *, lock: threading.RLock | None = None) -> None:
        self._conn = conn
        self._lock = lock or threading.RLock()
        self._dialect = "sqlite" if isinstance(conn, sqlite3.Connection) else "postgres"
        self.migrate()

    @property
    def dialect(self) -> str:
        return self._dialect

    # -- low level -------------------------------------------------------- #

    def _sql(self, sql: str) -> str:
        return sql if self._dialect == "sqlite" else sql.replace("?", "%s")

    def _commit(self) -> None:
        if self._dialect == "postgres" and getattr(self._conn, "autocommit", False):
            return
        try:
            self._conn.commit()
        except Exception:  # noqa: BLE001 - commit on idle sqlite connection is harmless
            pass

    def _rollback(self) -> None:
        try:
            self._conn.rollback()
        except Exception:  # noqa: BLE001
            pass

    def _execute(self, sql: str, params: Sequence[Any] = (), *, fetch: bool = False) -> Any:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(self._sql(sql), tuple(params))
                result: Any
                if fetch:
                    names = [d[0] for d in (cur.description or [])]
                    rows = cur.fetchall()
                    result = [
                        dict(row) if isinstance(row, dict) else dict(zip(names, tuple(row)))
                        for row in rows
                    ]
                else:
                    result = cur.rowcount
                self._commit()
                return result
            except Exception:
                self._rollback()
                raise
            finally:
                try:
                    cur.close()
                except Exception:  # noqa: BLE001
                    pass

    def migrate(self) -> None:
        ddl = _SQLITE_SECURITY_DDL if self._dialect == "sqlite" else _POSTGRES_SECURITY_DDL
        for statement in ddl:
            self._execute(statement)

    # -- API keys --------------------------------------------------------- #

    def register_api_key(self, api_key: str, agent: str) -> None:
        if not api_key or not agent:
            raise ServiceError("api key and agent are required")
        self._execute(
            "INSERT INTO ab_api_keys (key_hash, agent, created_at) VALUES (?, ?, ?) "
            "ON CONFLICT (key_hash) DO UPDATE SET agent = excluded.agent",
            (_hash_key(api_key), agent, _now().isoformat()),
        )

    def create_api_key(self, agent: str, *, actor: str | None = None) -> str:
        key = "abk_" + secrets.token_urlsafe(32)
        self.register_api_key(key, agent)
        self.audit("api_key.create", actor=actor, namespace=agent, target=agent)
        return key

    def revoke_api_key(self, api_key: str, *, actor: str | None = None) -> bool:
        removed = self._execute("DELETE FROM ab_api_keys WHERE key_hash = ?", (_hash_key(api_key),))
        if removed:
            self.audit("api_key.revoke", actor=actor)
        return bool(removed)

    def resolve_agent(self, api_key: str | None) -> str:
        if not api_key:
            raise AuthenticationError("missing API key")
        rows = self._execute(
            "SELECT agent FROM ab_api_keys WHERE key_hash = ?", (_hash_key(api_key),), fetch=True
        )
        if not rows:
            raise AuthenticationError("invalid API key")
        return str(rows[0]["agent"])

    # -- access policy ---------------------------------------------------- #

    @staticmethod
    def owns(agent: str | None, namespace: str) -> bool:
        if agent is None:
            return True
        return namespace == agent or namespace.startswith(agent + "/")

    def grants_for(self, agent: str) -> list[dict[str, Any]]:
        return self._execute(
            "SELECT namespace, grantee, permission, granted_by, created_at FROM ab_grants "
            "WHERE grantee = ? ORDER BY namespace",
            (agent,),
            fetch=True,
        )

    def grants_on(self, namespace: str) -> list[dict[str, Any]]:
        return self._execute(
            "SELECT namespace, grantee, permission, granted_by, created_at FROM ab_grants "
            "WHERE namespace = ? ORDER BY grantee",
            (namespace,),
            fetch=True,
        )

    def can_read(self, agent: str | None, namespace: str) -> bool:
        if self.owns(agent, namespace):
            return True
        rows = self._execute(
            "SELECT permission FROM ab_grants WHERE namespace = ? AND grantee IN (?, '*')",
            (namespace, agent),
            fetch=True,
        )
        return bool(rows)

    def can_write(self, agent: str | None, namespace: str) -> bool:
        if self.owns(agent, namespace):
            return True
        rows = self._execute(
            "SELECT permission FROM ab_grants WHERE namespace = ? AND grantee IN (?, '*') "
            "AND permission = 'write'",
            (namespace, agent),
            fetch=True,
        )
        return bool(rows)

    def require(self, agent: str | None, namespace: str, *, write: bool = False) -> None:
        allowed = self.can_write(agent, namespace) if write else self.can_read(agent, namespace)
        if not allowed:
            mode = "write" if write else "read"
            raise AccessDeniedError(f"agent {agent!r} may not {mode} namespace {namespace!r}")

    def grant(self, namespace: str, grantee: str, permission: str = "read", *, actor: str | None = None) -> None:
        permission = permission.lower()
        if permission not in _PERMISSIONS:
            raise ServiceError(f"permission must be one of {_PERMISSIONS}")
        if not self.owns(actor, namespace):
            raise AccessDeniedError(f"only the owner may grant access to namespace {namespace!r}")
        self._execute(
            "INSERT INTO ab_grants (namespace, grantee, permission, granted_by, created_at) "
            "VALUES (?, ?, ?, ?, ?) ON CONFLICT (namespace, grantee) DO UPDATE SET "
            "permission = excluded.permission, granted_by = excluded.granted_by, "
            "created_at = excluded.created_at",
            (namespace, grantee, permission, actor, _now().isoformat()),
        )
        self.audit("grant", actor=actor, namespace=namespace, target=grantee, details={"permission": permission})

    def revoke(self, namespace: str, grantee: str, *, actor: str | None = None) -> bool:
        if not self.owns(actor, namespace):
            raise AccessDeniedError(f"only the owner may revoke access to namespace {namespace!r}")
        removed = self._execute(
            "DELETE FROM ab_grants WHERE namespace = ? AND grantee = ?", (namespace, grantee)
        )
        self.audit("revoke", actor=actor, namespace=namespace, target=grantee)
        return bool(removed)

    def drop_namespace_grants(self, namespace: str) -> int:
        return int(self._execute("DELETE FROM ab_grants WHERE namespace = ?", (namespace,)) or 0)

    # -- audit ------------------------------------------------------------ #

    def audit(
        self,
        action: str,
        *,
        actor: str | None = None,
        namespace: str | None = None,
        target: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        payload = json.dumps(_jsonable(details), sort_keys=True) if details else None
        self._execute(
            "INSERT INTO ab_audit (ts, actor, action, namespace, target, details) VALUES (?, ?, ?, ?, ?, ?)",
            (_now().isoformat(), actor, action, namespace, target, payload),
        )

    def audit_log(self, namespace: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        sql = "SELECT id, ts, actor, action, namespace, target, details FROM ab_audit"
        params: list[Any] = []
        if namespace is not None:
            sql += " WHERE namespace = ?"
            params.append(namespace)
        sql += " ORDER BY id"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))
        rows = self._execute(sql, params, fetch=True)
        for row in rows:
            if row.get("details"):
                try:
                    row["details"] = json.loads(row["details"])
                except (TypeError, json.JSONDecodeError):
                    pass
        return rows


# --------------------------------------------------------------------------- #
# Result objects
# --------------------------------------------------------------------------- #


@dataclass
class ContextResult:
    """Output of a context build: the prompt block plus its retrieval trace."""

    text: str
    trace: RetrievalTrace
    turn_id: str
    memory_ids: list[str]
    tokens_used: int
    token_budget: int

    def to_dict(self, include_trace: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "turn_id": self.turn_id,
            "context": self.text,
            "memory_ids": list(self.memory_ids),
            "tokens_used": self.tokens_used,
            "token_budget": self.token_budget,
        }
        if include_trace:
            data["trace"] = _trace_to_dict(self.trace)
        return data


@dataclass
class ConsolidationReport:
    namespace: str
    examined: int = 0
    kept: int = 0
    faded: int = 0
    archived: int = 0
    deleted: int = 0
    dry_run: bool = False
    threshold: float = 0.0
    action: str = "keep"
    details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _trace_to_dict(trace: RetrievalTrace) -> dict[str, Any]:
    to_dict = getattr(trace, "to_dict", None)
    if callable(to_dict):
        try:
            return _jsonable(to_dict())
        except Exception:  # noqa: BLE001 - fall back to a local rendering
            pass
    return {
        "query": trace.query,
        "namespaces": list(trace.namespaces),
        "token_budget": trace.token_budget,
        "tokens_used": trace.tokens_used,
        "candidates": [_scored_to_dict(c) for c in trace.candidates],
    }


@dataclass
class _Candidate:
    item: MemoryItem
    similarity: float
    recency: float
    importance: float
    score: float
    included: bool = False
    reason: str = ""

    def to_scored(self) -> ScoredMemory:
        return ScoredMemory(
            item=self.item,
            similarity=float(self.similarity),
            recency=float(self.recency),
            importance=float(self.importance),
            score=float(self.score),
            included=bool(self.included),
            reason=self.reason,
        )


# --------------------------------------------------------------------------- #
# Heuristics used by the writer path
# --------------------------------------------------------------------------- #

_PROCEDURAL_HINTS = re.compile(
    r"^\s*(how to|to \w+ you|step \d|first,|always|never|whenever|when .* then|use |run |make sure)",
    re.IGNORECASE,
)
_PROCEDURAL_WORDS = re.compile(r"\b(steps?|procedure|workflow|instructions?|recipe)\b", re.IGNORECASE)
_SEMANTIC_HINTS = re.compile(
    r"\b(i am|i'm|my \w+ is|i prefer|i like|i dislike|i hate|i love|is a|are|means|"
    r"defined as|lives in|works at|favourite|favorite)\b",
    re.IGNORECASE,
)
_IMPORTANT_WORDS = re.compile(
    r"\b(important|remember|always|never|must|critical|deadline|allergic|password|"
    r"prefer|preference|don't forget|do not forget)\b",
    re.IGNORECASE,
)


def _guess_kind(text: str) -> MemoryKind:
    if _PROCEDURAL_HINTS.search(text) or _PROCEDURAL_WORDS.search(text):
        return MemoryKind.PROCEDURAL
    if _SEMANTIC_HINTS.search(text):
        return MemoryKind.SEMANTIC
    return MemoryKind.EPISODIC


def _estimate_importance(text: str, role: str, kind: MemoryKind) -> float:
    score = 0.3
    score += 0.15 * min(2, len(_IMPORTANT_WORDS.findall(text)))
    if kind == MemoryKind.SEMANTIC:
        score += 0.1
    elif kind == MemoryKind.PROCEDURAL:
        score += 0.15
    if role.lower() == "user":
        score += 0.05
    words = len(text.split())
    if words < 4:
        score -= 0.1
    elif words > 40:
        score += 0.05
    if "!" in text:
        score += 0.05
    return round(_clamp(score), 4)


# --------------------------------------------------------------------------- #
# MemoryService
# --------------------------------------------------------------------------- #


class MemoryService:
    """Facade that orchestrates every memory use case."""

    _KIND_ORDER = (MemoryKind.SEMANTIC, MemoryKind.PROCEDURAL, MemoryKind.EPISODIC)
    _KIND_HEADERS = {
        MemoryKind.SEMANTIC: "Known facts:",
        MemoryKind.PROCEDURAL: "Procedures:",
        MemoryKind.EPISODIC: "Past events:",
    }

    def __init__(
        self,
        store: MemoryStore,
        embedder: Embedder,
        llm: LLMAdapter | None = None,
        *,
        config: ServiceConfig | None = None,
        security: SecurityManager | None = None,
        redactor: Callable[[str], str] | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.config = config or ServiceConfig()
        self._lock = threading.RLock()
        if security is None:
            conn = getattr(store, "conn", None)
            if conn is None:
                conn = sqlite3.connect(":memory:", check_same_thread=False)
            security = SecurityManager(conn, lock=self._lock)
        self.security = security
        self._redactor = redactor or _load_redactor()
        self._turns: OrderedDict[str, list[str]] = OrderedDict()
        for key, agent in self.config.api_keys.items():
            self.security.register_api_key(key, agent)

    # -- construction ----------------------------------------------------- #

    @classmethod
    def from_settings(cls, settings: Any = None, **overrides: Any) -> MemoryService:
        return create_service(settings, **overrides)

    from_config = from_settings

    def close(self) -> None:
        close = getattr(self.store, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> MemoryService:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- properties ------------------------------------------------------- #

    @property
    def embedder_id(self) -> str:
        return str(getattr(self.embedder, "id", type(self.embedder).__name__))

    @property
    def backend(self) -> str:
        return self.config.backend

    # -- auth & namespaces ------------------------------------------------ #

    def authenticate(self, api_key: str | None) -> str:
        """Resolve an API key to its agent, or raise :class:`AuthenticationError`."""
        return self.security.resolve_agent(api_key)

    resolve_api_key = authenticate

    def create_api_key(self, agent: str) -> str:
        return self.security.create_api_key(agent, actor=None)

    def _namespace(self, namespace: str | None, agent: str | None) -> str:
        ns = (namespace or "").strip() or agent or self.config.default_namespace
        if not ns:
            raise ServiceError("namespace is required")
        return ns

    def readable_namespaces(self, agent: str | None) -> list[str]:
        if agent is None:
            return []
        names = [agent] + [g["namespace"] for g in self.security.grants_for(agent)]
        return list(dict.fromkeys(names))

    def _read_namespaces(
        self, namespace: str | None, agent: str | None, shared: Iterable[str] | None
    ) -> list[str]:
        names = [self._namespace(namespace, agent)]
        for ns in shared or []:
            ns = ns.strip()
            if ns:
                names.append(ns)
        names = list(dict.fromkeys(names))
        for ns in names:
            self.security.require(agent, ns, write=False)
        return names

    def grant(self, namespace: str, grantee: str, permission: str = "read", *, agent: str | None = None) -> dict[str, Any]:
        with self._lock:
            self.security.grant(namespace, grantee, permission, actor=agent)
        return {"namespace": namespace, "grantee": grantee, "permission": permission.lower()}

    def revoke(self, namespace: str, grantee: str, *, agent: str | None = None) -> bool:
        with self._lock:
            return self.security.revoke(namespace, grantee, actor=agent)

    # -- embedding & redaction ------------------------------------------- #

    def redact(self, text: str) -> str:
        return self._redactor(text) if self.config.redaction_enabled else text

    def _embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.asarray(self.embedder.embed(texts), dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        return matrix

    # -- FR1: ingest ------------------------------------------------------ #

    def ingest(
        self,
        content: str,
        role: str = "user",
        namespace: str | None = None,
        *,
        agent: str | None = None,
        kind: str | MemoryKind | None = None,
        tags: Sequence[str] | None = None,
        importance: float | None = None,
        source_ref: str | None = None,
        metadata: dict[str, Any] | None = None,
        extract: bool = False,
        now: datetime | None = None,
    ) -> list[MemoryItem]:
        """Turn an interaction into one or more stored memory items."""
        if content is None or not str(content).strip():
            raise ServiceError("content must not be empty")
        ns = self._namespace(namespace, agent)
        self.security.require(agent, ns, write=True)
        now = _aware(now)
        metadata = dict(metadata or {})
        role = (role or "user").strip().lower()

        clean = self.redact(str(content).strip())
        base_tags = [t.strip() for t in (tags or []) if t and t.strip()]
        meta_tags = metadata.pop("tags", None)
        if isinstance(meta_tags, str):
            base_tags.extend(t.strip() for t in meta_tags.split(",") if t.strip())
        elif isinstance(meta_tags, (list, tuple)):
            base_tags.extend(str(t).strip() for t in meta_tags if str(t).strip())
        if role and f"role:{role}" not in base_tags:
            base_tags.append(f"role:{role}")
        base_tags = list(dict.fromkeys(base_tags))

        if source_ref is None:
            for key in ("source_ref", "source", "message_id", "turn_id", "conversation_id"):
                if metadata.get(key):
                    source_ref = str(metadata[key])
                    break
        if source_ref is not None:
            source_ref = self.redact(source_ref)

        forced_kind = _parse_kind(kind) if kind else None
        drafts: list[dict[str, Any]] = []
        if extract and self.llm is not None:
            drafts = self._llm_extract(clean)
        if not drafts:
            drafts = [{"content": clean}]

        items: list[MemoryItem] = []
        texts: list[str] = []
        for draft in drafts:
            text = self.redact(str(draft.get("content", "")).strip())
            if not text:
                continue
            item_kind = forced_kind or (
                _safe_kind(draft.get("kind")) if draft.get("kind") else None
            ) or _guess_kind(text)
            if importance is not None:
                imp = _clamp(float(importance))
            elif draft.get("importance") is not None:
                imp = _clamp(_as_float(draft.get("importance"), 0.5))
            else:
                imp = _estimate_importance(text, role, item_kind)
            extra_tags = [str(t).strip() for t in draft.get("tags") or [] if str(t).strip()]
            item = MemoryItem(
                id=uuid.uuid4().hex,
                namespace=ns,
                kind=item_kind,
                content=text,
                tags=list(dict.fromkeys(base_tags + extra_tags)),
                importance=imp,
                strength=1.0,
                created_at=now,
                last_accessed_at=now,
                access_count=0,
                source_ref=source_ref,
                embedding=None,
                embedder_id=self.embedder_id,
                archived=False,
            )
            items.append(item)
            texts.append(text)

        if not items:
            raise ServiceError("nothing to store after redaction and extraction")

        vectors = self._embed(texts)
        with self._lock:
            for item, vector in zip(items, vectors):
                item.embedding = [float(x) for x in vector]
                self.store.add(item)
                self.security.audit(
                    "write",
                    actor=agent,
                    namespace=ns,
                    target=item.id,
                    details={"kind": item.kind.value, "importance": item.importance, "role": role},
                )
        return items

    def _llm_extract(self, text: str) -> list[dict[str, Any]]:
        assert self.llm is not None
        prompt = (
            "Extract durable memories from the message below. Respond with only a JSON array. "
            'Each element must be an object with keys "content" (string), "kind" '
            '("episodic", "semantic" or "procedural"), "importance" (0..1) and "tags" '
            "(list of strings).\n\nMessage:\n" + text
        )
        try:
            raw = self.llm.complete(prompt)
        except Exception:  # noqa: BLE001 - extraction is optional; fall back to raw message
            return []
        if not isinstance(raw, str):
            return []
        start, end = raw.find("["), raw.rfind("]")
        if start < 0 or end <= start:
            return []
        try:
            data = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return []
        drafts: list[dict[str, Any]] = []
        if isinstance(data, list):
            for entry in data:
                if isinstance(entry, dict) and isinstance(entry.get("content"), str) and entry["content"].strip():
                    tags = entry.get("tags")
                    drafts.append(
                        {
                            "content": entry["content"],
                            "kind": entry.get("kind"),
                            "importance": entry.get("importance"),
                            "tags": tags if isinstance(tags, list) else [],
                        }
                    )
        return drafts

    # -- FR3: retrieval --------------------------------------------------- #

    def _recency(self, item: MemoryItem, now: datetime) -> float:
        last = _aware(item.last_accessed_at or item.created_at)
        age_hours = max(0.0, (now - last).total_seconds() / 3600.0)
        return float(0.5 ** (age_hours / self.config.recency_half_life_hours))

    def _score(self, item: MemoryItem, similarity: float, now: datetime) -> _Candidate:
        recency = self._recency(item, now)
        importance = _clamp(float(item.importance))
        cfg = self.config
        score = (
            cfg.weight_similarity * max(0.0, similarity)
            + cfg.weight_recency * recency
            + cfg.weight_importance * importance
        )
        return _Candidate(item, float(similarity), recency, importance, float(score))

    @staticmethod
    def _cosine(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.float32)
        qn = float(np.linalg.norm(query)) or 1.0
        norms = np.linalg.norm(matrix, axis=1)
        norms[norms == 0] = 1.0
        return (matrix @ query) / (norms * qn)

    def _hybrid_scores(self, sims: np.ndarray, batch: VectorBatch, now: datetime) -> np.ndarray:
        """Vectorised form of :meth:`_score` over a whole :class:`VectorBatch`."""
        cfg = self.config
        age_hours = np.maximum(0.0, now.timestamp() - batch.last_accessed) / 3600.0
        recency = np.power(0.5, age_hours / cfg.recency_half_life_hours)
        importance = np.clip(batch.importance, 0.0, 1.0)
        return (
            cfg.weight_similarity * np.maximum(0.0, sims.astype(np.float64))
            + cfg.weight_recency * recency
            + cfg.weight_importance * importance
        )

    def _fetch_items(self, ids: list[str]) -> dict[str, MemoryItem]:
        """Load items by id, in one query when the store supports ``get_many``."""
        get_many = getattr(self.store, "get_many", None)
        if callable(get_many):
            return {item.id: item for item in get_many(ids)}
        found: dict[str, MemoryItem] = {}
        for memory_id in ids:
            item = self.store.get(memory_id)
            if item is not None:
                found[memory_id] = item
        return found

    def _rank(
        self,
        text: str,
        namespaces: list[str],
        k: int,
        kinds: Sequence[str | MemoryKind] | None,
        tags: Sequence[str] | None,
        now: datetime,
    ) -> list[_Candidate]:
        query_vec = self._embed([self.redact(text)])[0]
        kind_set = {_parse_kind(x) for x in kinds} if kinds else None
        tag_set = {t.strip().lower() for t in tags if t and t.strip()} if tags else None
        candidates: list[_Candidate] = []
        skipped: list[_Candidate] = []

        # Fast path: score the namespace's vectors, letting the store apply the
        # kind and tag filters in the database. Full items are loaded only for
        # the best candidates. Stores that cannot filter fall back to a scan.
        use_vector_index = True
        ids: list[str] = []
        matrix: np.ndarray | None = None
        batch: VectorBatch | None = None
        filters: dict[str, Any] = {}
        if kind_set:
            filters["kinds"] = sorted(kind.value for kind in kind_set)
        if tag_set:
            filters["tags"] = sorted(tag_set)
        vector_batch = getattr(self.store, "vector_batch", None)
        try:
            if callable(vector_batch):
                batch = vector_batch(namespaces, embedder_id=self.embedder_id, **filters)
                ids, matrix = batch.ids, batch.matrix
            else:
                ids, matrix = self.store.vectors(namespaces, embedder_id=self.embedder_id, **filters)  # type: ignore[call-arg]
        except TypeError:
            batch = None
            if filters:
                use_vector_index = False
            else:
                ids, matrix = self.store.vectors(namespaces)
        if use_vector_index:
            matrix = np.asarray(matrix, dtype=np.float32) if matrix is not None else None
            if matrix is not None and matrix.size and (
                matrix.ndim != 2 or matrix.shape[1] != query_vec.shape[0]
            ):
                use_vector_index = False

        if use_vector_index:
            if not ids or matrix is None or not matrix.size:
                return []
            sims = self._cosine(matrix, query_vec)
            if batch is not None and len(batch.importance) == len(ids):
                # Exact hybrid score for every memory, with array maths; the
                # pool is then the true top by score, not just by similarity.
                ranking = self._hybrid_scores(sims, batch, now)
            else:
                ranking = sims  # store gave vectors only: pool by similarity
            pool = min(len(ids), max(k * self.config.candidate_pool_factor, self.config.min_candidate_pool))
            if pool < len(ids):
                top = np.argpartition(-ranking, pool - 1)[:pool]
            else:
                top = np.arange(len(ids))
            fetched = self._fetch_items([ids[int(idx)] for idx in top])
            for idx in top:
                item = fetched.get(ids[int(idx)])
                if item is None or item.archived:
                    continue
                # Re-check the filters on the loaded item, so the result is the
                # same whichever store applied them.
                if kind_set is not None and item.kind not in kind_set:
                    continue
                if tag_set is not None and not tag_set.issubset({t.lower() for t in (item.tags or [])}):
                    continue
                candidates.append(self._score(item, float(sims[int(idx)]), now))
        else:
            items: list[MemoryItem] = []
            for ns in namespaces:
                items.extend(self.store.list(ns, False))
            matching = [
                it
                for it in items
                if not it.archived
                and (kind_set is None or it.kind in kind_set)
                and (tag_set is None or tag_set.issubset({t.lower() for t in (it.tags or [])}))
            ]
            usable = [
                it
                for it in matching
                if it.embedding is not None
                and it.embedder_id == self.embedder_id
                and len(it.embedding) == query_vec.shape[0]
            ]
            usable_ids = {it.id for it in usable}
            if usable:
                sims = self._cosine(np.asarray([it.embedding for it in usable], dtype=np.float32), query_vec)
                candidates = [self._score(it, float(s), now) for it, s in zip(usable, sims)]
            for it in matching:
                if it.id not in usable_ids:
                    cand = self._score(it, 0.0, now)
                    cand.reason = f"excluded: embedded with {it.embedder_id!r}, current embedder is {self.embedder_id!r}"
                    skipped.append(cand)

        candidates.sort(key=lambda c: (c.score, c.similarity), reverse=True)
        rank = 0
        for cand in candidates:
            if self.config.min_similarity > 0 and cand.similarity < self.config.min_similarity:
                cand.included = False
                cand.reason = (
                    f"excluded: similarity {cand.similarity:.3f} below threshold {self.config.min_similarity:.3f}"
                )
                continue
            rank += 1
            if rank <= k:
                cand.included = True
                cand.reason = f"included: rank {rank} of top-{k} (score {cand.score:.3f})"
            else:
                cand.included = False
                cand.reason = f"excluded: rank {rank} outside top-{k} (score {cand.score:.3f})"
        return candidates + skipped

    def query(
        self,
        text: str,
        namespace: str | None = None,
        *,
        agent: str | None = None,
        shared: Sequence[str] | None = None,
        k: int | None = None,
        kinds: Sequence[str | MemoryKind] | None = None,
        tags: Sequence[str] | None = None,
        now: datetime | None = None,
    ) -> list[ScoredMemory]:
        """Return the top-k memories for *text* using the hybrid score."""
        if not text or not text.strip():
            raise ServiceError("query text must not be empty")
        k = max(1, int(k or self.config.top_k))
        namespaces = self._read_namespaces(namespace, agent, shared)
        with self._lock:
            ranked = self._rank(text, namespaces, k, kinds, tags, _aware(now))
        return [c.to_scored() for c in ranked if c.included]

    search = query

    # -- FR4 / FR8: context building -------------------------------------- #

    def _format_line(self, item: MemoryItem, multi_ns: bool) -> str:
        prefix = ""
        if item.kind == MemoryKind.EPISODIC:
            prefix = f"[{_aware(item.created_at).date().isoformat()}] "
        suffix = f" ({item.namespace})" if multi_ns else ""
        return f"- {prefix}{item.content}{suffix}"

    def build_context(
        self,
        text: str,
        namespace: str | None = None,
        *,
        agent: str | None = None,
        shared: Sequence[str] | None = None,
        budget: int | None = None,
        k: int | None = None,
        kinds: Sequence[str | MemoryKind] | None = None,
        tags: Sequence[str] | None = None,
        touch: bool = True,
        now: datetime | None = None,
    ) -> ContextResult:
        """Build a token-budgeted context block and its retrieval trace."""
        if not text or not text.strip():
            raise ServiceError("query text must not be empty")
        budget = max(1, int(budget or self.config.token_budget))
        k = max(1, int(k or self.config.context_top_k))
        now = _aware(now)
        namespaces = self._read_namespaces(namespace, agent, shared)
        multi_ns = len(namespaces) > 1

        with self._lock:
            ranked = self._rank(text, namespaces, k, kinds, tags, now)

            title = "Relevant memories:"
            tokens_used = estimate_tokens(title)
            sections: dict[MemoryKind, list[_Candidate]] = {}
            selected: list[_Candidate] = []
            for cand in ranked:
                if not cand.included:
                    continue
                line = self._format_line(cand.item, multi_ns)
                cost = estimate_tokens(line)
                if cand.item.kind not in sections:
                    cost += estimate_tokens(self._KIND_HEADERS.get(cand.item.kind, "Memories:"))
                if tokens_used + cost <= budget:
                    tokens_used += cost
                    sections.setdefault(cand.item.kind, []).append(cand)
                    selected.append(cand)
                    cand.reason = f"{cand.reason}; packed using {cost} tokens"
                else:
                    cand.included = False
                    cand.reason = (
                        f"excluded: token budget exceeded (needs {cost}, {max(0, budget - tokens_used)} remaining)"
                    )

            lines: list[str] = []
            if selected:
                lines.append(title)
                for kind in self._KIND_ORDER:
                    group = sections.get(kind)
                    if not group:
                        continue
                    if kind == MemoryKind.EPISODIC:
                        group = sorted(group, key=lambda c: _aware(c.item.created_at))
                    lines.append(self._KIND_HEADERS[kind])
                    lines.extend(self._format_line(c.item, multi_ns) for c in group)
                for kind, group in sections.items():
                    if kind not in self._KIND_ORDER:
                        lines.append("Memories:")
                        lines.extend(self._format_line(c.item, multi_ns) for c in group)
            else:
                tokens_used = 0
            block = "\n".join(lines)

            if touch:
                for cand in selected:
                    cand.item.touch(now)
                    self.store.update(cand.item)

            turn_id = uuid.uuid4().hex
            self._turns[turn_id] = [c.item.id for c in selected]
            while len(self._turns) > self.config.turn_cache_size:
                self._turns.popitem(last=False)

        trace = RetrievalTrace(
            query=text,
            namespaces=namespaces,
            candidates=[c.to_scored() for c in ranked],
            token_budget=budget,
            tokens_used=tokens_used,
        )
        return ContextResult(
            text=block,
            trace=trace,
            turn_id=turn_id,
            memory_ids=[c.item.id for c in selected],
            tokens_used=tokens_used,
            token_budget=budget,
        )

    context = build_context

    # -- FR6: feedback ---------------------------------------------------- #

    def feedback(
        self,
        memory_ids: Sequence[str] | str | None = None,
        positive: bool | str | float = True,
        *,
        turn_id: str | None = None,
        agent: str | None = None,
        weight: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Reinforce or weaken memories that were used in a turn."""
        ids: list[str] = []
        if isinstance(memory_ids, str):
            ids = [memory_ids]
        elif memory_ids:
            ids = list(memory_ids)
        if turn_id:
            with self._lock:
                turn = self._turns.get(turn_id)
            if turn is None and not ids:
                raise NotFoundError(f"unknown turn {turn_id!r}")
            ids.extend(turn or [])
        ids = list(dict.fromkeys(ids))
        if not ids:
            raise ServiceError("feedback needs memory ids or a turn id")

        sign = _feedback_sign(positive)
        step = abs(self.config.feedback_step * float(weight))
        results: list[dict[str, Any]] = []
        with self._lock:
            for mid in ids:
                item = self.store.get(mid)
                if item is None:
                    raise NotFoundError(f"memory {mid!r} not found")
                self.security.require(agent, item.namespace, write=True)
                old = float(item.importance)
                # Bounded update: gains shrink near 1, losses shrink near 0.
                delta = sign * step * ((1.0 - old) if sign > 0 else old)
                item.reinforce(delta)
                item.importance = _clamp(float(item.importance))
                if item.strength is not None and item.strength < 0:
                    item.strength = 0.0
                self.store.update(item)
                self.security.audit(
                    "feedback",
                    actor=agent,
                    namespace=item.namespace,
                    target=item.id,
                    details={"delta": round(delta, 6), "positive": sign > 0},
                )
                results.append(
                    {
                        "id": item.id,
                        "old_importance": round(old, 6),
                        "new_importance": round(float(item.importance), 6),
                        "strength": round(float(item.strength), 6),
                    }
                )
        return results

    # -- forget / delete -------------------------------------------------- #

    def forget(
        self,
        memory_ids: Sequence[str] | str,
        *,
        agent: str | None = None,
        hard: bool = True,
    ) -> dict[str, Any]:
        """Delete (or archive when ``hard`` is false) specific memories."""
        ids = [memory_ids] if isinstance(memory_ids, str) else list(memory_ids)
        if not ids:
            raise ServiceError("no memory ids given")
        done: list[str] = []
        missing: list[str] = []
        with self._lock:
            for mid in ids:
                item = self.store.get(mid)
                if item is None:
                    missing.append(mid)
                    continue
                self.security.require(agent, item.namespace, write=True)
                if hard:
                    self.store.delete(mid)
                    self.security.audit("delete", actor=agent, namespace=item.namespace, target=mid)
                else:
                    item.archived = True
                    self.store.update(item)
                    self.security.audit("archive", actor=agent, namespace=item.namespace, target=mid)
                done.append(mid)
        return {"forgotten": done, "missing": missing, "hard": hard}

    delete = forget

    def get(self, memory_id: str, *, agent: str | None = None) -> MemoryItem:
        item = self.store.get(memory_id)
        if item is None:
            raise NotFoundError(f"memory {memory_id!r} not found")
        self.security.require(agent, item.namespace, write=False)
        return item

    def list(
        self, namespace: str | None = None, *, agent: str | None = None, include_archived: bool = False
    ) -> list[MemoryItem]:
        ns = self._namespace(namespace, agent)
        self.security.require(agent, ns, write=False)
        return self.store.list(ns, include_archived)

    # -- FR5: forgetting policy / consolidation --------------------------- #

    def effective_strength(self, item: MemoryItem, now: datetime | None = None) -> float:
        now = _aware(now)
        last = _aware(item.last_accessed_at or item.created_at)
        age_days = max(0.0, (now - last).total_seconds() / 86400.0)
        half_life = (
            self.config.decay_half_life_days
            * (1.0 + _clamp(float(item.importance)))
            * (1.0 + 0.5 * math.log1p(max(0, int(item.access_count or 0))))
        )
        return float(item.strength) * float(0.5 ** (age_days / half_life))

    def consolidate(
        self,
        namespace: str | None = None,
        *,
        agent: str | None = None,
        now: datetime | None = None,
        dry_run: bool = False,
        threshold: float | None = None,
        action: str | None = None,
    ) -> ConsolidationReport:
        """Apply the decay policy to a namespace.

        Items whose effective strength is below the threshold are reported as
        faded. With the default action ``"keep"`` they stay exactly as they are,
        so knowledge is never lost; ``"archive"`` or ``"delete"`` must be asked
        for explicitly (in the call or through ``forget_action``).
        """
        ns = self._namespace(namespace, agent)
        self.security.require(agent, ns, write=True)
        now = _aware(now)
        threshold = self.config.forget_threshold if threshold is None else float(threshold)
        action = (action or self.config.forget_action).lower()
        if action in {"none", "off"}:
            action = "keep"
        if action not in {"keep", "archive", "delete"}:
            raise ServiceError("action must be 'keep', 'archive' or 'delete'")

        report = ConsolidationReport(namespace=ns, dry_run=dry_run, threshold=threshold, action=action)
        with self._lock:
            for item in self.store.list(ns, False):
                report.examined += 1
                strength = self.effective_strength(item, now)
                if strength >= threshold:
                    report.kept += 1
                    continue
                report.faded += 1
                report.details.append({"id": item.id, "effective_strength": round(strength, 6), "action": action})
                if action == "keep":
                    continue
                if action == "delete":
                    report.deleted += 1
                    if not dry_run:
                        self.store.delete(item.id)
                        self.security.audit(
                            "delete", actor=agent, namespace=ns, target=item.id,
                            details={"reason": "decay", "strength": round(strength, 6)},
                        )
                else:
                    report.archived += 1
                    if not dry_run:
                        item.archived = True
                        self.store.update(item)
                        self.security.audit(
                            "archive", actor=agent, namespace=ns, target=item.id,
                            details={"reason": "decay", "strength": round(strength, 6)},
                        )
            if not dry_run:
                self.security.audit(
                    "consolidate", actor=agent, namespace=ns,
                    details={
                        "examined": report.examined, "faded": report.faded,
                        "archived": report.archived, "deleted": report.deleted,
                    },
                )
        return report

    # -- SEC3: export & hard deletion ------------------------------------- #

    def export_namespace(
        self,
        namespace: str | None = None,
        *,
        agent: str | None = None,
        include_archived: bool = True,
        include_embeddings: bool = False,
        include_audit: bool = True,
    ) -> dict[str, Any]:
        ns = self._namespace(namespace, agent)
        self.security.require(agent, ns, write=False)
        with self._lock:
            items = self.store.list(ns, include_archived)
            data: dict[str, Any] = {
                "namespace": ns,
                "exported_at": _now().isoformat(),
                "embedder_id": self.embedder_id,
                "backend": self.config.backend,
                "count": len(items),
                "items": [_item_to_dict(it, include_embedding=include_embeddings) for it in items],
                "grants": _jsonable(self.security.grants_on(ns)),
            }
            if include_audit:
                data["audit"] = _jsonable(self.security.audit_log(ns))
            self.security.audit("export", actor=agent, namespace=ns, details={"count": len(items)})
        return data

    export = export_namespace

    def delete_namespace(self, namespace: str, *, agent: str | None = None) -> dict[str, Any]:
        """Hard-delete every memory and grant in a namespace (owner only)."""
        if not namespace:
            raise ServiceError("namespace is required")
        if not self.security.owns(agent, namespace):
            raise AccessDeniedError(f"only the owner may delete namespace {namespace!r}")
        with self._lock:
            removed = int(self.store.delete_namespace(namespace) or 0)
            grants = self.security.drop_namespace_grants(namespace)
            self.security.audit(
                "delete_namespace", actor=agent, namespace=namespace,
                details={"items": removed, "grants": grants},
            )
        return {"namespace": namespace, "deleted": removed, "grants_removed": grants}

    # -- misc ------------------------------------------------------------- #

    def audit_log(
        self, namespace: str | None = None, *, agent: str | None = None, limit: int | None = None
    ) -> list[dict[str, Any]]:
        if namespace is not None:
            self.security.require(agent, namespace, write=False)
        elif agent is not None:
            raise AccessDeniedError("agents must request the audit log for a specific namespace")
        return self.security.audit_log(namespace, limit)

    def stats(self, namespace: str | None = None, *, agent: str | None = None) -> dict[str, Any]:
        ns = self._namespace(namespace, agent)
        self.security.require(agent, ns, write=False)
        counter = getattr(self.store, "count", None)
        if callable(counter):
            active, total = int(counter(ns, False)), int(counter(ns, True))
        else:
            active, total = len(self.store.list(ns, False)), len(self.store.list(ns, True))
        return {
            "namespace": ns,
            "active": active,
            "archived": total - active,
            "total": total,
            "backend": self.config.backend,
            "embedder_id": self.embedder_id,
        }

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": self.config.backend,
            "embedder_id": self.embedder_id,
            "llm": type(self.llm).__name__ if self.llm is not None else None,
            "redaction": self.config.redaction_enabled,
        }

    @staticmethod
    def trace_to_dict(trace: RetrievalTrace) -> dict[str, Any]:
        return _trace_to_dict(trace)

    @staticmethod
    def item_to_dict(item: MemoryItem, include_embedding: bool = False) -> dict[str, Any]:
        return _item_to_dict(item, include_embedding=include_embedding)


def _safe_kind(value: Any) -> MemoryKind | None:
    try:
        return _parse_kind(value)
    except ServiceError:
        return None


def _feedback_sign(value: bool | str | float) -> int:
    if isinstance(value, bool):
        return 1 if value else -1
    if isinstance(value, (int, float)):
        return 1 if value >= 0 else -1
    text = str(value).strip().lower()
    if text in {"positive", "pos", "+", "up", "good", "helpful", "true", "yes", "1"}:
        return 1
    if text in {"negative", "neg", "-", "down", "bad", "unhelpful", "false", "no", "0", "-1"}:
        return -1
    raise ServiceError(f"unrecognised feedback signal {value!r}")


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #


def _load_settings() -> Any:
    try:
        from . import config as _config  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - fall back to the environment only
        return None
    for name in ("get_settings", "load_settings"):
        func = getattr(_config, name, None)
        if callable(func):
            try:
                return func()
            except Exception:  # noqa: BLE001
                break
    cls = getattr(_config, "Settings", None)
    if cls is not None:
        try:
            return cls()
        except Exception:  # noqa: BLE001
            return None
    return None


def _make_store(config: ServiceConfig) -> Any:
    if config.backend == "postgres":
        from .adapters.postgres_store import PostgresMemoryStore

        assert config.postgres_url is not None
        return PostgresMemoryStore(config.postgres_url)
    from .adapters.sqlite_store import SQLiteMemoryStore

    path = config.sqlite_path
    if path != ":memory:":
        directory = os.path.dirname(os.path.abspath(path))
        if directory:
            os.makedirs(directory, exist_ok=True)
    return SQLiteMemoryStore(path)


def _make_embedder(config: ServiceConfig) -> Any:
    from .adapters.hashing_embedder import HashingEmbedder

    try:
        return HashingEmbedder(dim=config.embedding_dim)
    except TypeError:
        try:
            return HashingEmbedder(config.embedding_dim)
        except TypeError:
            return HashingEmbedder()


def _make_llm(config: ServiceConfig) -> Any:
    from .adapters import llm as _llm

    if config.llm_base_url:
        for name in ("OpenAICompatibleLLM", "OpenAICompatLLM", "OpenAILLM", "HTTPLLM", "HttpLLM"):
            cls = getattr(_llm, name, None)
            if cls is None:
                continue
            try:
                return cls(base_url=config.llm_base_url, model=config.llm_model, api_key=config.llm_api_key)
            except TypeError:
                try:
                    return cls(config.llm_base_url, config.llm_model, config.llm_api_key)
                except Exception:  # noqa: BLE001
                    break
    echo = getattr(_llm, "EchoLLM", None)
    return echo() if echo is not None else None


def create_service(
    settings: Any = None,
    *,
    store: Any = None,
    embedder: Any = None,
    llm: Any = None,
    config: ServiceConfig | None = None,
) -> MemoryService:
    """Build a fully wired :class:`MemoryService`.

    The backend is chosen from configuration: a PostgreSQL URL selects
    :class:`PostgresMemoryStore`, otherwise the SQLite path is used.
    Explicit ``store``, ``embedder`` or ``llm`` arguments override the defaults.
    """
    if config is None:
        if settings is None:
            settings = _load_settings()
        config = ServiceConfig.from_settings(settings)
    store = store if store is not None else _make_store(config)
    embedder = embedder if embedder is not None else _make_embedder(config)
    if llm is None:
        try:
            llm = _make_llm(config)
        except Exception:  # noqa: BLE001 - LLM is optional; the core works offline
            llm = None
    return MemoryService(store, embedder, llm, config=config)


build_service = create_service
get_service = create_service
