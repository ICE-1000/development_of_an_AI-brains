"""Security primitives for AI brains: API keys, namespace access policy, audit log.

Everything in this module works on either a ``sqlite3.Connection`` or a
``psycopg.Connection``. You can also pass any object that exposes such a
connection as ``.conn``, for example ``SQLiteMemoryStore`` or
``PostgresMemoryStore``. In that case access grants and the audit log live in
the same database as the memory items (FR10, SEC2, SEC3).

SQL is written once with ``?`` placeholders. Before a statement runs on
PostgreSQL, the placeholders are converted to the ``%s`` paramstyle.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

__all__ = [
    "AccessDenied",
    "AccessDeniedError",
    "AccessGrant",
    "AccessPolicy",
    "AuditAction",
    "AuditEvent",
    "AuditLog",
    "AuthenticationError",
    "Permission",
    "SecurityError",
    "ensure_security_schema",
    "generate_api_key",
    "hash_api_key",
]

PUBLIC_GRANTEE = "*"
API_KEY_PREFIX = "aib_"
_IDENT_RE = re.compile(r"^[A-Za-z0-9_.:@\-]{1,128}$")


# --------------------------------------------------------------------------- #
# Errors and value objects
# --------------------------------------------------------------------------- #


class SecurityError(Exception):
    """Base class for security failures."""


class AuthenticationError(SecurityError):
    """Raised when an API key is missing, unknown or revoked."""


class AccessDenied(SecurityError, PermissionError):
    """Raised when an agent may not access a namespace."""


AccessDeniedError = AccessDenied


class Permission(str, Enum):
    READ = "read"
    WRITE = "write"

    def implies(self, other: Permission) -> bool:
        if self is Permission.WRITE:
            return True
        return other is Permission.READ

    @classmethod
    def parse(cls, value: Permission | str) -> Permission:
        if isinstance(value, Permission):
            return value
        try:
            return cls(str(value).strip().lower())
        except ValueError as exc:
            raise ValueError(f"unknown permission: {value!r}") from exc


class AuditAction(str, Enum):
    WRITE = "memory.write"
    UPDATE = "memory.update"
    DELETE = "memory.delete"
    FEEDBACK = "memory.feedback"
    CONSOLIDATE = "memory.consolidate"
    EXPORT = "namespace.export"
    NAMESPACE_DELETE = "namespace.delete"
    NAMESPACE_CLAIM = "namespace.claim"
    NAMESPACE_POLICY_DELETE = "namespace.policy_delete"
    GRANT = "access.grant"
    REVOKE = "access.revoke"
    KEY_CREATE = "api_key.create"
    KEY_REVOKE = "api_key.revoke"


@dataclass(frozen=True)
class AuditEvent:
    id: int
    timestamp: datetime
    actor: str | None
    action: str
    namespace: str | None
    target: str | None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat(),
            "actor": self.actor,
            "action": self.action,
            "namespace": self.namespace,
            "target": self.target,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class AccessGrant:
    namespace: str
    grantee: str
    permission: Permission
    granted_by: str | None
    created_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "namespace": self.namespace,
            "grantee": self.grantee,
            "permission": self.permission.value,
            "granted_by": self.granted_by,
            "created_at": self.created_at.isoformat(),
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _validate_ident(value: str, what: str) -> str:
    if not isinstance(value, str) or not _IDENT_RE.match(value):
        raise ValueError(
            f"invalid {what}: {value!r} (1-128 chars of letters, digits, _ . : @ -)"
        )
    return value


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hex digest of an API key. Raw keys are never stored."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> str:
    return API_KEY_PREFIX + secrets.token_urlsafe(32)


def _unwrap_connection(conn_or_store: Any) -> Any:
    inner = getattr(conn_or_store, "conn", None)
    if inner is not None and not isinstance(conn_or_store, sqlite3.Connection):
        return inner
    return conn_or_store


def _detect_dialect(conn: Any) -> str:
    if isinstance(conn, sqlite3.Connection):
        return "sqlite"
    module = type(conn).__module__ or ""
    if module.startswith("psycopg"):
        return "postgres"
    raise TypeError(
        f"unsupported connection type {type(conn)!r}; expected sqlite3 or psycopg"
    )


class _Db:
    """Thin dialect-aware wrapper around a DB-API connection."""

    def __init__(self, conn_or_store: Any) -> None:
        self.conn = _unwrap_connection(conn_or_store)
        self.dialect = _detect_dialect(self.conn)
        self.lock = threading.RLock()

    @property
    def is_postgres(self) -> bool:
        return self.dialect == "postgres"

    def sql(self, statement: str) -> str:
        return statement.replace("?", "%s") if self.is_postgres else statement

    def ts(self, value: datetime) -> Any:
        value = _utc(value)
        return value if self.is_postgres else value.isoformat()

    @staticmethod
    def parse_ts(raw: Any) -> datetime:
        if isinstance(raw, datetime):
            return _utc(raw)
        if raw is None:
            return _now()
        return _utc(datetime.fromisoformat(str(raw)))

    @staticmethod
    def _rows(cur: Any) -> list[dict[str, Any]]:
        if cur.description is None:
            return []
        cols = [d[0] for d in cur.description]
        out: list[dict[str, Any]] = []
        for row in cur.fetchall():
            if isinstance(row, sqlite3.Row):
                out.append({k: row[k] for k in row.keys()})
            elif isinstance(row, Mapping):
                out.append(dict(row))
            else:
                out.append(dict(zip(cols, row)))
        return out

    def execute(self, statement: str, params: Sequence[Any] | None = None) -> Any:
        cur = self.conn.cursor()
        try:
            if params is None:
                cur.execute(statement)
            else:
                cur.execute(self.sql(statement), tuple(params))
            return cur
        except Exception:
            cur.close()
            raise

    def query(self, statement: str, params: Sequence[Any] | None = None) -> list[dict[str, Any]]:
        cur = self.execute(statement, params)
        try:
            return self._rows(cur)
        finally:
            cur.close()

    def query_one(
        self, statement: str, params: Sequence[Any] | None = None
    ) -> dict[str, Any] | None:
        rows = self.query(statement, params)
        return rows[0] if rows else None

    def run(self, statement: str, params: Sequence[Any] | None = None) -> int:
        cur = self.execute(statement, params)
        try:
            return int(cur.rowcount or 0)
        finally:
            cur.close()

    def insert_returning_id(self, statement: str, params: Sequence[Any]) -> int:
        if self.is_postgres:
            cur = self.execute(statement + " RETURNING id", params)
            try:
                row = cur.fetchone()
            finally:
                cur.close()
            if row is None:
                raise RuntimeError("insert did not return an id")
            if isinstance(row, Mapping):
                return int(row["id"])
            return int(row[0])
        cur = self.execute(statement, params)
        try:
            return int(cur.lastrowid or 0)
        finally:
            cur.close()

    @contextmanager
    def transaction(self) -> Iterator[_Db]:
        with self.lock:
            try:
                yield self
            except BaseException:
                try:
                    self.conn.rollback()
                except Exception:
                    pass
                raise
            else:
                self.conn.commit()


# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #

_SQLITE_SCHEMA: tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS audit_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL,
        actor TEXT,
        action TEXT NOT NULL,
        namespace TEXT,
        target TEXT,
        details TEXT NOT NULL DEFAULT '{}'
    )""",
    "CREATE INDEX IF NOT EXISTS ix_audit_log_namespace ON audit_log(namespace, id)",
    "CREATE INDEX IF NOT EXISTS ix_audit_log_actor ON audit_log(actor, id)",
    """CREATE TRIGGER IF NOT EXISTS audit_log_no_update
        BEFORE UPDATE ON audit_log
        BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END""",
    """CREATE TRIGGER IF NOT EXISTS audit_log_no_delete
        BEFORE DELETE ON audit_log
        BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END""",
    """CREATE TABLE IF NOT EXISTS api_keys (
        key_hash TEXT PRIMARY KEY,
        agent_id TEXT NOT NULL,
        label TEXT,
        created_at TEXT NOT NULL,
        revoked_at TEXT
    )""",
    "CREATE INDEX IF NOT EXISTS ix_api_keys_agent ON api_keys(agent_id)",
    """CREATE TABLE IF NOT EXISTS namespace_owners (
        namespace TEXT PRIMARY KEY,
        owner TEXT NOT NULL,
        created_at TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS ix_namespace_owners_owner ON namespace_owners(owner)",
    """CREATE TABLE IF NOT EXISTS access_grants (
        namespace TEXT NOT NULL,
        grantee TEXT NOT NULL,
        permission TEXT NOT NULL,
        granted_by TEXT,
        created_at TEXT NOT NULL,
        PRIMARY KEY (namespace, grantee)
    )""",
    "CREATE INDEX IF NOT EXISTS ix_access_grants_grantee ON access_grants(grantee)",
)

_POSTGRES_SCHEMA: tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS audit_log (
        id BIGSERIAL PRIMARY KEY,
        ts TIMESTAMPTZ NOT NULL,
        actor TEXT,
        action TEXT NOT NULL,
        namespace TEXT,
        target TEXT,
        details TEXT NOT NULL DEFAULT '{}'
    )""",
    "CREATE INDEX IF NOT EXISTS ix_audit_log_namespace ON audit_log(namespace, id)",
    "CREATE INDEX IF NOT EXISTS ix_audit_log_actor ON audit_log(actor, id)",
    """CREATE OR REPLACE FUNCTION ai_brains_audit_append_only() RETURNS trigger AS $$
        BEGIN
            RAISE EXCEPTION 'audit_log is append-only';
        END;
        $$ LANGUAGE plpgsql""",
    """CREATE TABLE IF NOT EXISTS api_keys (
        key_hash TEXT PRIMARY KEY,
        agent_id TEXT NOT NULL,
        label TEXT,
        created_at TIMESTAMPTZ NOT NULL,
        revoked_at TIMESTAMPTZ
    )""",
    "CREATE INDEX IF NOT EXISTS ix_api_keys_agent ON api_keys(agent_id)",
    """CREATE TABLE IF NOT EXISTS namespace_owners (
        namespace TEXT PRIMARY KEY,
        owner TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS ix_namespace_owners_owner ON namespace_owners(owner)",
    """CREATE TABLE IF NOT EXISTS access_grants (
        namespace TEXT NOT NULL,
        grantee TEXT NOT NULL,
        permission TEXT NOT NULL,
        granted_by TEXT,
        created_at TIMESTAMPTZ NOT NULL,
        PRIMARY KEY (namespace, grantee)
    )""",
    "CREATE INDEX IF NOT EXISTS ix_access_grants_grantee ON access_grants(grantee)",
)

_POSTGRES_TRIGGERS: tuple[tuple[str, str], ...] = (
    (
        "audit_log_no_update_delete",
        """CREATE TRIGGER audit_log_no_update_delete
            BEFORE UPDATE OR DELETE ON audit_log
            FOR EACH ROW EXECUTE FUNCTION ai_brains_audit_append_only()""",
    ),
    (
        "audit_log_no_truncate",
        """CREATE TRIGGER audit_log_no_truncate
            BEFORE TRUNCATE ON audit_log
            FOR EACH STATEMENT EXECUTE FUNCTION ai_brains_audit_append_only()""",
    ),
)


def _migrate(db: _Db) -> None:
    with db.transaction():
        if db.is_postgres:
            for stmt in _POSTGRES_SCHEMA:
                db.run(stmt)
            for name, stmt in _POSTGRES_TRIGGERS:
                exists = db.query_one(
                    "SELECT 1 AS present FROM pg_trigger WHERE tgname = ?", (name,)
                )
                if exists is None:
                    db.run(stmt)
        else:
            for stmt in _SQLITE_SCHEMA:
                db.run(stmt)


def ensure_security_schema(conn_or_store: Any) -> None:
    """Create the audit, API key and access tables if they are missing."""
    _migrate(_Db(conn_or_store))


# --------------------------------------------------------------------------- #
# Audit log
# --------------------------------------------------------------------------- #


class AuditLog:
    """Append-only audit log stored in the active database (SEC3)."""

    def __init__(self, conn: Any, *, auto_migrate: bool = True) -> None:
        self._db = conn if isinstance(conn, _Db) else _Db(conn)
        if auto_migrate:
            _migrate(self._db)

    @property
    def dialect(self) -> str:
        return self._db.dialect

    def _insert(
        self,
        action: str,
        actor: str | None,
        namespace: str | None,
        target: str | None,
        details: Mapping[str, Any] | None,
    ) -> int:
        payload = json.dumps(dict(details or {}), default=str, sort_keys=True)
        return self._db.insert_returning_id(
            "INSERT INTO audit_log (ts, actor, action, namespace, target, details) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (self._db.ts(_now()), actor, action, namespace, target, payload),
        )

    def record(
        self,
        action: AuditAction | str,
        *,
        actor: str | None = None,
        namespace: str | None = None,
        target: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> int:
        """Append an event and return its id."""
        name = action.value if isinstance(action, AuditAction) else str(action)
        if not name:
            raise ValueError("audit action must not be empty")
        with self._db.transaction():
            return self._insert(name, actor, namespace, target, details)

    log = record

    def _in_tx(
        self,
        action: AuditAction | str,
        *,
        actor: str | None = None,
        namespace: str | None = None,
        target: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> int:
        """Record inside a transaction that is already open (no commit)."""
        name = action.value if isinstance(action, AuditAction) else str(action)
        return self._insert(name, actor, namespace, target, details)

    @staticmethod
    def _row_to_event(row: Mapping[str, Any]) -> AuditEvent:
        raw = row.get("details") or "{}"
        try:
            details = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except (ValueError, TypeError):
            details = {"raw": str(raw)}
        return AuditEvent(
            id=int(row["id"]),
            timestamp=_Db.parse_ts(row.get("ts")),
            actor=row.get("actor"),
            action=str(row["action"]),
            namespace=row.get("namespace"),
            target=row.get("target"),
            details=details if isinstance(details, dict) else {"value": details},
        )

    def entries(
        self,
        *,
        namespace: str | None = None,
        actor: str | None = None,
        action: AuditAction | str | None = None,
        since: datetime | None = None,
        after_id: int | None = None,
        limit: int | None = None,
    ) -> list[AuditEvent]:
        clauses: list[str] = []
        params: list[Any] = []
        if namespace is not None:
            clauses.append("namespace = ?")
            params.append(namespace)
        if actor is not None:
            clauses.append("actor = ?")
            params.append(actor)
        if action is not None:
            clauses.append("action = ?")
            params.append(action.value if isinstance(action, AuditAction) else action)
        if since is not None:
            clauses.append("ts >= ?")
            params.append(self._db.ts(since))
        if after_id is not None:
            clauses.append("id > ?")
            params.append(int(after_id))
        sql = "SELECT id, ts, actor, action, namespace, target, details FROM audit_log"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(0, int(limit)))
        with self._db.lock:
            rows = self._db.query(sql, params)
        return [self._row_to_event(r) for r in rows]

    def export(self, namespace: str | None = None) -> list[dict[str, Any]]:
        return [e.to_dict() for e in self.entries(namespace=namespace)]

    def count(self, namespace: str | None = None) -> int:
        sql = "SELECT COUNT(*) AS n FROM audit_log"
        params: list[Any] = []
        if namespace is not None:
            sql += " WHERE namespace = ?"
            params.append(namespace)
        with self._db.lock:
            row = self._db.query_one(sql, params)
        return int(row["n"]) if row else 0


# --------------------------------------------------------------------------- #
# Access policy
# --------------------------------------------------------------------------- #


class AccessPolicy:
    """API key resolution and namespace access control (FR7, SEC2).

    Rules:
      * Every agent owns its private namespace (``private_namespace_template``)
        plus any namespace it has claimed. Owners have read and write access.
      * Other agents need an explicit grant. A WRITE grant implies READ.
      * A grant to ``"*"`` shares a namespace with every authenticated agent.
    """

    def __init__(
        self,
        conn: Any,
        audit: AuditLog | None = None,
        *,
        private_namespace_template: str = "{agent}",
        auto_migrate: bool = True,
    ) -> None:
        if "{agent}" not in private_namespace_template:
            raise ValueError("private_namespace_template must contain '{agent}'")
        self._db = conn if isinstance(conn, _Db) else _Db(conn)
        if auto_migrate:
            _migrate(self._db)
        self.audit = audit if audit is not None else AuditLog(self._db, auto_migrate=False)
        self._template = private_namespace_template

    @property
    def dialect(self) -> str:
        return self._db.dialect

    # ----------------------------------------------------------- namespaces
    def private_namespace(self, agent_id: str) -> str:
        return self._template.format(agent=_validate_ident(agent_id, "agent id"))

    def _known_agents(self) -> list[str]:
        rows = self._db.query("SELECT DISTINCT agent_id FROM api_keys")
        return [str(r["agent_id"]) for r in rows]

    def owner_of(self, namespace: str) -> str | None:
        with self._db.lock:
            row = self._db.query_one(
                "SELECT owner FROM namespace_owners WHERE namespace = ?", (namespace,)
            )
        return str(row["owner"]) if row else None

    def owns(self, agent_id: str, namespace: str) -> bool:
        owner = self.owner_of(namespace)
        if owner is not None:
            return owner == agent_id
        return namespace == self.private_namespace(agent_id)

    def claim_namespace(self, namespace: str, owner: str) -> None:
        """Register ``owner`` as owner of ``namespace``.

        This is idempotent for the same owner. It fails if the namespace is
        owned by another agent or is another known agent's private namespace.
        """
        _validate_ident(namespace, "namespace")
        _validate_ident(owner, "agent id")
        with self._db.transaction():
            row = self._db.query_one(
                "SELECT owner FROM namespace_owners WHERE namespace = ?", (namespace,)
            )
            if row is not None:
                if row["owner"] != owner:
                    raise AccessDenied(f"namespace {namespace!r} is owned by another agent")
                return
            for other in self._known_agents():
                if other != owner and self.private_namespace(other) == namespace:
                    raise AccessDenied(
                        f"namespace {namespace!r} is the private namespace of another agent"
                    )
            self._db.run(
                "INSERT INTO namespace_owners (namespace, owner, created_at) VALUES (?, ?, ?)",
                (namespace, owner, self._db.ts(_now())),
            )
            self.audit._in_tx(
                AuditAction.NAMESPACE_CLAIM, actor=owner, namespace=namespace
            )

    def owned_namespaces(self, agent_id: str) -> list[str]:
        with self._db.lock:
            rows = self._db.query(
                "SELECT namespace FROM namespace_owners WHERE owner = ? ORDER BY namespace",
                (agent_id,),
            )
        names = [str(r["namespace"]) for r in rows]
        private = self.private_namespace(agent_id)
        if private not in names and self.owner_of(private) is None:
            names.insert(0, private)
        return names

    # --------------------------------------------------------------- grants
    def grant(
        self,
        namespace: str,
        grantee: str,
        permission: Permission | str = Permission.READ,
        *,
        granted_by: str | None = None,
    ) -> AccessGrant:
        """Grant ``grantee`` access to ``namespace``.

        If ``granted_by`` is given, that agent must own the namespace.
        """
        _validate_ident(namespace, "namespace")
        if grantee != PUBLIC_GRANTEE:
            _validate_ident(grantee, "agent id")
        perm = Permission.parse(permission)
        if granted_by is not None and not self.owns(granted_by, namespace):
            raise AccessDenied(f"agent {granted_by!r} does not own namespace {namespace!r}")
        now = _now()
        with self._db.transaction():
            self._db.run(
                "DELETE FROM access_grants WHERE namespace = ? AND grantee = ?",
                (namespace, grantee),
            )
            self._db.run(
                "INSERT INTO access_grants (namespace, grantee, permission, granted_by, "
                "created_at) VALUES (?, ?, ?, ?, ?)",
                (namespace, grantee, perm.value, granted_by, self._db.ts(now)),
            )
            self.audit._in_tx(
                AuditAction.GRANT,
                actor=granted_by,
                namespace=namespace,
                target=grantee,
                details={"permission": perm.value},
            )
        return AccessGrant(namespace, grantee, perm, granted_by, now)

    def revoke(
        self, namespace: str, grantee: str, *, revoked_by: str | None = None
    ) -> bool:
        if revoked_by is not None and not self.owns(revoked_by, namespace):
            raise AccessDenied(f"agent {revoked_by!r} does not own namespace {namespace!r}")
        with self._db.transaction():
            removed = self._db.run(
                "DELETE FROM access_grants WHERE namespace = ? AND grantee = ?",
                (namespace, grantee),
            )
            if removed:
                self.audit._in_tx(
                    AuditAction.REVOKE, actor=revoked_by, namespace=namespace, target=grantee
                )
        return bool(removed)

    @staticmethod
    def _row_to_grant(row: Mapping[str, Any]) -> AccessGrant:
        return AccessGrant(
            namespace=str(row["namespace"]),
            grantee=str(row["grantee"]),
            permission=Permission.parse(row["permission"]),
            granted_by=row.get("granted_by"),
            created_at=_Db.parse_ts(row.get("created_at")),
        )

    def grants_for(self, namespace: str) -> list[AccessGrant]:
        with self._db.lock:
            rows = self._db.query(
                "SELECT namespace, grantee, permission, granted_by, created_at "
                "FROM access_grants WHERE namespace = ? ORDER BY grantee",
                (namespace,),
            )
        return [self._row_to_grant(r) for r in rows]

    def grants_to(self, agent_id: str, *, include_public: bool = True) -> list[AccessGrant]:
        sql = (
            "SELECT namespace, grantee, permission, granted_by, created_at "
            "FROM access_grants WHERE grantee = ?"
        )
        params: list[Any] = [agent_id]
        if include_public:
            sql += " OR grantee = ?"
            params.append(PUBLIC_GRANTEE)
        sql += " ORDER BY namespace"
        with self._db.lock:
            rows = self._db.query(sql, params)
        return [self._row_to_grant(r) for r in rows]

    # -------------------------------------------------------------- checks
    def can(self, agent_id: str, namespace: str, permission: Permission | str) -> bool:
        perm = Permission.parse(permission)
        if self.owns(agent_id, namespace):
            return True
        with self._db.lock:
            rows = self._db.query(
                "SELECT permission FROM access_grants "
                "WHERE namespace = ? AND (grantee = ? OR grantee = ?)",
                (namespace, agent_id, PUBLIC_GRANTEE),
            )
        return any(Permission.parse(r["permission"]).implies(perm) for r in rows)

    def can_read(self, agent_id: str, namespace: str) -> bool:
        return self.can(agent_id, namespace, Permission.READ)

    def can_write(self, agent_id: str, namespace: str) -> bool:
        return self.can(agent_id, namespace, Permission.WRITE)

    def authorize(
        self, agent_id: str, namespace: str, permission: Permission | str = Permission.READ
    ) -> None:
        perm = Permission.parse(permission)
        if not self.can(agent_id, namespace, perm):
            raise AccessDenied(
                f"agent {agent_id!r} lacks {perm.value} access to namespace {namespace!r}"
            )

    def require_read(self, agent_id: str, namespace: str) -> None:
        self.authorize(agent_id, namespace, Permission.READ)

    def require_write(self, agent_id: str, namespace: str) -> None:
        self.authorize(agent_id, namespace, Permission.WRITE)

    def require_owner(self, agent_id: str, namespace: str) -> None:
        if not self.owns(agent_id, namespace):
            raise AccessDenied(f"agent {agent_id!r} does not own namespace {namespace!r}")

    def readable_namespaces(
        self, agent_id: str, requested: Sequence[str] | None = None
    ) -> list[str]:
        """Return the namespaces the agent may read.

        If ``requested`` is given, every requested namespace is checked and
        ``AccessDenied`` is raised for the first one that is not allowed.
        Otherwise the agent's owned namespaces plus its granted namespaces are
        returned.
        """
        if requested is not None:
            out: list[str] = []
            for ns in requested:
                self.require_read(agent_id, ns)
                if ns not in out:
                    out.append(ns)
            return out
        names = self.owned_namespaces(agent_id)
        for g in self.grants_to(agent_id):
            if g.namespace not in names:
                names.append(g.namespace)
        return names

    accessible_namespaces = readable_namespaces

    # ------------------------------------------------------------ api keys
    def create_api_key(self, agent_id: str, *, label: str | None = None) -> str:
        """Create a new API key for ``agent_id``.

        Only the key's hash is stored, so the raw key is returned once and
        cannot be retrieved later.
        """
        raw = generate_api_key()
        self.register_api_key(raw, agent_id, label=label)
        return raw

    def register_api_key(
        self, raw_key: str, agent_id: str, *, label: str | None = None
    ) -> bool:
        """Register an externally supplied key, for example from configuration.

        Returns True if the key was newly added. Registering the same key for
        the same agent again is a no-op. Reusing a key for another agent
        raises ``ValueError``.
        """
        if not raw_key or len(raw_key) < 16:
            raise ValueError("API key must be at least 16 characters")
        _validate_ident(agent_id, "agent id")
        key_hash = hash_api_key(raw_key)
        with self._db.transaction():
            row = self._db.query_one(
                "SELECT agent_id, revoked_at FROM api_keys WHERE key_hash = ?", (key_hash,)
            )
            if row is not None:
                if row["agent_id"] != agent_id:
                    raise ValueError("API key is already registered to another agent")
                return False
            self._db.run(
                "INSERT INTO api_keys (key_hash, agent_id, label, created_at, revoked_at) "
                "VALUES (?, ?, ?, ?, NULL)",
                (key_hash, agent_id, label, self._db.ts(_now())),
            )
            self.audit._in_tx(
                AuditAction.KEY_CREATE,
                actor=agent_id,
                namespace=self.private_namespace(agent_id),
                target=key_hash[:12],
                details={"label": label} if label else None,
            )
        return True

    def seed_api_keys(self, mapping: Mapping[str, str]) -> int:
        """Register a ``{raw_key: agent_id}`` mapping and return how many keys were new."""
        added = 0
        for raw_key, agent_id in mapping.items():
            if self.register_api_key(raw_key, agent_id, label="config"):
                added += 1
        return added

    def revoke_api_key(self, raw_key: str, *, revoked_by: str | None = None) -> bool:
        key_hash = hash_api_key(raw_key)
        with self._db.transaction():
            row = self._db.query_one(
                "SELECT agent_id FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL",
                (key_hash,),
            )
            if row is None:
                return False
            if revoked_by is not None and revoked_by != row["agent_id"]:
                raise AccessDenied("agents may only revoke their own API keys")
            self._db.run(
                "UPDATE api_keys SET revoked_at = ? WHERE key_hash = ?",
                (self._db.ts(_now()), key_hash),
            )
            self.audit._in_tx(
                AuditAction.KEY_REVOKE,
                actor=revoked_by or str(row["agent_id"]),
                target=key_hash[:12],
            )
        return True

    def resolve_api_key(self, raw_key: str | None) -> str:
        """Return the agent id for a valid key, or raise ``AuthenticationError``."""
        if not raw_key:
            raise AuthenticationError("missing API key")
        key_hash = hash_api_key(raw_key.strip())
        with self._db.lock:
            row = self._db.query_one(
                "SELECT agent_id, revoked_at FROM api_keys WHERE key_hash = ?", (key_hash,)
            )
        if row is None or row.get("revoked_at") is not None:
            raise AuthenticationError("invalid or revoked API key")
        return str(row["agent_id"])

    authenticate = resolve_api_key

    def agents(self) -> list[str]:
        with self._db.lock:
            rows = self._db.query(
                "SELECT DISTINCT agent_id FROM api_keys WHERE revoked_at IS NULL "
                "ORDER BY agent_id"
            )
        return [str(r["agent_id"]) for r in rows]

    # --------------------------------------------------- namespace removal
    def delete_namespace_policy(self, namespace: str, *, actor: str | None = None) -> int:
        """Remove ownership and grants for a namespace as part of a hard delete.

        Returns the number of policy rows removed. Audit entries are kept,
        because the audit log is append-only.
        """
        if actor is not None:
            self.require_owner(actor, namespace)
        with self._db.transaction():
            removed = self._db.run(
                "DELETE FROM access_grants WHERE namespace = ?", (namespace,)
            )
            removed += self._db.run(
                "DELETE FROM namespace_owners WHERE namespace = ?", (namespace,)
            )
            self.audit._in_tx(
                AuditAction.NAMESPACE_POLICY_DELETE,
                actor=actor,
                namespace=namespace,
                details={"rows_removed": removed},
            )
        return removed

    def export_namespace_policy(self, namespace: str) -> dict[str, Any]:
        return {
            "namespace": namespace,
            "owner": self.owner_of(namespace),
            "grants": [g.to_dict() for g in self.grants_for(namespace)],
        }
