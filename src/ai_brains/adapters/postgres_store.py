"""PostgreSQL implementation of the MemoryStore port.

Memory items, their embeddings and the embedder metadata (name and dimension)
are kept in a PostgreSQL database, so memory survives process restarts and can
be shared between several service instances.

Schema changes are applied through ordered, versioned migrations recorded in a
``schema_migrations`` table. Migrations run inside a transaction guarded by an
advisory lock, so concurrent processes starting at the same time do not race.

The connection is exposed as ``conn`` so the security component can keep the
access grants and the audit log in the same database.
"""

from __future__ import annotations

import builtins
import json
import threading
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from typing import Any

import numpy as np
import psycopg
from psycopg.rows import dict_row

from ai_brains.domain import MemoryItem, MemoryKind
from ai_brains.ports import MemoryStore, VectorBatch

__all__ = ["PostgresMemoryStore", "MIGRATIONS"]

# Arbitrary but stable key for pg_advisory_xact_lock during migrations.
_MIGRATION_LOCK_KEY = 0x41_42_52_4E  # "ABRN"

# Ordered list of (version, description, statements).
# Never edit an applied migration. Append a new one instead.
MIGRATIONS: list[tuple[int, str, tuple[str, ...]]] = [
    (
        1,
        "create memory_items",
        (
            """
            CREATE TABLE IF NOT EXISTS memory_items (
                id                TEXT PRIMARY KEY,
                namespace         TEXT NOT NULL,
                kind              TEXT NOT NULL,
                content           TEXT NOT NULL,
                tags              TEXT NOT NULL DEFAULT '[]',
                importance        DOUBLE PRECISION NOT NULL DEFAULT 0.5,
                strength          DOUBLE PRECISION NOT NULL DEFAULT 1.0,
                created_at        TIMESTAMPTZ NOT NULL,
                last_accessed_at  TIMESTAMPTZ NOT NULL,
                access_count      INTEGER NOT NULL DEFAULT 0,
                source_ref        TEXT NULL,
                embedding         BYTEA NULL,
                embedding_dim     INTEGER NULL,
                embedder_id       TEXT NOT NULL DEFAULT '',
                archived          BOOLEAN NOT NULL DEFAULT FALSE
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS ix_memory_items_namespace
                ON memory_items (namespace, archived)
            """,
            """
            CREATE INDEX IF NOT EXISTS ix_memory_items_created_at
                ON memory_items (namespace, created_at)
            """,
        ),
    ),
    (
        2,
        "index embedder id for backend swaps",
        (
            """
            CREATE INDEX IF NOT EXISTS ix_memory_items_embedder
                ON memory_items (namespace, embedder_id)
            """,
        ),
    ),
]

_COLUMNS = (
    "id, namespace, kind, content, tags, importance, strength, created_at, "
    "last_accessed_at, access_count, source_ref, embedding, embedding_dim, "
    "embedder_id, archived"
)


def _utc(value: datetime) -> datetime:
    """Return a timezone-aware UTC datetime. Naive values are assumed to be UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _encode_embedding(embedding: Sequence[float] | None) -> tuple[bytes | None, int | None]:
    if embedding is None:
        return None, None
    arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
    return arr.tobytes(), int(arr.shape[0])


def _decode_embedding(blob: Any, dim: int | None) -> np.ndarray | None:
    if blob is None:
        return None
    arr = np.frombuffer(bytes(blob), dtype=np.float32)
    if dim is not None and arr.shape[0] != dim:
        return None
    return arr


def _encode_tags(tags: Iterable[str] | None) -> str:
    return json.dumps(sorted({str(t) for t in (tags or [])}))


def _decode_tags(raw: Any) -> builtins.list[str]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, builtins.list):
        return [str(t) for t in raw]
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return []
    return [str(t) for t in data] if isinstance(data, builtins.list) else []


class PostgresMemoryStore(MemoryStore):
    """MemoryStore backed by PostgreSQL through psycopg 3."""

    def __init__(self, dsn: str, *, auto_migrate: bool = True) -> None:
        if not dsn:
            raise ValueError("A PostgreSQL connection URL is required")
        self.dsn = dsn
        self.conn: psycopg.Connection[dict[str, Any]] = psycopg.connect(
            dsn, autocommit=True, row_factory=dict_row
        )
        self._lock = threading.RLock()
        if auto_migrate:
            self.migrate()

    # ------------------------------------------------------------------ setup

    def migrate(self) -> None:
        """Apply every pending migration in version order."""
        with self._lock, self.conn.transaction():
            with self.conn.cursor() as cur:
                cur.execute("SELECT pg_advisory_xact_lock(%s)", (_MIGRATION_LOCK_KEY,))
                cur.execute(
                    """
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version     INTEGER PRIMARY KEY,
                        description TEXT NOT NULL,
                        applied_at  TIMESTAMPTZ NOT NULL DEFAULT now()
                    )
                    """
                )
                cur.execute("SELECT version FROM schema_migrations")
                applied = {int(row["version"]) for row in cur.fetchall()}
                for version, description, statements in sorted(MIGRATIONS, key=lambda m: m[0]):
                    if version in applied:
                        continue
                    for statement in statements:
                        cur.execute(statement)
                    cur.execute(
                        "INSERT INTO schema_migrations (version, description) VALUES (%s, %s)",
                        (version, description),
                    )

    def schema_version(self) -> int:
        """Return the highest applied migration version, or 0."""
        with self._lock, self.conn.cursor() as cur:
            cur.execute("SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations")
            row = cur.fetchone()
        return int(row["v"]) if row else 0

    def close(self) -> None:
        with self._lock:
            if not self.conn.closed:
                self.conn.close()

    def __enter__(self) -> PostgresMemoryStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---------------------------------------------------------------- mapping

    @staticmethod
    def _params(item: MemoryItem) -> dict[str, Any]:
        blob, dim = _encode_embedding(item.embedding)
        kind = item.kind.value if isinstance(item.kind, MemoryKind) else str(item.kind)
        return {
            "id": item.id,
            "namespace": item.namespace,
            "kind": kind,
            "content": item.content,
            "tags": _encode_tags(item.tags),
            "importance": float(item.importance),
            "strength": float(item.strength),
            "created_at": _utc(item.created_at),
            "last_accessed_at": _utc(item.last_accessed_at),
            "access_count": int(item.access_count),
            "source_ref": item.source_ref,
            "embedding": blob,
            "embedding_dim": dim,
            "embedder_id": item.embedder_id or "",
            "archived": bool(item.archived),
        }

    @staticmethod
    def _row_to_item(row: dict[str, Any]) -> MemoryItem:
        vec = _decode_embedding(row["embedding"], row["embedding_dim"])
        return MemoryItem(
            id=row["id"],
            namespace=row["namespace"],
            kind=MemoryKind(row["kind"]),
            content=row["content"],
            tags=_decode_tags(row["tags"]),
            importance=float(row["importance"]),
            strength=float(row["strength"]),
            created_at=_utc(row["created_at"]),
            last_accessed_at=_utc(row["last_accessed_at"]),
            access_count=int(row["access_count"]),
            source_ref=row["source_ref"],
            embedding=vec.tolist() if vec is not None else None,
            embedder_id=row["embedder_id"] or "",
            archived=bool(row["archived"]),
        )

    # ------------------------------------------------------------- operations

    def add(self, item: MemoryItem) -> None:
        with self._lock, self.conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO memory_items ({_COLUMNS})
                VALUES (%(id)s, %(namespace)s, %(kind)s, %(content)s, %(tags)s,
                        %(importance)s, %(strength)s, %(created_at)s,
                        %(last_accessed_at)s, %(access_count)s, %(source_ref)s,
                        %(embedding)s, %(embedding_dim)s, %(embedder_id)s, %(archived)s)
                """,
                self._params(item),
            )

    def get(self, id: str) -> MemoryItem | None:
        with self._lock, self.conn.cursor() as cur:
            cur.execute(f"SELECT {_COLUMNS} FROM memory_items WHERE id = %s", (id,))
            row = cur.fetchone()
        return self._row_to_item(row) if row else None

    def get_many(self, ids: Iterable[str]) -> builtins.list[MemoryItem]:
        """Fetch several items in one query; missing ids are skipped."""
        wanted = builtins.list(dict.fromkeys(str(i) for i in ids))
        if not wanted:
            return []
        with self._lock, self.conn.cursor() as cur:
            cur.execute(f"SELECT {_COLUMNS} FROM memory_items WHERE id = ANY(%s)", (wanted,))
            rows = cur.fetchall()
        return [self._row_to_item(r) for r in rows]

    def update(self, item: MemoryItem) -> None:
        with self._lock, self.conn.cursor() as cur:
            cur.execute(
                """
                UPDATE memory_items SET
                    namespace = %(namespace)s,
                    kind = %(kind)s,
                    content = %(content)s,
                    tags = %(tags)s,
                    importance = %(importance)s,
                    strength = %(strength)s,
                    created_at = %(created_at)s,
                    last_accessed_at = %(last_accessed_at)s,
                    access_count = %(access_count)s,
                    source_ref = %(source_ref)s,
                    embedding = %(embedding)s,
                    embedding_dim = %(embedding_dim)s,
                    embedder_id = %(embedder_id)s,
                    archived = %(archived)s
                WHERE id = %(id)s
                """,
                self._params(item),
            )
            if cur.rowcount == 0:
                raise KeyError(f"memory item not found: {item.id}")

    def delete(self, id: str) -> None:
        with self._lock, self.conn.cursor() as cur:
            cur.execute("DELETE FROM memory_items WHERE id = %s", (id,))

    def vectors(
        self,
        namespaces: builtins.list[str],
        *,
        embedder_id: str | None = None,
        kinds: Iterable[str] | None = None,
        tags: Iterable[str] | None = None,
    ) -> tuple[builtins.list[str], np.ndarray]:
        """Return ids and a float32 matrix of active embeddings.

        Only non-archived items with an embedding are returned. When
        ``embedder_id`` is given, only vectors from that embedder are returned.
        ``kinds`` keeps only items of those kinds; ``tags`` keeps only items
        carrying every given tag, compared case-insensitively. Both filters run
        in SQL. Vectors whose dimension differs from the dominant one are
        skipped, so a partially migrated namespace never yields a ragged matrix.
        """
        batch = self.vector_batch(namespaces, embedder_id=embedder_id, kinds=kinds, tags=tags)
        return batch.ids, batch.matrix

    def vector_batch(
        self,
        namespaces: builtins.list[str],
        *,
        embedder_id: str | None = None,
        kinds: Iterable[str] | None = None,
        tags: Iterable[str] | None = None,
    ) -> VectorBatch:
        """Like :meth:`vectors`, plus each row's importance and last access time."""
        if not namespaces:
            return VectorBatch.empty()
        query = (
            "SELECT id, embedding, embedding_dim, importance, "
            "EXTRACT(EPOCH FROM last_accessed_at)::float8 AS last_accessed "
            "FROM memory_items "
            "WHERE namespace = ANY(%s) AND archived = FALSE AND embedding IS NOT NULL"
        )
        params: builtins.list[Any] = [builtins.list(namespaces)]
        if embedder_id is not None:
            query += " AND embedder_id = %s"
            params.append(embedder_id)
        kind_values = sorted(
            {str(getattr(k, "value", k)).strip().lower() for k in (kinds or ())} - {""}
        )
        if kind_values:
            query += " AND kind = ANY(%s)"
            params.append(kind_values)
        tag_values = sorted(
            {str(t).strip().lower() for t in (tags or ()) if t is not None} - {""}
        )
        for tag in tag_values:
            query += (
                " AND EXISTS (SELECT 1 FROM jsonb_array_elements_text(tags::jsonb) AS t(tag)"
                " WHERE lower(t.tag) = %s)"
            )
            params.append(tag)
        # No ORDER BY: sorting rows that carry the embeddings makes the server
        # spill to disk. Binary results avoid hex-encoding every vector.
        with self._lock, self.conn.cursor() as cur:
            cur.execute(query, params, binary=True)
            rows = cur.fetchall()
        rows.sort(key=lambda r: r["id"])

        decoded: builtins.list[tuple[dict[str, Any], np.ndarray]] = []
        for row in rows:
            vec = _decode_embedding(row["embedding"], row["embedding_dim"])
            if vec is not None and vec.shape[0] > 0:
                decoded.append((row, vec))
        if not decoded:
            return VectorBatch.empty()

        dim = Counter(v.shape[0] for _, v in decoded).most_common(1)[0][0]
        kept = [(r, v) for r, v in decoded if v.shape[0] == dim]
        return VectorBatch(
            ids=[str(r["id"]) for r, _ in kept],
            matrix=np.vstack([v for _, v in kept]).astype(np.float32, copy=False),
            importance=np.array([float(r["importance"]) for r, _ in kept], dtype=np.float64),
            last_accessed=np.array([float(r["last_accessed"]) for r, _ in kept], dtype=np.float64),
        )

    def delete_namespace(self, namespace: str) -> int:
        with self._lock, self.conn.cursor() as cur:
            cur.execute("DELETE FROM memory_items WHERE namespace = %s", (namespace,))
            return int(cur.rowcount or 0)

    def count(self, namespace: str, include_archived: bool = False) -> int:
        query = "SELECT COUNT(*) AS n FROM memory_items WHERE namespace = %s"
        if not include_archived:
            query += " AND archived = FALSE"
        with self._lock, self.conn.cursor() as cur:
            cur.execute(query, (namespace,))
            row = cur.fetchone()
        return int(row["n"]) if row else 0

    def list(self, namespace: str, include_archived: bool = False) -> builtins.list[MemoryItem]:
        query = f"SELECT {_COLUMNS} FROM memory_items WHERE namespace = %s"
        if not include_archived:
            query += " AND archived = FALSE"
        query += " ORDER BY created_at ASC, id ASC"
        with self._lock, self.conn.cursor() as cur:
            cur.execute(query, (namespace,))
            rows = cur.fetchall()
        return [self._row_to_item(row) for row in rows]
